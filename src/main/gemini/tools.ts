import { randomUUID } from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import type { GeminiToolCall } from '../../shared/gemini.js';
import type { Root } from '../../shared/types.js';
import { defaultConfig, effectiveCapabilities, getConfig } from '../config.js';
import { runningExecProcesses, stopExecProcess } from '../codex/ownership.js';
import { emptyEvidence } from '../mcp/call-context.js';
import { createRegistrar, type ToolContext } from '../mcp/kernel.js';
import { toolSchemaJson } from '../mcp/tool-declarations.js';
import { registerCoreTools } from '../mcp/tools-core.js';
import { resolvePath } from '../sandbox.js';
import type { GeminiTool } from './client.js';

const LOCAL_TOOLS = new Set(['read', 'find', 'apply_patch', 'exec_command', 'write_stdin']);
const MAX_RESULT_CHARS = 100_000;

export interface GeminiToolSuite {
  catalog: GeminiTool[];
  instruction: string;
  invoke(call: GeminiToolCall): Promise<string>;
  stop(): Promise<void>;
}

const UNIFIED_HUNK_HEADER_RE = /^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@(?: .*)?$/;

function normalizeRelPath(raw: string, virtualRoot: string, allowLineRange = false): string {
  let target = raw;
  let suffix = '';
  if (allowLineRange) {
    const match = /^(.*?)(:\d+(?:-\d+)?)$/.exec(raw);
    if (match) {
      target = match[1]!;
      suffix = match[2]!;
    }
  }
  const stripped = target.replace(/^(?:\.\/)+/, '');
  if (stripped === '' || stripped === '.') return virtualRoot + suffix;
  return stripped + suffix;
}

export function normalizeGeminiToolArgs(name: string, args: unknown, virtualRoot: string): unknown {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return args;
  const record = { ...(args as Record<string, unknown>) };
  if (name === 'read' && Array.isArray(record.paths)) {
    record.paths = record.paths.map(item => typeof item === 'string' ? normalizeRelPath(item, virtualRoot, true) : item);
  } else if (name === 'find' && typeof record.path === 'string') {
    record.path = normalizeRelPath(record.path, virtualRoot);
  } else if (name === 'exec_command' && typeof record.workdir === 'string') {
    record.workdir = normalizeRelPath(record.workdir, virtualRoot);
  } else if (name === 'apply_patch' && typeof record.patch === 'string') {
    let inUpdate = false;
    const lines = record.patch.split('\n').map(line => {
      const cr = line.endsWith('\r') ? '\r' : '';
      const clean = cr ? line.slice(0, -1) : line;
      const trimmed = clean.trim();
      const fileHeader = /^(\*\*\* (?:Add File|Update File|Delete File|Move to): )(.+)$/.exec(trimmed);
      if (fileHeader) {
        inUpdate = trimmed.startsWith('*** Update File: ');
        const normalizedPath = fileHeader[2]!.replace(/^(?:\.\/)+/, '');
        return fileHeader[1]! + normalizedPath + cr;
      }
      if (trimmed === '*** End Patch') inUpdate = false;
      if (inUpdate && UNIFIED_HUNK_HEADER_RE.test(trimmed)) return '@@' + cr;
      return line;
    });
    record.patch = lines.join('\n');
  }
  return record;
}

export function geminiRoots(): Root[] {
  return getConfig().roots.filter(root => !root.remote);
}

async function createToolsForRoot(
  root: Root,
  liveContext: () => ToolContext,
  instruction: (virtualPath: string) => string
): Promise<GeminiToolSuite> {
  const folder = await resolvePath([root], '/' + root.name);
  const scopeId = 'gemini-' + randomUUID();
  const catalog: GeminiTool[] = [];

  const catalogRegistrar = createRegistrar(null, liveContext(), 'core', (name, config) => {
    if (LOCAL_TOOLS.has(name)) {
      catalog.push({ type: 'function', function: { name, description: config.description, parameters: toolSchemaJson(config.inputSchema) } });
    }
  });
  registerCoreTools(catalogRegistrar);

  return {
    catalog,
    instruction: instruction(folder.virtual),
    async invoke(call: GeminiToolCall): Promise<string> {
      const { name, arguments: args } = call.function;
      if (!catalog.some(tool => tool.function.name === name)) return 'Error: this tool was not offered for this turn.';
      const context = liveContext();
      const registrar = createRegistrar(null, context, 'core');
      registerCoreTools(registrar);
      const parsedArgs = normalizeGeminiToolArgs(name, JSON.parse(args), folder.virtual);
      const result = await registrar.invokeLocal(name, parsedArgs, {
        startedAt: Date.now(),
        transportKey: null,
        agent: null,
        caller: { transportKey: null, requestId: null, conversationId: null, sessionId: scopeId },
        outcome: null,
        evidence: emptyEvidence(),
        localWorkspace: () => {
          const live = liveContext();
          if (Object.entries(context.caps).some(([capability, wasAllowed]) =>
            wasAllowed && !live.caps[capability as keyof ToolContext['caps']])) {
            throw new Error('Tool permissions changed while the call was starting. Try the tool again.');
          }
          return folder;
        }
      });
      const output = result.content.map(part => part.type === 'text' ? part.text : '[Image output is unavailable in Gemini folder tools.]').join('\n');
      return (result.isError ? 'Error: ' : '') + (output.length > MAX_RESULT_CHARS
        ? output.slice(0, MAX_RESULT_CHARS) + '\n[Output truncated.]'
        : output || '(No output)');
    },
    async stop() {
      const attempts = await Promise.allSettled(runningExecProcesses(scopeId)
        .map(row => stopExecProcess(scopeId, row.processId, row.incarnation)));
      if (attempts.some(result => result.status === 'rejected')) throw new Error('A Gemini shell process could not be stopped.');
    }
  };
}

export async function folderTools(name: string, signal: AbortSignal): Promise<GeminiToolSuite> {
  const root = geminiRoots().find(candidate => candidate.name === name);
  if (!root) throw new Error('That folder is no longer approved in Setup.');
  const liveContext = (): ToolContext => {
    signal.throwIfAborted();
    if (!geminiRoots().some(candidate => candidate.name === root.name && candidate.path === root.path)) {
      throw new Error('This chat’s folder permission changed. Select the folder again.');
    }
    const config = getConfig();
    return { roots: [root], caps: effectiveCapabilities(config), readOnly: config.readOnly, sessionTools: false, agentTools: false };
  };
  return createToolsForRoot(
    root,
    liveContext,
    virtual => 'Your working folder is ' + virtual + '. Use relative paths or this virtual path with file tools. ' +
      'Run commands in the selected folder and use relative paths in shell command text. Read and follow any applicable AGENTS.md before changing project files. ' +
      'Use only the local tools advertised for this turn via tool calls — never use any built-in cloud code-execution or search sandbox, and never claim files were edited or tests passed without actually calling the local tools. If local access is unavailable, explain what you need.'
  );
}

export async function cwdTools(cwd: string, signal: AbortSignal): Promise<GeminiToolSuite> {
  const resolved = await fs.realpath(path.resolve(cwd));
  const rawName = path.basename(resolved).replace(/[^\w.-]/g, '_') || 'workspace';
  const root: Root = { name: rawName, path: resolved };
  const defaults = defaultConfig();
  const caps = effectiveCapabilities({ ...defaults, readOnly: false, roots: [root] });
  const liveContext = (): ToolContext => {
    signal.throwIfAborted();
    return { roots: [root], caps, readOnly: false, sessionTools: false, agentTools: false };
  };
  return createToolsForRoot(
    root,
    liveContext,
    virtual => 'Your working folder is ' + virtual + ' (host path: ' + resolved + '). ' +
      'Use relative paths (or ' + virtual + '/...) with file tools (`read`, `find`, `apply_patch`), and relative paths in shell commands (`exec_command`). ' +
      'There is NO tool-call budget or turn limit in this session — call tools freely across as many turns as needed until the entire task is implemented, tested, and verified. ' +
      'Never stop early or output a plan instead of doing the work. You may batch independent tool calls in a single reply. ' +
      'NEVER use any built-in/internal Python sandbox, code execution, or web search tool — it runs in an isolated cloud container and CANNOT touch files on this machine. ' +
      'Every file creation/edit MUST use `apply_patch` (use bare `@@` hunk headers, not unified-diff line numbers, and strip line-number prefixes from `read`), and every script, test run, and git command MUST use `exec_command`. ' +
      'Never claim files were created, tests passed, or changes were committed unless you actually ran those `apply_patch` and `exec_command` calls in this session. ' +
      'Read and follow any applicable AGENTS.md before changing project files. Verify every requirement with tests before giving your final answer.'
  );
}
