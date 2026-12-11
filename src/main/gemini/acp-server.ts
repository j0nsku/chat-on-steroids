import { randomUUID } from 'node:crypto';
import path from 'node:path';
import type { Readable, Writable } from 'node:stream';
import type { GeminiChat, GeminiEffort, GeminiSend } from '../../shared/gemini.js';
import { GeminiClient } from './client.js';
import { cwdTools, type GeminiToolSuite } from './tools.js';
import { runGeminiTurn } from './turn.js';

const DEFAULT_MODELS = ['gemini-web-4-hydrogen', 'gemini-web-4-neon', 'gemini-web-auto', 'gemini-web'];
const EFFORTS: readonly GeminiEffort[] = ['low', 'medium', 'high'];
const ACP_MAX_TOOL_ROUNDS = 200;

function resolveAcpMaxToolRounds(): number {
  const raw = process.env.COS_GEMINI_MAX_TOOL_ROUNDS;
  if (!raw) return ACP_MAX_TOOL_ROUNDS;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : ACP_MAX_TOOL_ROUNDS;
}

interface JsonRpcRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
}

interface AcpSession {
  id: string;
  cwd: string;
  models: string[];
  model: string;
  effort: GeminiEffort;
  chat: GeminiChat;
  active: { controller: AbortController; tools: GeminiToolSuite | null } | null;
}

export interface AcpServerDeps {
  client?: Pick<GeminiClient, 'models' | 'complete'>;
  createTools?: (cwd: string, signal: AbortSignal) => Promise<GeminiToolSuite>;
  maxToolRounds?: number;
}

function modelLabel(id: string): string {
  switch (id) {
    case 'gemini-web-4-hydrogen': return 'Gemini 4 Hydrogen (web)';
    case 'gemini-web-4-neon': return 'Gemini 4 Neon (web)';
    case 'gemini-web-auto': return 'Gemini Auto (web)';
    case 'gemini-web': return 'Gemini (web)';
    default: return id;
  }
}

function toolKind(name: string): 'read' | 'edit' | 'search' | 'execute' | 'other' {
  switch (name) {
    case 'read': return 'read';
    case 'find': return 'search';
    case 'apply_patch': return 'edit';
    case 'exec_command':
    case 'write_stdin': return 'execute';
    default: return 'other';
  }
}

function parseArgs(raw?: string): unknown {
  if (!raw) return {};
  try {
    return JSON.parse(raw);
  } catch {
    return { raw };
  }
}

function extractPatchFiles(patch: string): string[] {
  const files: string[] = [];
  for (const line of patch.split(/\r?\n/)) {
    const match = /^\*\*\* (?:Add File|Update File|Delete File): (.+)$/.exec(line.trim());
    if (match?.[1]) files.push(match[1].trim());
  }
  return files;
}

function resolveLocation(cwd: string, rawPath: string): string {
  const cleaned = rawPath.replace(/:\d+(?:-\d+)?$/, '').trim();
  if (!cleaned || cleaned === '.' || cleaned === './') return cwd;
  if (path.isAbsolute(cleaned)) return cleaned;
  return path.resolve(cwd, cleaned);
}

function toolLocations(cwd: string, name: string, input: unknown): Array<{ path: string }> | undefined {
  if (!input || typeof input !== 'object') return undefined;
  const record = input as Record<string, unknown>;
  const paths: string[] = [];
  if (name === 'read' && Array.isArray(record.paths)) {
    for (const p of record.paths) if (typeof p === 'string') paths.push(resolveLocation(cwd, p));
  } else if (name === 'apply_patch' && typeof record.patch === 'string') {
    for (const p of extractPatchFiles(record.patch)) paths.push(resolveLocation(cwd, p));
  } else if (name === 'find' && typeof record.path === 'string') {
    paths.push(resolveLocation(cwd, record.path));
  }
  return paths.length ? paths.slice(0, 10).map(p => ({ path: p })) : undefined;
}

function formatRawInput(name: string, input: unknown): unknown {
  if (name === 'exec_command' && input && typeof input === 'object' && !Array.isArray(input)) {
    const record = input as Record<string, unknown>;
    if (typeof record.cmd === 'string' && typeof record.command !== 'string') {
      return { ...record, command: record.cmd };
    }
  }
  return input;
}

function toolTitle(name: string, input: unknown): string {
  if (input && typeof input === 'object') {
    const record = input as Record<string, unknown>;
    if (name === 'read' && Array.isArray(record.paths) && record.paths.length) {
      return 'Read ' + record.paths.slice(0, 3).map(String).join(', ');
    }
    if (name === 'exec_command' && typeof record.cmd === 'string') {
      return record.cmd.trim().slice(0, 100);
    }
    if (name === 'find') {
      const target = typeof record.query === 'string' ? record.query : typeof record.glob === 'string' ? record.glob : '';
      return target ? 'Find ' + target.slice(0, 60) : 'Find files';
    }
    if (name === 'apply_patch' && typeof record.patch === 'string') {
      const files = extractPatchFiles(record.patch);
      return files.length ? 'Edit ' + files.slice(0, 3).join(', ') : 'Apply patch';
    }
    if (name === 'apply_patch') return 'Apply patch';
    if (name === 'write_stdin') return 'Write stdin';
  }
  return name;
}

function extractPromptText(prompt: unknown): string {
  if (typeof prompt === 'string') return prompt;
  if (!Array.isArray(prompt)) return '';
  const parts: string[] = [];
  for (const block of prompt) {
    if (!block || typeof block !== 'object') continue;
    const item = block as Record<string, unknown>;
    if (item.type === 'text' && typeof item.text === 'string') {
      parts.push(item.text);
    } else if (item.type === 'resource' && item.resource && typeof item.resource === 'object') {
      const res = item.resource as Record<string, unknown>;
      if (typeof res.text === 'string') {
        const uri = typeof res.uri === 'string' ? `[Resource: ${res.uri}]\n` : '';
        parts.push(uri + res.text);
      }
    } else if (item.type === 'resource_link' && typeof item.uri === 'string') {
      const name = typeof item.name === 'string' ? `${item.name} (${item.uri})` : item.uri;
      parts.push(`[Resource: ${name}]`);
    }
  }
  return parts.join('\n\n').trim();
}

function buildConfigOptions(session: AcpSession) {
  return [
    {
      id: 'model',
      name: 'Model',
      description: 'Gemini web model served through chatcode / gemini-shim.',
      category: 'model',
      type: 'select',
      currentValue: session.model,
      options: session.models.map(id => ({ value: id, name: modelLabel(id) }))
    },
    {
      id: 'thought_level',
      name: 'Thinking',
      description: 'Reasoning effort sent to chatcode / gemini-shim.',
      category: 'thought_level',
      type: 'select',
      currentValue: session.effort,
      options: [
        { value: 'low', name: 'Low' },
        { value: 'medium', name: 'Medium' },
        { value: 'high', name: 'High' }
      ]
    }
  ];
}

export class GeminiAcpServer {
  private readonly sessions = new Map<string, AcpSession>();
  private readonly client: Pick<GeminiClient, 'models' | 'complete'>;
  private readonly createTools: (cwd: string, signal: AbortSignal) => Promise<GeminiToolSuite>;
  private readonly maxToolRounds: number;
  private buffer = '';

  constructor(
    private readonly input: Readable,
    private readonly output: Writable,
    deps: AcpServerDeps = {}
  ) {
    this.client = deps.client ?? new GeminiClient();
    this.createTools = deps.createTools ?? cwdTools;
    this.maxToolRounds = deps.maxToolRounds ?? resolveAcpMaxToolRounds();
  }

  start(): void {
    this.input.setEncoding('utf8');
    this.input.on('data', (chunk: string) => {
      this.buffer += chunk;
      let idx: number;
      while ((idx = this.buffer.indexOf('\n')) !== -1) {
        const line = this.buffer.slice(0, idx).replace(/\r$/, '').trim();
        this.buffer = this.buffer.slice(idx + 1);
        if (line) void this.handleLine(line);
      }
    });
    this.input.on('end', () => {
      void this.shutdown();
    });
  }

  async shutdown(): Promise<void> {
    for (const session of this.sessions.values()) {
      if (session.active) {
        session.active.controller.abort();
        await session.active.tools?.stop().catch(() => undefined);
        session.active = null;
      }
    }
  }

  private write(message: unknown): void {
    if (!this.output.writableEnded) {
      this.output.write(JSON.stringify(message) + '\n');
    }
  }

  private reply(id: string | number | null, result: unknown): void {
    this.write({ jsonrpc: '2.0', id, result });
  }

  private replyError(id: string | number | null, code: number, message: string): void {
    this.write({ jsonrpc: '2.0', id, error: { code, message } });
  }

  private notify(method: string, params: unknown): void {
    this.write({ jsonrpc: '2.0', method, params });
  }

  private sessionUpdate(sessionId: string, update: Record<string, unknown>): void {
    this.notify('session/update', { sessionId, update });
  }

  private async handleLine(line: string): Promise<void> {
    let msg: JsonRpcRequest;
    try {
      msg = JSON.parse(line) as JsonRpcRequest;
    } catch {
      return;
    }
    const hasId = msg.id !== undefined && msg.id !== null;
    const method = msg.method;
    if (typeof method !== 'string') return;
    const params = (msg.params && typeof msg.params === 'object') ? msg.params : {};

    try {
      const result = await this.dispatch(method, params);
      if (hasId) this.reply(msg.id!, result);
    } catch (error) {
      if (hasId) {
        const code = typeof (error as { code?: unknown })?.code === 'number' ? (error as { code: number }).code : -32000;
        const message = error instanceof Error ? error.message : String(error);
        this.replyError(msg.id!, code, message);
      }
    }
  }

  private async dispatch(method: string, params: Record<string, unknown>): Promise<unknown> {
    switch (method) {
      case 'initialize': {
        const protocolVersion = typeof params.protocolVersion === 'number' ? params.protocolVersion : 1;
        return {
          protocolVersion,
          agentInfo: { name: 'chat-on-steroids-gemini', version: '1.0.0' },
          agentCapabilities: {
            loadSession: false,
            promptCapabilities: { embeddedContext: true, image: false, audio: false },
            mcpCapabilities: { http: false, sse: false }
          },
          authMethods: []
        };
      }
      case 'authenticate':
        return {};
      case 'session/new':
        return this.handleSessionNew(params);
      case 'session/set_config_option':
        return this.handleSetConfigOption(params);
      case 'session/set_model':
        return this.handleSetModel(params);
      case 'session/set_mode':
        return {};
      case 'session/prompt':
        return this.handlePrompt(params);
      case 'session/cancel':
        await this.handleCancel(params);
        return {};
      case 'session/close': {
        const id = typeof params.sessionId === 'string' ? params.sessionId : '';
        await this.handleCancel(params);
        this.sessions.delete(id);
        return {};
      }
      default: {
        const err = new Error('Method not found: ' + method) as Error & { code: number };
        err.code = -32601;
        throw err;
      }
    }
  }

  private async handleSessionNew(params: Record<string, unknown>): Promise<unknown> {
    const cwd = typeof params.cwd === 'string' && params.cwd.trim() ? params.cwd : process.cwd();
    let models: string[];
    try {
      models = await this.client.models();
    } catch {
      models = [...DEFAULT_MODELS];
    }
    const defaultModel = models.includes('gemini-web-4-hydrogen') ? 'gemini-web-4-hydrogen' : models[0]!;
    const id = 'cos-gemini-' + randomUUID();
    const session: AcpSession = {
      id,
      cwd,
      models,
      model: defaultModel,
      effort: 'medium',
      chat: { id, title: 'Gemini ACP', model: defaultModel, effort: 'medium', messages: [] },
      active: null
    };
    this.sessions.set(id, session);
    return {
      sessionId: id,
      configOptions: buildConfigOptions(session),
      models: {
        currentModelId: session.model,
        availableModels: session.models.map(modelId => ({ modelId, name: modelLabel(modelId) }))
      }
    };
  }

  private requireSession(params: Record<string, unknown>): AcpSession {
    const id = typeof params.sessionId === 'string' ? params.sessionId : '';
    const session = this.sessions.get(id);
    if (!session) {
      const err = new Error('Unknown sessionId: ' + id) as Error & { code: number };
      err.code = -32602;
      throw err;
    }
    return session;
  }

  private handleSetConfigOption(params: Record<string, unknown>): unknown {
    const session = this.requireSession(params);
    const configId = typeof params.configId === 'string' ? params.configId : '';
    const value = typeof params.value === 'string' ? params.value : '';
    if (configId === 'model' && value) {
      if (!session.models.includes(value)) session.models.push(value);
      session.model = value;
      session.chat = { ...session.chat, model: value };
    } else if (configId === 'thought_level' && EFFORTS.includes(value as GeminiEffort)) {
      session.effort = value as GeminiEffort;
      session.chat = { ...session.chat, effort: session.effort };
    }
    return { configOptions: buildConfigOptions(session) };
  }

  private handleSetModel(params: Record<string, unknown>): unknown {
    const session = this.requireSession(params);
    const modelId = typeof params.modelId === 'string' ? params.modelId : '';
    if (modelId) {
      if (!session.models.includes(modelId)) session.models.push(modelId);
      session.model = modelId;
      session.chat = { ...session.chat, model: modelId };
    }
    return {};
  }

  private async handleCancel(params: Record<string, unknown>): Promise<void> {
    const id = typeof params.sessionId === 'string' ? params.sessionId : '';
    const session = this.sessions.get(id);
    if (!session?.active) return;
    session.active.controller.abort();
    await session.active.tools?.stop().catch(() => undefined);
  }

  private async handlePrompt(params: Record<string, unknown>): Promise<unknown> {
    const session = this.requireSession(params);
    if (session.active) {
      throw new Error('A prompt is already running for this session.');
    }
    const text = extractPromptText(params.prompt);
    if (!text) return { stopReason: 'end_turn' };

    const controller = new AbortController();
    const active: { controller: AbortController; tools: GeminiToolSuite | null } = { controller, tools: null };
    session.active = active;

    try {
      const tools = await this.createTools(session.cwd, controller.signal);
      active.tools = tools;
      const send: GeminiSend = {
        chatId: session.id,
        model: session.model,
        effort: session.effort,
        text,
        root: session.cwd
      };
      const admitted: GeminiChat = {
        ...session.chat,
        model: session.model,
        effort: session.effort,
        running: true,
        status: undefined,
        messages: [...session.chat.messages, { role: 'user', content: text }]
      };

      const pendingTools = new Map<string, { title: string; kind: string; rawInput: unknown; locations?: Array<{ path: string }> }>();
      const settled = await runGeminiTurn(
        admitted,
        send,
        this.client,
        controller.signal,
        tools,
        async next => { session.chat = next; },
        event => {
          if (event.kind === 'text') {
            this.sessionUpdate(session.id, {
              sessionUpdate: 'agent_message_chunk',
              content: { type: 'text', text: event.text }
            });
          } else if (event.kind === 'tool') {
            const rawInput = formatRawInput(event.name, parseArgs(event.arguments));
            const toolCallId = event.id || 'tool-' + randomUUID();
            const title = toolTitle(event.name, rawInput);
            const kind = toolKind(event.name);
            const locations = toolLocations(session.cwd, event.name, rawInput);
            pendingTools.set(toolCallId, { title, kind, rawInput, locations });
            this.sessionUpdate(session.id, {
              sessionUpdate: 'tool_call',
              toolCallId,
              title,
              kind,
              status: 'in_progress',
              rawInput,
              ...(locations ? { locations } : {})
            });
          } else if (event.kind === 'tool_result') {
            const meta = pendingTools.get(event.id);
            pendingTools.delete(event.id);
            this.sessionUpdate(session.id, {
              sessionUpdate: 'tool_call_update',
              toolCallId: event.id,
              ...(meta ? { title: meta.title, kind: meta.kind, rawInput: meta.rawInput, ...(meta.locations ? { locations: meta.locations } : {}) } : {}),
              status: event.isError ? 'failed' : 'completed',
              rawOutput: event.content,
              content: [{ type: 'content', content: { type: 'text', text: event.content.slice(0, 8000) } }]
            });
          }
        },
        this.maxToolRounds
      );

      session.chat = settled;
      if (controller.signal.aborted) return { stopReason: 'cancelled' };
      if (settled.status === 'Reached the tool limit for this turn.') {
        return { stopReason: 'max_turn_requests' };
      }
      if (settled.status) {
        throw new Error(settled.status);
      }
      return { stopReason: 'end_turn' };
    } finally {
      await active.tools?.stop().catch(() => undefined);
      if (session.active === active) session.active = null;
    }
  }
}
