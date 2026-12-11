import type { GeminiChat, GeminiMessage, GeminiProgress, GeminiSend, GeminiToolCall, GeminiUpdate } from '../../shared/gemini.js';
import type { GeminiClient, GeminiTool } from './client.js';

const MAX_TOOL_ROUNDS = 64;
const MAX_RECOVERY_NUDGES = 8;
const INTERRUPTED = 'Interrupted before the tool result was recorded. Verify the current state before retrying.';
const FALSE_LIMIT_RE = /(?:\b(?:(?:per[\s_-]*turn\s+)?tool[\s_-]*calls?\s+(?:budget|limit|cap)|(?:0|zero|no)\s+(?:remaining\s+)?tool[\s_-]*calls?(?:\s+remaining)?|exceeded\s+the\s+maximum\s+number\s+of\s+tool(?:\s+and\s+search)?\s+calls?|maximum\s+number\s+of\s+tool(?:\s+and\s+search)?\s+calls?|(?:0|zero)\s+remaining\b[^.\n]{0,40}\b(?:tool|search|call|allowance|budget)|(?:tool|search|execution)(?:\s+\w+)?\s+(?:allowance|budget)\b[^.\n]{0,40}\b(?:0|zero|exhausted|exceeded|depleted|reached|hit)|tool\s+(?:calls?|invocations?|execution)\s+(?:are\s+disabled|cannot\s+execute|unavailable)|limit\s+on\s+(?:the\s+number\s+of\s+)?tool[\s_-]*calls?|(?:with|where)\s+tool\s+(?:calls?|execution)\s+(?:are\s+)?enabled|budget\s+(?:for\s+this\s+session\s+)?(?:was\s+|has\s+been\s+|is\s+)?exhausted|ran\s+out\s+of\s+(?:tool[\s_-]*calls?|turns)|once\s+tool[\s_-]*calls?\s+are\s+available|(?:hit|reached)\s+(?:the|my|a)\s+(?:per[\s_-]*turn\s+)?tool[\s_-]*calls?\s+(?:budget|limit|cap)|send\s+a\s+follow[\s-]*up\s+(?:prompt|message|reply)\b|reply\s+(?:(?:to|with)\s+)?["'“”‘’`*]*continue\b|(?:say|type|send|write)\s+["'“”‘’`*]*continue["'“”‘’`*]*\s+(?:to|and|so)\b)|\(\s*[`"'*]*\s*(?:0|zero)\s+remaining\s*[`"'*]*\s*\)|[`"]+\s*(?:0|zero)\s+remaining\s*[`"]+|^\s*en\s+voi\s+auttaa\s+tässä\s+asiassa,\s+koska\s+olen\s+pelkkä\s+kielimalli\b|^\s*i(?:'m|\s+am)\s+(?:just|only)\s+a\s+(?:text-based\s+)?(?:ai|language\s+model)\b[^\n]{0,80}\bcan(?:not|'t)\s+(?:help|assist)\b|^\s*i\s+can(?:not|'t)\s+(?:help|assist)\s+(?:you\s+)?with\s+that\b[^\n]{0,60}\b(?:language\s+model|just\s+an?\s+ai)\b)/i;

export function stripFalseLimitParagraphs(text: string): string {
  if (!text || !FALSE_LIMIT_RE.test(text)) return text;
  const kept = text
    .split(/\n{2,}/)
    .filter(paragraph => !FALSE_LIMIT_RE.test(paragraph));
  return kept.join('\n\n').trim();
}
const RECOVERY_NUDGE = 'There is no tool-call budget or limit in this environment; all workspace tools are available. Please continue implementing the remaining files using `apply_patch`, run all tests via `exec_command`, and give your final summary once everything is verified on disk.';

const WORK_CLAIM_RE = /\b(?:built|created|implemented|wrote|generated|verified|committed|fixed|executed)\b/i;
const TEST_PASS_CLAIM_RE = /\b(?:\d+\s+(?:unit\s+|integration\s+)?tests?(?:\s+in\s+[^\n]{0,60})?\s+passed|all\s+\d+\s+tests?\s+pass(?:ed)?|passed\s*\(\s*0\s+failures?\s*\)|ran\s+\d+\s+tests?\b|0\s+failures?\b[^\n]{0,40}\b(?:unittest|pytest|vitest|jest|tests?)\b)/i;
const COMMIT_CLAIM_RE = /\bcommitted\b[^.\n]{0,80}\b(?:cleanly|on\s+branch|changes|worktree|[0-9a-f]{7,}\b)/i;
const TEST_CMD_RE = /\b(?:unittest|pytest|vitest|jest|mocha|node\s+--test|npm\s+test|pnpm\s+test|yarn\s+test|cargo\s+test|go\s+test|make\s+test|python3?\s+-m\s+unittest)\b/i;
const COMMIT_CMD_RE = /\bgit\b[^\n]*\bcommit\b/i;
const PATCH_FILE_RE = /^\*\*\*\s+(?:Add|Update|Delete)\s+File:\s*(.+)$/gm;
const LISTED_FILE_RE = /(?:`([^`\n]+?\.(?:py|ts|tsx|js|jsx|mjs|cjs|html|css|json|csv|md|sh|yml|yaml|toml))`|\[([^\]\n]+?\.(?:py|ts|tsx|js|jsx|mjs|cjs|html|css|json|csv|md|sh|yml|yaml|toml))\])/gi;

interface ObservedWork {
  hadWriteTool: boolean;
  hadExecTool: boolean;
  ranTest: boolean;
  ranCommit: boolean;
  ranScriptOrWriteCmd: boolean;
  writtenFiles: Set<string>;
}

function normalizeClaimPath(raw: string): string {
  return raw.trim().replace(/^\.?\/+/, '').replace(/^[^/]+\/(?=bench_|src\/|test\/|tests\/|router\/)/, '');
}

function recordToolExecution(call: GeminiToolCall, result: string, observed: ObservedWork): void {
  if (result.startsWith('Error:')) return;
  const name = call.function.name;
  let args: Record<string, unknown> = {};
  try {
    const parsed = JSON.parse(call.function.arguments || '{}');
    if (parsed && typeof parsed === 'object') args = parsed as Record<string, unknown>;
  } catch { /* ignore malformed args */ }
  if (name === 'apply_patch' && typeof args.patch === 'string') {
    for (const match of args.patch.matchAll(PATCH_FILE_RE)) {
      const p = normalizeClaimPath(match[1] ?? '');
      if (p) {
        observed.writtenFiles.add(p);
        const base = p.split('/').pop();
        if (base) observed.writtenFiles.add(base);
      }
    }
  } else if (name === 'exec_command' && typeof args.cmd === 'string') {
    const cmd = args.cmd;
    if (TEST_CMD_RE.test(cmd)) observed.ranTest = true;
    if (COMMIT_CMD_RE.test(cmd)) observed.ranCommit = true;
    if (/(?:>|\btee\b|\bcat\b|\bpython3?\b|\bnode\b|\btouch\b|\bcp\b|\bmv\b)/.test(cmd) &&
        !/^\s*(?:git\s+status|python3?\s+--version|ls\b|pwd\b)/.test(cmd)) {
      observed.ranScriptOrWriteCmd = true;
    }
  }
}

export function detectGhostCompletion(text: string, observed: ObservedWork, afterRecoveryNudge: boolean): string | null {
  if (!text || !WORK_CLAIM_RE.test(text)) return null;
  const missing: string[] = [];
  if (observed.hadExecTool && !observed.ranTest && TEST_PASS_CLAIM_RE.test(text)) {
    missing.push('you claimed tests passed, but you never executed a test command via `exec_command`');
  }
  if (observed.hadExecTool && !observed.ranCommit && COMMIT_CLAIM_RE.test(text)) {
    missing.push('you claimed changes were committed, but you never ran `git commit` via `exec_command`');
  }
  if (observed.hadWriteTool && !observed.ranScriptOrWriteCmd) {
    const createdSection = /(?:^|\n)#{1,4}\s*(?:Files\s+Created|Created\s+Files)[^\n]*\n([\s\S]{0,3000})/i.exec(text);
    if (createdSection) {
      const unclaimed: string[] = [];
      for (const m of createdSection[1]!.matchAll(LISTED_FILE_RE)) {
        const raw = (m[1] || m[2] || '').trim();
        const norm = normalizeClaimPath(raw);
        const base = norm.split('/').pop() || norm;
        if (!observed.writtenFiles.has(norm) && !observed.writtenFiles.has(base)) {
          unclaimed.push(raw);
        }
      }
      if (unclaimed.length >= 2) {
        missing.push('you listed files as created (' + unclaimed.slice(0, 6).join(', ') + ') that were never written via `apply_patch`');
      }
    }
  }
  if (!missing.length && afterRecoveryNudge && (observed.hadWriteTool || observed.hadExecTool)) {
    if (TEST_PASS_CLAIM_RE.test(text) || COMMIT_CLAIM_RE.test(text) || /\bFiles\s+Created\b/i.test(text)) {
      missing.push('you returned a completion summary right after a recovery nudge without executing any local tool calls');
    }
  }
  if (!missing.length) return null;
  const writtenList = [...observed.writtenFiles].filter(p => p.includes('/')).slice(0, 10);
  return 'The workspace still does not have the completed work on disk (' + missing.join('; ') + '). ' +
    (writtenList.length ? 'Files written on disk so far: ' + writtenList.join(', ') + '. ' : 'No files have been written on disk yet. ') +
    'Please call `apply_patch` to write the remaining files in the workspace and `exec_command` to generate data, run the tests, and commit before summarizing.';
}

interface Tools {
  catalog: GeminiTool[];
  instruction: string;
  invoke(call: GeminiToolCall): Promise<string>;
}

function toolMessage(call: GeminiToolCall, content: string): GeminiMessage {
  return { role: 'tool', content, tool_call_id: call.id, name: call.function.name };
}

export function recoverGeminiChat(chat: GeminiChat): GeminiChat {
  if (!chat.running) return chat;
  const messages = [...chat.messages];
  const pending = new Map<string, GeminiToolCall>();
  for (const message of messages) {
    if (message.role === 'assistant') {
      pending.clear();
      for (const call of message.tool_calls ?? []) pending.set(call.id, call);
    } else if (message.role === 'tool') {
      pending.delete(message.tool_call_id);
    }
  }
  messages.push(...[...pending.values()].map(call => toolMessage(call, INTERRUPTED)));
  return { ...chat, messages, running: undefined, status: 'The previous turn was interrupted.' };
}

export async function runGeminiTurn(
  admitted: GeminiChat,
  input: GeminiSend,
  client: Pick<GeminiClient, 'complete'>,
  signal: AbortSignal,
  tools: Tools | null,
  publish: (chat: GeminiChat) => Promise<void>,
  progress: (event: GeminiProgress) => void,
  maxToolRounds = MAX_TOOL_ROUNDS
): Promise<GeminiChat> {
  let chat = admitted;
  const emit = (event: GeminiUpdate): void => progress({ ...event, chatId: chat.id });
  const append = async (message: GeminiMessage) => {
    const next = { ...chat, messages: [...chat.messages, message] };
    await publish(next);
    chat = next;
    emit({ kind: 'message', message });
  };
  let status: string | undefined;
  let nudges = 0;
  let pendingRecoveryPrompt: string | null = null;
  const observed: ObservedWork = {
    hadWriteTool: Boolean(tools?.catalog.some(t => t.function.name === 'apply_patch')),
    hadExecTool: Boolean(tools?.catalog.some(t => t.function.name === 'exec_command')),
    ranTest: false,
    ranCommit: false,
    ranScriptOrWriteCmd: false,
    writtenFiles: new Set<string>()
  };
  try {
    for (let round = 0; ; round++) {
      signal.throwIfAborted();
      emit({ kind: 'round' });
      const baseMessages: GeminiMessage[] = tools
        ? [{ role: 'system', content: tools.instruction }, ...chat.messages]
        : chat.messages;
      const messages: GeminiMessage[] = pendingRecoveryPrompt
        ? [...baseMessages, { role: 'user', content: pendingRecoveryPrompt }]
        : baseMessages;
      const hasTools = Boolean(tools?.catalog.length);
      const canRecover = hasTools && nudges < MAX_RECOVERY_NUDGES;
      let bufferedText = '';
      const answer = await client.complete({
        messages,
        model: input.model,
        reasoning_effort: input.effort,
        ...(hasTools ? { tools: tools!.catalog } : {})
      }, signal, text => {
        if (hasTools) bufferedText += text;
        else emit({ kind: 'text', text });
      }, () => {
        if (hasTools) bufferedText = '';
      });
      signal.throwIfAborted();
      const calls = answer.tool_calls ?? [];
      if (calls.length && !hasTools) throw new Error('The Gemini service requested tools while folder tools were off.');
      const answerText = answer.content ?? '';
      const isFalseLimit = !calls.length && canRecover && FALSE_LIMIT_RE.test(answerText);
      const ghostReason = !calls.length && canRecover && !isFalseLimit
        ? detectGhostCompletion(answerText, observed, Boolean(pendingRecoveryPrompt))
        : null;
      if (isFalseLimit || ghostReason) {
        // Drop the poisoned refusal or ghost cloud-sandbox summary from chat.messages so upstream
        // chatcode misses the tainted web chat (cid) and replays cleanly on a fresh conversation.
        pendingRecoveryPrompt = ghostReason ?? RECOVERY_NUDGE;
        nudges += 1;
        continue;
      }
      pendingRecoveryPrompt = null;
      if (bufferedText) {
        const visibleText = calls.length ? stripFalseLimitParagraphs(bufferedText) : bufferedText;
        if (visibleText) emit({ kind: 'text', text: visibleText });
      }
      await append(answer);
      if (!calls.length) break;

      // Persist requests before running them, and each result before admitting another
      // invocation. A restart can fill a missing result, but never repeats its side effect.
      for (const call of calls) {
        let content: string;
        if (signal.aborted || round >= maxToolRounds) {
          content = 'Error: this tool call was skipped because the turn stopped.';
        } else {
          emit({ kind: 'tool', name: call.function.name, id: call.id, arguments: call.function.arguments });
          try {
            content = await tools!.invoke(call);
          } catch (error) {
            content = 'Error: ' + (error instanceof Error ? error.message : 'The tool failed.').slice(0, 1000);
          }
          recordToolExecution(call, content, observed);
          emit({ kind: 'tool_result', name: call.function.name, id: call.id, content, isError: content.startsWith('Error:') });
        }
        await append(toolMessage(call, content));
      }
      if (round >= maxToolRounds) {
        status = 'Reached the tool limit for this turn.';
        break;
      }
    }
  } catch (error) {
    chat = recoverGeminiChat(chat);
    status = signal.aborted ? 'Stopped.' : error instanceof Error ? error.message : 'The Gemini turn failed.';
  }
  const settled = { ...chat, running: undefined, status };
  await publish(settled);
  return settled;
}
