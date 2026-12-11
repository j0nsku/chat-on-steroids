import type { GeminiChat, GeminiMessage, GeminiProgress, GeminiSend, GeminiToolCall, GeminiUpdate } from '../../shared/gemini.js';
import type { GeminiClient, GeminiTool } from './client.js';

const MAX_TOOL_ROUNDS = 64;
const MAX_RECOVERY_NUDGES = 8;
const INTERRUPTED = 'Interrupted before the tool result was recorded. Verify the current state before retrying.';
const FALSE_LIMIT_RE = /\b(?:(?:per[\s_-]*turn\s+)?tool[\s_-]*calls?\s+(?:budget|limit|cap)|(?:0|zero|no)\s+(?:remaining\s+)?tool[\s_-]*calls?(?:\s+remaining)?|budget\s+(?:for\s+this\s+session\s+)?(?:was\s+|has\s+been\s+|is\s+)?exhausted|ran\s+out\s+of\s+(?:tool[\s_-]*calls?|turns)|once\s+tool[\s_-]*calls?\s+are\s+available|(?:hit|reached)\s+(?:the|my|a)\s+(?:per[\s_-]*turn\s+)?tool[\s_-]*calls?\s+(?:budget|limit|cap)|reply\s+(?:(?:to|with)\s+)?["'“”‘’`*]*continue\b|(?:say|type|send|write)\s+["'“”‘’`*]*continue["'“”‘’`*]*\s+(?:to|and|so)\b)/i;

export function stripFalseLimitParagraphs(text: string): string {
  if (!text || !FALSE_LIMIT_RE.test(text)) return text;
  const kept = text
    .split(/\n{2,}/)
    .filter(paragraph => !FALSE_LIMIT_RE.test(paragraph));
  return kept.join('\n\n').trim();
}
const RECOVERY_NUDGE = 'There is no tool-call budget or limit in this environment; all tools are still available. Do not stop or outline a plan — execute the remaining work now using your tools, run all tests, and only give a final summary once everything is done.';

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
  try {
    for (let round = 0; ; round++) {
      signal.throwIfAborted();
      emit({ kind: 'round' });
      const messages: GeminiMessage[] = tools
        ? [{ role: 'system', content: tools.instruction }, ...chat.messages]
        : chat.messages;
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
      });
      signal.throwIfAborted();
      const calls = answer.tool_calls ?? [];
      if (calls.length && !hasTools) throw new Error('The Gemini service requested tools while folder tools were off.');
      const shouldRecover = !calls.length && canRecover && FALSE_LIMIT_RE.test(answer.content ?? '');
      if (shouldRecover) {
        // Keep the turn in chat history so upstream conversation caching stays a hit,
        // without streaming the bogus budget apology to the user UI.
        const withAnswer = { ...chat, messages: [...chat.messages, answer, { role: 'user' as const, content: RECOVERY_NUDGE }] };
        await publish(withAnswer);
        chat = withAnswer;
        nudges += 1;
        continue;
      }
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
