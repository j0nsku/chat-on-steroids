import type { GeminiEffort, GeminiMessage, GeminiToolCall } from '../../shared/gemini.js';

export interface GeminiTool {
  type: 'function';
  function: { name: string; description: string; parameters: Record<string, unknown> };
}

interface Completion {
  messages: GeminiMessage[];
  model: string;
  reasoning_effort: GeminiEffort;
  tools?: GeminiTool[];
  parallel_tool_calls?: boolean;
}

interface Delta {
  content?: string | null;
  tool_calls?: Array<{
    index: number;
    id?: string;
    type?: string;
    function?: { name?: string; arguments?: string };
  }>;
}

const DEFAULT_BASE_URL = 'http://127.0.0.1:3492/v1';
const MAX_STREAM_BYTES = 2 * 1024 * 1024;
export const MAX_REQUEST_BYTES = 4 * 1024 * 1024;
export const MAX_TOOL_CALLS = 12;

function loopbackUrl(value: string): URL {
  const url = new URL(value);
  if (!['http:', 'https:'].includes(url.protocol) || !['localhost', '127.0.0.1', '[::1]'].includes(url.hostname) ||
      url.username || url.password || url.search || url.hash) {
    throw new Error('COS_GEMINI_BASE_URL must be an HTTP(S) URL on localhost.');
  }
  url.pathname = url.pathname.replace(/\/+$/, '') + '/';
  return url;
}

function providerError(status: number, message?: unknown): Error {
  const detail = typeof message === 'string' ? message.slice(0, 1000) : 'See the Gemini service logs.';
  return new Error('Gemini service returned ' + status + '. ' + detail);
}

export class GeminiClient {
  private url: URL;

  constructor(value = process.env.COS_GEMINI_BASE_URL || DEFAULT_BASE_URL, private readonly transport = fetch) {
    this.url = loopbackUrl(value);
  }

  private async request(path: string, init: RequestInit): Promise<Response> {
    let response: Response;
    try {
      response = await this.transport(new URL(path, this.url), { ...init, redirect: 'error' });
    } catch (error) {
      init.signal?.throwIfAborted();
      throw new Error('Could not reach the Gemini service at ' + this.url.href + '. Check that chatcode or the Gemini shim is running.', { cause: error });
    }
    if (!response.ok) {
      const payload = await response.json().catch(() => null);
      throw providerError(response.status, payload?.error?.message);
    }
    return response;
  }

  async models(): Promise<string[]> {
    const response = await this.request('models', { signal: AbortSignal.timeout(10_000) });
    const data = (await response.json()).data;
    if (!Array.isArray(data)) throw new Error('The Gemini service returned an invalid model list.');
    const ids = data.map(model => model?.id).filter((id): id is string =>
      typeof id === 'string' && /^gemini[\w.-]{0,127}$/i.test(id));
    if (!ids.length) throw new Error('The Gemini service did not list any Gemini models.');
    return [...new Set(ids)];
  }

  async complete(input: Completion, signal: AbortSignal, onText: (chunk: string) => void, onReset?: () => void): Promise<Extract<GeminiMessage, { role: 'assistant' }>> {
    const body = JSON.stringify({ ...input, stream: true });
    if (Buffer.byteLength(body) > MAX_REQUEST_BYTES) {
      throw new Error('This chat is too large to send. Start a new Gemini chat.');
    }
    const response = await this.request('chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body,
      signal: AbortSignal.any([signal, AbortSignal.timeout(20 * 60_000)])
    });
    if (input.tools?.length && response.headers.get('x-dropped-fields')?.split(',').some(field => field.trim() === 'tools')) {
      await response.body?.cancel();
      throw new Error('The Gemini shim dropped tool definitions. Set COS_GEMINI_BASE_URL to chatcode to use folder tools.');
    }
    if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream')) {
      await response.body?.cancel();
      throw new Error('The Gemini service did not return a completion stream.');
    }

    let content = '';
    let finish: string | null = null;
    const calls = new Map<number, GeminiToolCall>();
    for await (const event of events(response.body)) {
      if (event === '[DONE]') {
        const toolCalls = [...calls].sort(([a], [b]) => a - b).map(([, call]) => call);
        if (!finish || (finish === 'tool_calls') !== Boolean(toolCalls.length) ||
            new Set(toolCalls.map(call => call.id)).size !== toolCalls.length ||
            toolCalls.some(call => !call.id || !call.function.name || !call.function.arguments)) {
          throw new Error('The Gemini service returned an incomplete completion.');
        }
        if (!toolCalls.length && !content.trim()) throw new Error('The Gemini service returned an empty reply.');
        return { role: 'assistant', content: content || null, ...(toolCalls.length ? { tool_calls: toolCalls } : {}) };
      }
      const payload = JSON.parse(event);
      if (payload?.error) throw new Error(String(payload.error.message || 'The Gemini stream reported an error.').slice(0, 1000));
      const choice = payload?.choices?.[0] as { delta?: Delta; finish_reason?: string | null; x_chatcode_reset?: boolean } | undefined;
      if (!choice) continue;
      if (choice.x_chatcode_reset) {
        content = '';
        calls.clear();
        onReset?.();
      }
      if (typeof choice.delta?.content === 'string' && choice.delta.content) {
        content += choice.delta.content;
        onText(choice.delta.content);
      }
      for (const part of choice.delta?.tool_calls ?? []) {
        if (!Number.isInteger(part.index) || part.index < 0 || part.index >= MAX_TOOL_CALLS ||
            (part.type && part.type !== 'function')) throw new Error('The Gemini service returned an invalid tool call.');
        const call = calls.get(part.index) ?? { id: '', type: 'function', function: { name: '', arguments: '' } };
        if (typeof part.id === 'string') call.id += part.id;
        if (typeof part.function?.name === 'string') call.function.name += part.function.name;
        if (typeof part.function?.arguments === 'string') call.function.arguments += part.function.arguments;
        calls.set(part.index, call);
      }
      finish = choice.finish_reason || finish;
    }
    throw new Error('The Gemini stream ended before the reply was complete.');
  }
}

async function* events(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let bytes = 0;
  let buffer = '';
  let data: string[] = [];
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      bytes += value.byteLength;
      if (bytes > MAX_STREAM_BYTES) throw new Error('The Gemini reply exceeded the stream limit.');
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';
      for (const raw of lines) {
        const line = raw.replace(/\r$/, '');
        if (!line) {
          if (data.length) yield data.join('\n');
          data = [];
        } else if (line.startsWith('data:')) {
          data.push(line.slice(5).replace(/^ /, ''));
        }
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
