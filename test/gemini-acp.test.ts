import { PassThrough } from 'node:stream';
import { afterEach, expect, it } from 'vitest';
import { GeminiAcpServer } from '../src/main/gemini/acp-server.js';
import type { GeminiMessage } from '../src/shared/gemini.js';
import { makeTempDir, removeTempDir, writeTree } from './helpers.js';

let tmp: string | undefined;
afterEach(async () => { if (tmp) { await removeTempDir(tmp); tmp = undefined; } });

function createHarness(complete: (req: { model: string; reasoning_effort?: string; messages: GeminiMessage[] }, onText: (t: string) => void) => Promise<Extract<GeminiMessage, { role: 'assistant' }>>) {
  const input = new PassThrough();
  const output = new PassThrough();
  const lines: Array<Record<string, unknown>> = [];
  const waiters: Array<() => void> = [];
  let buf = '';
  output.setEncoding('utf8');
  output.on('data', (chunk: string) => {
    buf += chunk;
    let idx: number;
    while ((idx = buf.indexOf('\n')) !== -1) {
      const line = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 1);
      if (line) {
        lines.push(JSON.parse(line));
        waiters.splice(0).forEach(fn => fn());
      }
    }
  });
  const server = new GeminiAcpServer(input, output, {
    client: {
      models: async () => ['gemini-web-4-hydrogen', 'gemini-web-4-neon'],
      complete: async (req, _signal, onText) => complete(req, onText)
    }
  });
  server.start();
  let nextId = 1;
  async function rpc(method: string, params: Record<string, unknown> = {}) {
    const id = nextId++;
    input.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n');
    while (true) {
      const found = lines.find(m => m.id === id);
      if (found) return found;
      await new Promise<void>(resolve => waiters.push(resolve));
    }
  }
  return { server, rpc, lines, input };
}

it('advertises models/thought_level, executes cwd tools, and streams ACP updates', async () => {
  tmp = await makeTempDir();
  await writeTree(tmp, { 'hello.txt': 'from-acp-workspace' });
  const seenRequests: Array<{ model: string; effort?: string }> = [];
  let turn = 0;
  const { rpc, lines, server } = createHarness(async (req, onText) => {
    seenRequests.push({ model: req.model, effort: req.reasoning_effort });
    turn += 1;
    if (turn === 1) {
      return {
        role: 'assistant',
        content: null,
        tool_calls: [{ id: 'tc_1', type: 'function', function: { name: 'read', arguments: '{"paths":["hello.txt"]}' } }]
      };
    }
    onText('Contents: from-acp-workspace');
    return { role: 'assistant', content: 'Contents: from-acp-workspace' };
  });

  const init = await rpc('initialize', { protocolVersion: 1 });
  expect((init.result as Record<string, unknown>).protocolVersion).toBe(1);

  const created = await rpc('session/new', { cwd: tmp });
  const sessionResult = created.result as { sessionId: string; configOptions: Array<{ id: string; currentValue: string }> };
  expect(sessionResult.configOptions.find(o => o.id === 'model')?.currentValue).toBe('gemini-web-4-hydrogen');
  expect(sessionResult.configOptions.find(o => o.id === 'thought_level')?.currentValue).toBe('medium');

  await rpc('session/set_config_option', { sessionId: sessionResult.sessionId, configId: 'thought_level', value: 'high' });

  const prompt = await rpc('session/prompt', {
    sessionId: sessionResult.sessionId,
    prompt: [{ type: 'text', text: 'Read hello.txt' }]
  });
  expect(prompt.result).toEqual({ stopReason: 'end_turn' });
  expect(seenRequests).toEqual([
    { model: 'gemini-web-4-hydrogen', effort: 'high' },
    { model: 'gemini-web-4-hydrogen', effort: 'high' }
  ]);

  const updates = lines
    .filter(m => m.method === 'session/update')
    .map(m => (m.params as { update: Record<string, unknown> }).update);
  expect(updates.some(u => u.sessionUpdate === 'tool_call' && u.toolCallId === 'tc_1')).toBe(true);
  expect(updates.some(u => u.sessionUpdate === 'tool_call_update' && u.toolCallId === 'tc_1' && u.status === 'completed' && String(u.rawOutput).includes('from-acp-workspace'))).toBe(true);
  expect(updates.some(u => u.sessionUpdate === 'agent_message_chunk' && (u.content as { text: string }).text === 'Contents: from-acp-workspace')).toBe(true);
  await server.shutdown();
});

it('handles dot-path reads, unified-diff apply_patch hunks, and preserves tool metadata on updates', async () => {
  tmp = await makeTempDir();
  await writeTree(tmp, { 'app.py': 'x = 1\ny = 2\n' });
  let turn = 0;
  const { rpc, lines, server } = createHarness(async (_req, onText) => {
    turn += 1;
    if (turn === 1) {
      return {
        role: 'assistant',
        content: null,
        tool_calls: [{ id: 'tc_dot', type: 'function', function: { name: 'read', arguments: '{"paths":["."]}' } }]
      };
    }
    if (turn === 2) {
      const patch = '*** Begin Patch\n*** Update File: ./app.py\n@@ -1,2 +1,2 @@\n x = 1\n-y = 2\n+y = 42\n*** End Patch';
      return {
        role: 'assistant',
        content: null,
        tool_calls: [{ id: 'tc_patch', type: 'function', function: { name: 'apply_patch', arguments: JSON.stringify({ patch }) } }]
      };
    }
    onText('Updated app.py');
    return { role: 'assistant', content: 'Updated app.py' };
  });

  const created = await rpc('session/new', { cwd: tmp });
  const sessionId = (created.result as { sessionId: string }).sessionId;
  const prompt = await rpc('session/prompt', { sessionId, prompt: [{ type: 'text', text: 'Update y to 42' }] });
  expect(prompt.result).toEqual({ stopReason: 'end_turn' });

  const updates = lines
    .filter(m => m.method === 'session/update')
    .map(m => (m.params as { update: Record<string, unknown> }).update);
  const dotDone = updates.find(u => u.sessionUpdate === 'tool_call_update' && u.toolCallId === 'tc_dot');
  expect(dotDone?.status).toBe('completed');
  expect(dotDone?.title).toBe('Read .');
  expect(String(dotDone?.rawOutput)).toContain('app.py');

  const patchDone = updates.find(u => u.sessionUpdate === 'tool_call_update' && u.toolCallId === 'tc_patch');
  expect(patchDone?.status).toBe('completed');
  expect(patchDone?.title).toBe('Edit ./app.py');
  expect(Array.isArray(patchDone?.locations)).toBe(true);
  await server.shutdown();
});
