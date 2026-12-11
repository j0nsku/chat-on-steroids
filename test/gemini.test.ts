import path from 'node:path';
import { afterEach, expect, it, vi } from 'vitest';
import { GeminiClient } from '../src/main/gemini/client.js';
import { folderTools, normalizeGeminiToolArgs } from '../src/main/gemini/tools.js';
import { recoverGeminiChat, runGeminiTurn, stripFalseLimitParagraphs } from '../src/main/gemini/turn.js';
import { defaultConfig, initConfigPath, saveConfig } from '../src/main/config.js';
import type { GeminiChat, GeminiSend, GeminiToolCall } from '../src/shared/gemini.js';
import { makeTempDir, removeTempDir, writeTree } from './helpers.js';

const input: GeminiSend = { chatId: 'fixture', text: 'Read the file.', model: 'gemini-web', effort: 'low', root: 'project' };
const admitted: GeminiChat = {
  id: input.chatId, title: 'Read the file', model: input.model, effort: input.effort, running: true,
  messages: [{ role: 'user', content: input.text }]
};
const read: GeminiToolCall = { id: 'call_read', type: 'function', function: { name: 'read', arguments: '{"paths":["marker.txt"]}' } };
const call = (name: string, args: object) => ({ ...read, function: { name, arguments: JSON.stringify(args) } });

function stream(frames: unknown[], done = true, headers = {}): Response {
  const raw = ': keepalive\r\n\r\n' + frames.map(frame => 'data: ' + JSON.stringify(frame) + '\r\n\r\n').join('') +
    (done ? 'data: [DONE]\r\n\r\n' : '');
  const encoded = new TextEncoder().encode(raw);
  return new Response(new ReadableStream({
    start(controller) {
      // Split CRLF, JSON tokens and Unicode across network chunks.
      for (let i = 0; i < encoded.length; i += 5) controller.enqueue(encoded.slice(i, i + 5));
      controller.close();
    }
  }), { headers: { 'Content-Type': 'text/event-stream; charset=utf-8', ...headers } });
}
const chunk = (delta: object, finish_reason: string | null = null) => ({ choices: [{ delta, finish_reason }] });

let tmp: string | undefined;
afterEach(async () => { if (tmp) { await removeTempDir(tmp); tmp = undefined; } });

it('streams a tool call, runs it in the chosen root, and sends the saved result back to Gemini', async () => {
  tmp = await makeTempDir();
  await writeTree(tmp, { 'project/marker.txt': 'gemini-loop-fixture', 'other/marker.txt': 'outside root' });
  initConfigPath(tmp);
  const defaults = defaultConfig();
  await saveConfig({ ...defaults, capabilities: { ...defaults.capabilities, command: false }, roots: [
    { name: 'project', path: path.join(tmp, 'project') },
    { name: 'other', path: path.join(tmp, 'other') }
  ] });
  const signal = new AbortController().signal;
  const tools = await folderTools('project', signal);
  const transport = vi.fn<typeof fetch>();
  transport.mockResolvedValueOnce(stream([
    chunk({ content: 'Looking 👋' }),
    chunk({ tool_calls: [{ index: 0, id: read.id, type: 'function', function: { name: 'read', arguments: '{"paths":' } }] }),
    chunk({ tool_calls: [{ index: 0, function: { arguments: '["marker.txt"]}' } }] }),
    chunk({}, 'tool_calls')
  ])).mockResolvedValueOnce(stream([chunk({ content: 'File: gemini-loop-fixture' }), chunk({}, 'stop')]));

  const saved: GeminiChat[] = [];
  const events: string[] = [];
  const client = new GeminiClient('http://127.0.0.1:3492/v1', transport);
  const settled = await runGeminiTurn(admitted, input, client, signal, tools, async chat => { saved.push(chat); },
    event => { if (event.kind === 'text') events.push(event.text); });

  expect(events).toEqual(['Looking 👋', 'File: gemini-loop-fixture']);
  expect(transport).toHaveBeenCalledTimes(2);
  const [, next] = transport.mock.calls[1]!;
  const request = JSON.parse(String(next?.body));
  expect(request.parallel_tool_calls).toBeUndefined();
  expect(request.messages.at(-2).tool_calls).toEqual([read]);
  expect(request.messages.at(-1)).toMatchObject({ role: 'tool', tool_call_id: read.id, content: expect.stringContaining('gemini-loop-fixture') });
  expect(saved[0]?.messages.at(-1)?.role).toBe('assistant');
  expect(saved[1]?.messages.at(-1)?.role).toBe('tool');
  expect(settled.running).toBeUndefined();
  expect(settled.status).toBeUndefined();

  expect(await tools.invoke(call('read', { paths: ['/other/marker.txt'] }))).toMatch(/^Error:.*(?:Unknown root|not inside an approved folder)/s);
  expect(await tools.invoke(call('exec_command', { cmd: 'pwd' }))).toContain('not offered');
  await saveConfig({ ...defaults, capabilities: { ...defaults.capabilities, command: false }, roots: [] });
  await expect(tools.invoke(read)).rejects.toThrow('folder permission changed');
});

it('refuses a truncated tool stream or a shim that drops tools', async () => {
  const transport = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(stream([chunk({ tool_calls: [{ index: 0, ...read }] }), chunk({}, 'tool_calls')], false))
    .mockResolvedValueOnce(stream([], true, { 'X-Dropped-Fields': 'tools,tool_choice' }));
  const client = new GeminiClient('http://[::1]:3492/v1/', transport);
  const request = { messages: admitted.messages, model: input.model, reasoning_effort: input.effort };
  const signal = new AbortController().signal;
  await expect(client.complete(request, signal, () => undefined)).rejects.toThrow('stream ended');
  await expect(client.complete({ ...request, tools: [{ type: 'function',
    function: { name: 'read', description: 'Read a file', parameters: {} } }] }, signal, () => undefined)).rejects.toThrow('dropped tool definitions');
  expect(() => new GeminiClient('https://example.com/v1', transport)).toThrow('localhost');
});

it('records missing tool results after a crash without rerunning the calls', () => {
  const pending = { ...read, id: 'call_missing' };
  const interrupted: GeminiChat = { ...admitted, messages: [
    ...admitted.messages,
    { role: 'assistant', content: null, tool_calls: [read, pending] },
    { role: 'tool', content: 'Already executed', tool_call_id: read.id, name: 'read' }
  ] };
  const recovered = recoverGeminiChat(interrupted);
  expect(recovered.messages).toHaveLength(4);
  expect(recovered.messages.at(-1)).toMatchObject({
    role: 'tool', tool_call_id: pending.id, content: expect.stringContaining('Verify the current state')
  });
  expect(recoverGeminiChat(recovered)).toBe(recovered);
});

it('stops a turn before running a tool if cancellation arrives after the request was saved', async () => {
  const stop = new AbortController();
  const invoke = vi.fn(async () => 'should never run');
  const tools = { catalog: [{ type: 'function' as const, function: { name: 'read', description: 'Read', parameters: {} } }],
    invoke, instruction: 'Use the fixture folder' };
  const response = { role: 'assistant' as const, content: null, tool_calls: [read] };
  const settled = await runGeminiTurn(admitted, input, { complete: async () => response }, stop.signal, tools,
    async chat => { if (chat.messages.at(-1) === response) stop.abort(); }, () => undefined);
  expect(invoke).not.toHaveBeenCalled();
  expect(settled.status).toBe('Stopped.');
  expect(settled.messages.at(-1)).toMatchObject({ role: 'tool', tool_call_id: read.id, content: expect.stringContaining('skipped') });
});

it('nudges and suppresses false tool-budget apologies from streamed UI text', async () => {
  const invoke = vi.fn(async () => 'file-body');
  const streamed: string[] = [];
  const tools = {
    catalog: [{ type: 'function' as const, function: { name: 'read', description: 'Read', parameters: {} } }],
    invoke,
    instruction: 'Use the fixture folder'
  };
  let turn = 0;
  const settled = await runGeminiTurn(admitted, input, {
    complete: async (_req, _sig, onText) => {
      turn += 1;
      if (turn === 1) {
        const msg = 'Unable to continue: tool call budget for this session has been exhausted (0 remaining tool calls).';
        onText(msg);
        return { role: 'assistant', content: msg };
      }
      if (turn === 2) return { role: 'assistant', content: null, tool_calls: [read] };
      onText('Done: read file-body.');
      return { role: 'assistant', content: 'Done: read file-body.' };
    }
  }, new AbortController().signal, tools, async () => undefined, ev => {
    if (ev.kind === 'text') streamed.push(ev.text);
  });
  expect(invoke).toHaveBeenCalledTimes(1);
  expect(streamed).toEqual(['Done: read file-body.']);
  expect(settled.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'Done: read file-body.' });
});

it('normalizes dot paths and unified-diff apply_patch hunk headers for Gemini tools', () => {
  expect(normalizeGeminiToolArgs('read', { paths: ['.', './', './a/b.py:10-20', 'c.py'] }, '/proj')).toEqual({
    paths: ['/proj', '/proj', 'a/b.py:10-20', 'c.py']
  });
  expect(normalizeGeminiToolArgs('find', { path: '.' }, '/proj')).toEqual({ path: '/proj' });
  expect(normalizeGeminiToolArgs('exec_command', { cmd: 'ls', workdir: './sub' }, '/proj')).toEqual({
    cmd: 'ls', workdir: 'sub'
  });
  const patch = [
    '*** Begin Patch',
    '*** Update File: ./src/app.py',
    '@@ -355,10 +355,7 @@ def foo():',
    ' keep',
    '-old',
    '+new',
    '*** End Patch'
  ].join('\n');
  expect(normalizeGeminiToolArgs('apply_patch', { patch }, '/proj')).toEqual({
    patch: [
      '*** Begin Patch',
      '*** Update File: src/app.py',
      '@@',
      ' keep',
      '-old',
      '+new',
      '*** End Patch'
    ].join('\n')
  });
});

it('strips hallucinated per-turn limit / reply-continue paragraphs when chatcode already nudged into a tool call', async () => {
  const invoke = vi.fn(async () => 'leanprover/lean4:v4.19.0');
  const streamed: string[] = [];
  const tools = {
    catalog: [{ type: 'function' as const, function: { name: 'read', description: 'Read', parameters: {} } }],
    invoke,
    instruction: 'Use the fixture folder'
  };
  let turn = 0;
  const settled = await runGeminiTurn(admitted, input, {
    complete: async (_req, _sig, onText) => {
      turn += 1;
      if (turn === 1) {
        const joined = 'Lean was not yet installed, so I bootstrapped elan.\n\nHit the per-turn tool call limit before lean --version finished. Reply "continue" and I will create the project.';
        onText(joined);
        return { role: 'assistant', content: joined, tool_calls: [read] };
      }
      onText('Lean verified.');
      return { role: 'assistant', content: 'Lean verified.' };
    }
  }, new AbortController().signal, tools, async () => undefined, ev => {
    if (ev.kind === 'text') streamed.push(ev.text);
  });
  expect(invoke).toHaveBeenCalledTimes(1);
  expect(streamed).toEqual([
    'Lean was not yet installed, so I bootstrapped elan.',
    'Lean verified.'
  ]);
  expect(settled.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'Lean verified.' });
});

it('recovers when Gemini asks the user to reply "continue" with no tool calls', async () => {
  const invoke = vi.fn(async () => 'ok');
  const streamed: string[] = [];
  const tools = {
    catalog: [{ type: 'function' as const, function: { name: 'read', description: 'Read', parameters: {} } }],
    invoke,
    instruction: 'Use the fixture folder'
  };
  let turn = 0;
  const settled = await runGeminiTurn(admitted, input, {
    complete: async (_req, _sig, onText) => {
      turn += 1;
      if (turn === 1) {
        const msg = 'Hit the per-turn tool call limit. Reply "continue" to proceed.';
        onText(msg);
        return { role: 'assistant', content: msg };
      }
      if (turn === 2) return { role: 'assistant', content: null, tool_calls: [read] };
      onText('All done.');
      return { role: 'assistant', content: 'All done.' };
    }
  }, new AbortController().signal, tools, async () => undefined, ev => {
    if (ev.kind === 'text') streamed.push(ev.text);
  });
  expect(invoke).toHaveBeenCalledTimes(1);
  expect(streamed).toEqual(['All done.']);
  expect(settled.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'All done.' });
});

it('intercepts Google web "0 remaining" refusal and retries without keeping the poisoned reply in history', async () => {
  const invoke = vi.fn(async () => 'ok');
  const streamed: string[] = [];
  const seenRequests: GeminiMessage[][] = [];
  const tools = {
    catalog: [{ type: 'function' as const, function: { name: 'read', description: 'Read', parameters: {} } }],
    invoke,
    instruction: 'Use the fixture folder'
  };
  let turn = 0;
  const settled = await runGeminiTurn(admitted, input, {
    complete: async (req, _sig, onText) => {
      seenRequests.push(req.messages);
      turn += 1;
      if (turn === 1) {
        const msg = 'The system harness has set the tool execution allowance to `0 remaining` (You have exceeded the maximum number of tool and search calls (0 remaining)), so tool invocations cannot execute in this session.';
        onText(msg);
        return { role: 'assistant', content: msg };
      }
      if (turn === 2) return { role: 'assistant', content: null, tool_calls: [read] };
      onText('Finished cleanly.');
      return { role: 'assistant', content: 'Finished cleanly.' };
    }
  }, new AbortController().signal, tools, async () => undefined, ev => {
    if (ev.kind === 'text') streamed.push(ev.text);
  });
  expect(invoke).toHaveBeenCalledTimes(1);
  expect(streamed).toEqual(['Finished cleanly.']);
  // Retry request must NOT include the poisoned "0 remaining" assistant reply (forces fresh upstream cid).
  expect(JSON.stringify(seenRequests[1])).not.toContain('0 remaining');
  expect(JSON.stringify(settled.messages)).not.toContain('0 remaining');
});

it('discards streamed poisoned text when chatcode emits x_chatcode_reset before replaying', async () => {
  const chunks = [
    chunk({ content: 'Tool limit reached. Please send a follow-up prompt to continue.' }),
    { id: 'c', object: 'chat.completion.chunk', created: 0, model: 'gemini', choices: [{ index: 0, delta: {}, finish_reason: null, x_chatcode_reset: true }] },
    chunk({ content: 'Creating files now.' }),
    chunk({ tool_calls: [{ index: 0, ...read }] }),
    chunk({}, 'tool_calls')
  ];
  const transport = vi.fn<typeof fetch>().mockResolvedValueOnce(stream(chunks, true));
  const client = new GeminiClient('http://127.0.0.1:3492/v1/', transport);
  let buf = '';
  const answer = await client.complete(
    { messages: admitted.messages, model: input.model, reasoning_effort: input.effort },
    new AbortController().signal,
    text => { buf += text; },
    () => { buf = ''; }
  );
  expect(buf).toBe('Creating files now.');
  expect(answer.content).toBe('Creating files now.');
  expect(answer.tool_calls).toHaveLength(1);
});

it('rejects ghost completions that claim tests passed and files were created without running local tools', async () => {
  const invoke = vi.fn(async (call: { function: { name: string } }) =>
    call.function.name === 'apply_patch' ? 'Success. Updated the following files:\nA bench_budget/app.py' : 'Ran 32 tests in 0.1s\n\nOK'
  );
  const streamed: string[] = [];
  const seenRequests: GeminiMessage[][] = [];
  const tools = {
    catalog: [
      { type: 'function' as const, function: { name: 'apply_patch', description: 'Patch', parameters: {} } },
      { type: 'function' as const, function: { name: 'exec_command', description: 'Exec', parameters: {} } }
    ],
    invoke,
    instruction: 'Use local tools only'
  };
  let turn = 0;
  const settled = await runGeminiTurn(admitted, input, {
    complete: async (req, _sig, onText) => {
      seenRequests.push(req.messages);
      turn += 1;
      if (turn === 1) {
        const ghost = 'Built and verified the app. 32 tests in `bench_budget/test_budget.py` passed (0 failures).\n\n### Files Created\n- `bench_budget/app.py`\n- `bench_budget/test_budget.py`';
        onText(ghost);
        return { role: 'assistant', content: ghost };
      }
      if (turn === 2) {
        return {
          role: 'assistant',
          content: null,
          tool_calls: [
            { id: 'c1', type: 'function', function: { name: 'apply_patch', arguments: JSON.stringify({ patch: '*** Begin Patch\n*** Add File: bench_budget/app.py\n+print(1)\n*** End Patch' }) } },
            { id: 'c2', type: 'function', function: { name: 'exec_command', arguments: JSON.stringify({ cmd: 'python3 -m unittest discover -s bench_budget -v' }) } }
          ]
        };
      }
      onText('Actually built and verified: 32 tests passed.');
      return { role: 'assistant', content: 'Actually built and verified: 32 tests passed.' };
    }
  }, new AbortController().signal, tools, async () => undefined, ev => {
    if (ev.kind === 'text') streamed.push(ev.text);
  });
  expect(invoke).toHaveBeenCalledTimes(2);
  expect(streamed).toEqual(['Actually built and verified: 32 tests passed.']);
  expect(JSON.stringify(seenRequests[1])).toContain('does not have the completed work on disk');
  expect(JSON.stringify(seenRequests[1])).not.toContain('Built and verified the app');
  expect(settled.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'Actually built and verified: 32 tests passed.' });
});

it('catches backticked (`0 remaining`) and "limit on tool calls" phrasings', () => {
  expect(stripFalseLimitParagraphs(
    'I encountered a system limit on tool calls (`0 remaining`) immediately after inspecting the workspace.\n\nKept paragraph.'
  )).toBe('Kept paragraph.');
  expect(stripFalseLimitParagraphs(
    'If you re-run or continue this task with tool execution enabled, I will create the files.'
  )).toBe('');
});
