// Built renderer, preload, chat storage and Core tools against a loopback completion fixture.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { app, BrowserWindow } = require('electron');
const { defaultConfig } = require('./fixtures/app-defaults.cjs');

const model = 'gemini-web';
const marker = 'gemini-file-fixture-7281';
const commandMarker = 'gemini-command-fixture';
const requests = [];

function fixture(req, res) {
  void (async () => {
    res.setHeader('content-type', 'application/json');
    if (req.url === '/v1/models') {
      res.end(JSON.stringify({ data: [{ id: model }] }));
      return;
    }
    assert.equal(req.url, '/v1/chat/completions');
    let body = '';
    for await (const chunk of req) body += chunk;
    const input = JSON.parse(body);
    requests.push(input);
    assert.equal(input.model, model);
    assert.equal(input.stream, true);
    assert.equal(input.parallel_tool_calls, false);
    const tools = input.tools.map(tool => tool.function.name);
    assert.ok(tools.includes('read') && tools.includes('apply_patch') && tools.includes('exec_command'));
    const completed = input.messages.filter(row => row.role === 'tool');
    const actions = [
      { name: 'read', args: { paths: ['marker.txt'] } },
      { name: 'apply_patch', args: { patch: '*** Begin Patch\n*** Add File: written.txt\n+' + marker + '\n*** End Patch' } },
      { name: 'exec_command', args: { cmd: 'echo ' + commandMarker, tty: false, login: false } }
    ];
    res.setHeader('content-type', 'text/event-stream');
    const frame = (delta, finish_reason) => 'data: ' + JSON.stringify({ choices: [{ delta, finish_reason }] }) + '\n\n';
    const action = actions[completed.length];
    if (action) {
      res.write(frame({ tool_calls: [{ index: 0, id: 'call_' + completed.length, type: 'function',
        function: { name: action.name, arguments: JSON.stringify(action.args) } }] }, null));
      res.write(frame({}, 'tool_calls'));
    } else {
      assert.ok(completed[0].content.includes(marker), completed[0].content);
      assert.ok(!completed[1].content.startsWith('Error:'), completed[1].content);
      assert.ok(completed[2].content.includes(commandMarker), completed[2].content);
      res.write(frame({ content: 'Read, wrote and ran: **' + marker + '**' }, null));
      res.write(frame({}, 'stop'));
    }
    res.end('data: [DONE]\n\n');
  })().catch(error => {
    console.error(error);
    res.destroy(error);
  });
}

async function until(description, lookup, ms = 20_000) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    const value = await lookup();
    if (value) return value;
    await new Promise(resolve => setTimeout(resolve, 50));
  }
  throw new Error('Timed out waiting for ' + description);
}

void (async () => {
  const userData = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'cos-gemini-')));
  app.setPath('userData', userData);
  const local = !process.argv.includes('--live');
  const server = local ? http.createServer(fixture) : null;
  try {
    const root = path.join(userData, 'project');
    await fs.mkdir(root);
    await fs.writeFile(path.join(root, 'marker.txt'), marker);
    const config = defaultConfig();
    config.roots = [{ name: 'project', path: root }];
    config.capabilities = { ...config.capabilities, create: true, edit: true, command: true };
    config.ui = { ...config.ui, autoConnect: false, minimizeToTray: false, lastSeenVersion: app.getVersion() };
    config.sessions.record = false;
    await fs.writeFile(path.join(userData, 'config.json'), JSON.stringify(config));
    if (server) {
      await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
      process.env.COS_GEMINI_BASE_URL = 'http://127.0.0.1:' + server.address().port + '/v1';
    }
    process.env.CLF_BRIDGE_PORTS = '0';
    require('../out/main/index.js');
    const findWindow = page => BrowserWindow.getAllWindows().find(win => win.webContents.getURL().endsWith('/' + page));
    const main = await until('main window', () => findWindow('index.html'));
    const js = (win, code) => win.webContents.executeJavaScript(code);
    await until('Gemini launcher', () => js(main, '!!document.getElementById("sidebarGemini") && !!window.api'));
    await js(main, 'document.getElementById("sidebarGemini").click()');
    let win = await until('Gemini window', () => findWindow('gemini.html'));
    await until('model discovery', () => js(win, 'document.getElementById("model")?.options.length > 0'));
    const prompt = 'Use read with paths set to ["marker.txt"]. Report the exact text from the tool result.';
    await js(win, `(() => {
      const byId = id => document.getElementById(id);
      byId('folder').value = 'project';
      byId('folder').dispatchEvent(new Event('change'));
      byId('prompt').value = ${JSON.stringify(prompt)};
      byId('prompt').dispatchEvent(new Event('input'));
      byId('send').click();
    })()`);
    await until('completed tool turn', () => js(win,
      'document.getElementById("stop").hidden && document.querySelectorAll("details").length > 0'), local ? 30_000 : 150_000);
    assert.ok((await js(win, 'document.querySelector("article.assistant:last-child")?.textContent'))?.includes(marker));
    assert.equal(await js(win, 'document.querySelectorAll("#chats button").length'), 1);
    if (local) {
      assert.equal(requests.length, 4);
      assert.equal(await fs.readFile(path.join(root, 'written.txt'), 'utf8'), marker + '\n');
    }
    win.destroy();
    await js(main, 'document.getElementById("sidebarGemini").click()');
    win = await until('reopened Gemini window', () => findWindow('gemini.html'));
    await until('restored transcript', () => js(win, `document.getElementById("messages")?.textContent.includes(${JSON.stringify(marker)})`));
    const saved = JSON.parse(await fs.readFile(path.join(userData, 'state/gemini-chats.json'), 'utf8'));
    assert.equal(saved[0].messages.at(-1).role, 'assistant');
    console.log('PASS Gemini: model list, streamed reply, folder tools and restored local history');
  } finally {
    server?.closeAllConnections();
    server?.close();
    await fs.rm(userData, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
})().then(() => app.exit(0), error => {
  console.error(error);
  app.exit(1);
});
