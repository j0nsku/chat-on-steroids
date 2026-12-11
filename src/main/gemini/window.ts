import { randomUUID } from 'node:crypto';
import path from 'node:path';
import { BrowserWindow, ipcMain, type IpcMainInvokeEvent } from 'electron';
import { z } from 'zod';
import { GEMINI_PROMPT_LIMIT, type GeminiChat, type GeminiChatSummary, type GeminiProgress } from '../../shared/gemini.js';
import { readDurable, writeDurableNow, writeDurableSoon } from '../durable.js';
import { GeminiClient, MAX_REQUEST_BYTES } from './client.js';
import { folderTools, geminiRoots } from './tools.js';
import { recoverGeminiChat, runGeminiTurn } from './turn.js';

const STATE = 'gemini-chats';
const MAX_CHATS = 20;
const DEFAULT_MODEL = 'gemini-web';
const chatId = z.string().uuid();
const sendSchema = z.object({
  chatId,
  text: z.string().trim().min(1).max(GEMINI_PROMPT_LIMIT),
  model: z.string().regex(/^gemini[\w.-]{0,127}$/i),
  effort: z.enum(['low', 'medium', 'high']),
  root: z.string().max(255).nullable()
}).strict();

let win: BrowserWindow | null = null;
let loading: Promise<void> | null = null;
let chats: GeminiChat[] = [];
let editing = false;
let active: { controller: AbortController; work: Promise<GeminiChat> } | null = null;
let shuttingDown = false;

async function load(): Promise<void> {
  loading ??= readDurable<GeminiChat[]>(STATE, { strict: true }).then(value => {
    chats = (value ?? []).map(recoverGeminiChat);
  }).catch((error: unknown) => {
    loading = null;
    throw error;
  });
  return loading;
}

async function save(next: GeminiChat[]): Promise<void> {
  try {
    await writeDurableNow(STATE, next);
  } catch (error) {
    // Replace the failed generation so a rejected admission cannot be retried behind the UI.
    writeDurableSoon(STATE, chats);
    throw error;
  }
  chats = next;
}

async function saveChat(next: GeminiChat): Promise<void> {
  await save(chats.map(chat => chat.id === next.id ? next : chat));
}

async function edit<T>(action: () => Promise<T>): Promise<T> {
  await load();
  if (shuttingDown || active || editing) throw new Error('Wait for the current Gemini operation to finish.');
  editing = true;
  try {
    return await action();
  } finally {
    editing = false;
  }
}

function getChat(id: string): GeminiChat {
  const chat = chats.find(row => row.id === id);
  if (!chat) throw new Error('That Gemini chat no longer exists.');
  return chat;
}

export function registerGeminiWindow(getMainWindow: () => BrowserWindow | null): void {
  function handle(
    channel: string,
    handler: (input: unknown, event: IpcMainInvokeEvent) => Promise<unknown> | unknown,
    getOwner = () => win
  ): void {
    ipcMain.handle('gemini:' + channel, async (event, input: unknown) => {
      const owner = getOwner();
      if (!owner || owner.isDestroyed() || event.sender !== owner.webContents || event.senderFrame !== owner.webContents.mainFrame) {
        throw new Error('Gemini request came from an unexpected window.');
      }
      try {
        return { ok: true, data: await handler(input, event) };
      } catch (error) {
        return { ok: false, error: error instanceof z.ZodError ? 'Invalid Gemini request.' :
          error instanceof Error ? error.message : 'Gemini request failed.' };
      }
    });
  }

  handle('open', openGeminiWindow, getMainWindow);
  handle('models', () => new GeminiClient().models());
  handle('list', async () => {
    await load();
    return {
      chats: chats.map(({ id, title, model, effort }): GeminiChatSummary => ({ id, title, model, effort })),
      roots: geminiRoots().map(({ name }) => name)
    };
  });
  handle('openChat', async value => {
    await load();
    return getChat(chatId.parse(value));
  });
  handle('newChat', () => edit(async () => {
    if (chats.length >= MAX_CHATS) throw new Error('Delete a Gemini chat to make room for a new one.');
    const chat: GeminiChat = { id: randomUUID(), title: 'New chat', model: DEFAULT_MODEL, effort: 'low', messages: [] };
    await save([chat, ...chats]);
    return chat;
  }));
  handle('deleteChat', value => edit(async () => {
    const { id } = getChat(chatId.parse(value));
    await save(chats.filter(chat => chat.id !== id));
  }));
  handle('stop', () => { active?.controller.abort(); });
  handle('send', async (value, { sender }) => {
    const input = sendSchema.parse(value);
    await load();
    if (shuttingDown || active || editing || sender.isDestroyed() || sender !== win?.webContents) {
      throw new Error('Wait for the current Gemini operation to finish.');
    }
    const before = getChat(input.chatId);
    const client = new GeminiClient();
    const controller = new AbortController();
    const work = (async () => {
      const tools = input.root ? await folderTools(input.root, controller.signal) : null;
      if (tools && !tools.catalog.length) throw new Error('Enable a file or command permission in Setup to use folder tools.');
      controller.signal.throwIfAborted();
      const admitted: GeminiChat = {
        ...before,
        title: before.messages.length ? before.title : input.text.replace(/\s+/g, ' ').slice(0, 60),
        model: input.model,
        effort: input.effort,
        status: undefined,
        running: true,
        messages: [...before.messages, { role: 'user', content: input.text }]
      };
      if (Buffer.byteLength(JSON.stringify(admitted.messages)) > MAX_REQUEST_BYTES) {
        throw new Error('This chat is too large to send. Start a new Gemini chat.');
      }
      await saveChat(admitted);
      const progress = (event: GeminiProgress) => {
        if (sender.isDestroyed() || sender !== win?.webContents) return;
        try { sender.send('gemini:progress', event); } catch { /* The window closed during the send. */ }
      };
      try {
        return await runGeminiTurn(admitted, input, client, controller.signal, tools, saveChat, progress);
      } finally {
        await tools?.stop();
      }
    })();
    active = { controller, work };
    try {
      return await work;
    } finally {
      if (active?.controller === controller) active = null;
    }
  });
}

export async function stopGeminiWindow(): Promise<void> {
  shuttingDown = true;
  active?.controller.abort();
  await active?.work.catch(() => undefined);
}

async function openGeminiWindow(): Promise<void> {
  if (shuttingDown) throw new Error('The app is shutting down.');
  if (win && !win.isDestroyed()) {
    if (win.isMinimized()) win.restore();
    win.show();
    win.focus();
    return;
  }
  const owner = new BrowserWindow({
    title: 'Gemini · Chat On Steroids',
    width: 1050, height: 760, minWidth: 620, minHeight: 470,
    show: false, autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, '../preload/gemini.js'),
      contextIsolation: true, nodeIntegration: false, sandbox: true, webSecurity: true
    }
  });
  win = owner;
  owner.once('ready-to-show', () => { if (!owner.isDestroyed()) owner.show(); });
  owner.once('closed', () => {
    if (win === owner) {
      win = null;
      active?.controller.abort();
    }
  });
  try {
    if (process.env.ELECTRON_RENDERER_URL) {
      await owner.loadURL(new URL('gemini.html', process.env.ELECTRON_RENDERER_URL).href);
    } else {
      await owner.loadFile(path.join(__dirname, '../renderer/gemini.html'));
    }
  } catch (error) {
    if (!owner.isDestroyed()) owner.destroy();
    throw error;
  }
}
