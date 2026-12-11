import { contextBridge, ipcRenderer } from 'electron';
import type { GeminiChat, GeminiChatSummary, GeminiProgress, GeminiSend } from '../shared/gemini.js';

type Reply<T> = { ok: true; data: T } | { ok: false; error: string };
const call = <T>(channel: string, value?: unknown): Promise<Reply<T>> => ipcRenderer.invoke(channel, value);

const api = {
  models: () => call<string[]>('gemini:models'),
  list: () => call<{ chats: GeminiChatSummary[]; roots: string[] }>('gemini:list'),
  openChat: (id: string) => call<GeminiChat>('gemini:openChat', id),
  newChat: () => call<GeminiChat>('gemini:newChat'),
  deleteChat: (id: string) => call<void>('gemini:deleteChat', id),
  send: (input: GeminiSend) => call<GeminiChat>('gemini:send', input),
  stop: () => call<void>('gemini:stop'),
  onProgress: (listener: (event: GeminiProgress) => void) => {
    ipcRenderer.on('gemini:progress', (_event, value: GeminiProgress) => listener(value));
  }
};

export type GeminiApi = typeof api;
contextBridge.exposeInMainWorld('gemini', api);
