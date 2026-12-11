import { marked } from 'marked';
import { GEMINI_PROMPT_LIMIT, type GeminiChat, type GeminiChatSummary, type GeminiEffort, type GeminiMessage } from '../shared/gemini.js';
import type { GeminiApi } from '../preload/gemini.js';
import { sanitizeHtmlTree } from './sanitize-html.js';

declare global {
  interface Window { gemini: GeminiApi }
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const list = $('chats');
const timeline = $('timeline');
const messages = $('messages');
const status = $('status');
const model = $<HTMLSelectElement>('model');
const effort = $<HTMLSelectElement>('effort');
const folder = $<HTMLSelectElement>('folder');
const prompt = $<HTMLTextAreaElement>('prompt');
const send = $<HTMLButtonElement>('send');
const stop = $<HTMLButtonElement>('stop');
const create = $<HTMLButtonElement>('newChat');
const remove = $<HTMLButtonElement>('deleteChat');
const reload = $<HTMLButtonElement>('reload');

const api = window.gemini;
const allowedTags = new Set('A B BLOCKQUOTE BR CODE DEL DIV EM H1 H2 H3 H4 H5 H6 HR I LI OL P PRE SPAN STRONG TABLE TBODY TD TH THEAD TR UL'.split(' '));
const dropTags = new Set(['SCRIPT', 'STYLE', 'IFRAME', 'SVG', 'MATH', 'OBJECT', 'IMG']);
const drafts = new Map<string, string>();
const selectedFolders = new Map<string, string>();
let summaries: GeminiChatSummary[] = [];
let current: GeminiChat | null = null;
let models: string[] = [];
let busy = false;
let sending = false;
prompt.maxLength = GEMINI_PROMPT_LIMIT;

function showStatus(text = ''): void { status.textContent = text; }

function scrollDown(): void { timeline.scrollTop = timeline.scrollHeight; }

function setControls(): void {
  for (const button of list.querySelectorAll('button')) button.disabled = busy;
  create.disabled = busy;
  remove.disabled = busy || !current;
  reload.disabled = busy;
  model.disabled = busy || !models.length;
  effort.disabled = busy;
  folder.disabled = busy;
  prompt.readOnly = busy;
  send.disabled = busy || !models.length || !prompt.value.trim();
  stop.hidden = !sending;
  stop.disabled = false;
}

async function action(work: () => Promise<void>): Promise<void> {
  if (busy) return;
  busy = true;
  setControls();
  try {
    await work();
  } catch (error) {
    showStatus(error instanceof Error ? error.message : 'Something went wrong.');
  } finally {
    busy = false;
    sending = false;
    $('live').hidden = true;
    setControls();
  }
}

async function data<T>(promise: Promise<{ ok: true; data: T } | { ok: false; error: string }>): Promise<T> {
  const reply = await promise;
  if (!reply.ok) throw new Error(reply.error);
  return reply.data;
}

function renderList(): void {
  list.replaceChildren(...summaries.map(chat => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = chat.title;
    button.title = chat.title;
    button.setAttribute('aria-current', String(current?.id === chat.id));
    button.disabled = busy;
    button.addEventListener('click', () => void action(async () => select(await data(api.openChat(chat.id)))));
    return button;
  }));
}

function markdown(text: string): DocumentFragment {
  const template = document.createElement('template');
  template.innerHTML = marked.parse(text, { async: false });
  sanitizeHtmlTree(template.content, { allowedTags, dropTags, safeHref: () => null, preserveDirection: true });
  return template.content;
}

function renderMessage(message: GeminiMessage): HTMLElement {
  if (message.role === 'tool') {
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    const content = document.createElement('pre');
    summary.textContent = message.name;
    content.textContent = message.content;
    details.append(summary, content);
    return details;
  }
  const article = document.createElement('article');
  article.className = 'message ' + message.role;
  const label = document.createElement('div');
  label.className = 'role';
  label.textContent = message.role === 'user' ? 'You' : 'Gemini';
  article.append(label);
  if (message.role === 'assistant') article.append(markdown(message.content ?? ''));
  else article.append(document.createTextNode(message.content));
  return article;
}

function renderMessages(): void {
  messages.replaceChildren(...(current?.messages ?? [])
    .filter(message => message.role !== 'system' && (message.role !== 'assistant' || message.content))
    .map(renderMessage));
  scrollDown();
}

function select(chat: GeminiChat | null): void {
  current = chat;
  const key = chat?.id ?? '';
  prompt.value = drafts.get(key) ?? '';
  folder.value = selectedFolders.get(key) ?? '';
  if (folder.selectedIndex < 0) folder.value = '';
  $('folderNotice').hidden = !folder.value;
  model.value = chat && models.includes(chat.model) ? chat.model : models.includes('gemini-web') ? 'gemini-web' : models[0] ?? '';
  effort.value = chat?.effort ?? 'low';
  renderMessages();
  renderList();
  showStatus(chat?.status);
}

async function refreshList(): Promise<void> {
  const result = await data(api.list());
  summaries = result.chats;
  const selectedFolder = folder.value;
  folder.replaceChildren(new Option('Off', ''), ...result.roots.map(root => new Option(root, root)));
  if (result.roots.includes(selectedFolder)) folder.value = selectedFolder;
  $('folderNotice').hidden = !folder.value;
  renderList();
}

async function refreshModels(): Promise<void> {
  const selected = model.value || current?.model;
  models = [];
  model.replaceChildren();
  models = await data(api.models());
  model.replaceChildren(...models.map(id => new Option(id, id)));
  if (selected && models.includes(selected)) model.value = selected;
  else if (models.includes('gemini-web')) model.value = 'gemini-web';
}

api.onProgress(event => {
  if (!sending || current?.id !== event.chatId) return;
  if (event.kind === 'round') {
    $('partial').textContent = '';
    $('live').hidden = true;
    showStatus('Gemini is thinking…');
  } else if (event.kind === 'message') {
    $('live').hidden = true;
    if (event.message.role !== 'assistant' || event.message.content) messages.append(renderMessage(event.message));
  } else if (event.kind === 'tool') {
    showStatus('Running ' + event.name + '…');
  } else if (event.kind === 'text') {
    $('partial').append(event.text);
    $('live').hidden = false;
  }
  scrollDown();
});

prompt.addEventListener('input', () => {
  drafts.set(current?.id ?? '', prompt.value);
  setControls();
});
folder.addEventListener('change', () => {
  selectedFolders.set(current?.id ?? '', folder.value);
  $('folderNotice').hidden = !folder.value;
});
reload.addEventListener('click', () => void action(async () => {
  await refreshList();
  await refreshModels();
  showStatus();
}));
create.addEventListener('click', () => void action(async () => {
  select(await data(api.newChat()));
  await refreshList();
  prompt.focus();
}));
remove.addEventListener('click', () => {
  if (!current || !window.confirm('Delete this Gemini chat from this app?')) return;
  void action(async () => {
    const id = current!.id;
    await data(api.deleteChat(id));
    drafts.delete(id);
    selectedFolders.delete(id);
    await refreshList();
    select(summaries[0] ? await data(api.openChat(summaries[0].id)) : null);
  });
});
stop.addEventListener('click', () => {
  stop.disabled = true;
  showStatus('Stopping…');
  void data(api.stop()).catch(error => showStatus(error.message));
});

$('composer').addEventListener('submit', event => {
  event.preventDefault();
  const text = prompt.value.trim();
  if (!text || send.disabled) return;
  void action(async () => {
    const modelId = model.value;
    const thinking = effort.value as GeminiEffort;
    const root = folder.value || null;
    if (!current) {
      select(await data(api.newChat()));
      drafts.delete('');
      selectedFolders.delete('');
      selectedFolders.set(current!.id, root ?? '');
      folder.value = root ?? '';
      $('folderNotice').hidden = !root;
      drafts.set(current!.id, text);
      prompt.value = text;
    }
    const id = current!.id;
    sending = true;
    stop.hidden = false;
    $('partial').textContent = '';
    messages.append(renderMessage({ role: 'user', content: text }));
    scrollDown();
    showStatus('Sending…');
    try {
      const updated = await data(api.send({ chatId: id, text, model: modelId, effort: thinking, root }));
      drafts.delete(id);
      select(updated);
      await refreshList();
    } catch (error) {
      const saved = await data(api.openChat(id));
      if (saved.messages.length > (current?.messages.length ?? 0)) drafts.delete(id);
      select(saved);
      await refreshList();
      throw error;
    } finally {
      prompt.focus();
    }
  });
});

void action(async () => {
  await refreshList();
  if (summaries[0]) select(await data(api.openChat(summaries[0].id)));
  await refreshModels();
});
