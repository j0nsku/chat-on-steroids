export type GeminiEffort = 'low' | 'medium' | 'high';

export interface GeminiToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

export type GeminiMessage =
  | { role: 'system' | 'user'; content: string }
  | { role: 'assistant'; content: string | null; tool_calls?: GeminiToolCall[] }
  | { role: 'tool'; content: string; tool_call_id: string; name: string };

export interface GeminiChatSummary {
  id: string;
  title: string;
  model: string;
  effort: GeminiEffort;
}

export interface GeminiChat extends GeminiChatSummary {
  messages: GeminiMessage[];
  running?: boolean;
  status?: string;
}

export type GeminiUpdate =
  | { kind: 'text'; text: string }
  | { kind: 'tool'; name: string; id?: string; arguments?: string }
  | { kind: 'tool_result'; name: string; id: string; content: string; isError: boolean }
  | { kind: 'message'; message: GeminiMessage }
  | { kind: 'round' };

export type GeminiProgress = GeminiUpdate & { chatId: string };

export const GEMINI_PROMPT_LIMIT = 40_000;

export interface GeminiSend {
  chatId: string;
  model: string;
  effort: GeminiEffort;
  text: string;
  root: string | null;
}
