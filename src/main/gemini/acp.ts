import { GeminiAcpServer } from './acp-server.js';

// Keep stdout clean for newline-delimited JSON-RPC 2.0 ACP frames.
console.log = (...args: unknown[]) => console.error(...args);
console.info = (...args: unknown[]) => console.error(...args);
console.debug = (...args: unknown[]) => console.error(...args);

const server = new GeminiAcpServer(process.stdin, process.stdout);
server.start();

process.on('SIGINT', () => { void server.shutdown().finally(() => process.exit(0)); });
process.on('SIGTERM', () => { void server.shutdown().finally(() => process.exit(0)); });
