import { buildWebSocketUrl, handleWebSocketAuthClose } from "./api";

type Listener = { connected: (online: boolean) => void; receive: (data: unknown) => void };
const listeners = new Set<Listener>();
let socket: WebSocket | null = null;
let retry: number | undefined;

function connect() {
  const url = buildWebSocketUrl("/ws/status");
  if (!url) return;
  const current = new WebSocket(url);
  socket = current;
  const notify = (online: boolean) => {
    if (socket === current) listeners.forEach(listener => listener.connected(online));
  };
  current.onopen = () => notify(true);
  current.onerror = () => notify(false);
  current.onmessage = event => {
    if (socket !== current) return;
    let frame;
    try { frame = JSON.parse(event.data); } catch { return; }
    if (frame?.type === "status" && frame.data) listeners.forEach(listener => listener.receive(frame.data));
  };
  current.onclose = ({ code }) => {
    if (socket !== current) return;
    notify(false);
    socket = null;
    if (!handleWebSocketAuthClose(code)) retry = window.setTimeout(connect, 5000);
  };
}

export function subscribeStatus<T>(connected: Listener["connected"], receive: (data: T) => void) {
  const listener: Listener = { connected, receive: data => receive(data as T) };
  listeners.add(listener);
  if (listeners.size === 1) connect();
  connected(socket?.readyState === WebSocket.OPEN);
  return () => {
    listeners.delete(listener);
    if (listeners.size) return;
    window.clearTimeout(retry);
    const previous = socket;
    socket = null;
    previous?.close();
  };
}
