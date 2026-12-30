"use client";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "";
export const SESSION_EXPIRED_EVENT = "scrooge:session-expired";
let redirectingToLogin = false;

export function dailyQuery(): string {
  const day = new URLSearchParams(window.location.search).get("daily");
  return day && /^\d{4}-\d{2}-\d{2}$/.test(day) ? `?daily=${day}` : "";
}

type ApiRequestOptions = {
  method?: "GET" | "POST";
  headers?: Record<string, string>;
  body?: unknown;
  signal?: AbortSignal;
};

function redirectToLogin(): void {
  if (typeof window === "undefined" || redirectingToLogin || /^\/login\/?$/.test(window.location.pathname)) return;
  redirectingToLogin = true;
  window.dispatchEvent(new Event(SESSION_EXPIRED_EVENT));
  window.location.replace("/login" + dailyQuery());
}

export function handleWebSocketAuthClose(code: number): boolean {
  if (code !== 4401) return false;
  redirectToLogin();
  return true;
}

export async function fetchApi<T>(path: string, options: ApiRequestOptions = {}): Promise<T> {
  const hasBody = options.body !== undefined;
  const headers: Record<string, string> = {
    ...(hasBody ? { "Content-Type": "application/json" } : {}),
    ...(options.headers ?? {})
  };

  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: options.method ?? "GET",
    cache: "no-store",
    credentials: "include",
    headers,
    signal: options.signal,
    ...(hasBody ? { body: JSON.stringify(options.body) } : {})
  });

  if (!response.ok) {
    if (response.status === 401 && path.split("?")[0] !== "/api/auth/login") {
      redirectToLogin();
    }
    const detail = await response.text();
    throw new Error(`API ${response.status}: ${detail}`);
  }

  return (await response.json()) as T;
}

export function buildWebSocketUrl(path: string, query?: Record<string, string>): string | null {
  if (typeof window === "undefined") {
    return null;
  }

  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const baseOrigin = API_BASE_URL || window.location.origin;
  let url: URL;
  try {
    url = new URL(baseOrigin);
  } catch {
    return null;
  }

  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.pathname = normalizedPath;

  if (query) {
    Object.entries(query).forEach(([key, value]) => {
      url.searchParams.set(key, value);
    });
  }

  return url.toString();
}
