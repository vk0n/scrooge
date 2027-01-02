/** For display only. Routing and commands always use the full ID. */
export function swingReference(swingId: string): string {
  return `#${swingId.replaceAll("-", "").slice(-6).toUpperCase()}`;
}
