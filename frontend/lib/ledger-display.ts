// Highlight only the final result. Joining both pieces must reproduce the
// original narration, including line breaks and whitespace.
export function splitResult(message: string) {
  const match = /Result:\s*[^\n]+$/i.exec(message);
  return match
    ? { lead: message.slice(0, match.index), result: message.slice(match.index) }
    : { lead: message, result: null };
}
