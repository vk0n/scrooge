const paths = {
  up: "M3 18l7-7 4 4 7-9M14 6h7v7",
  down: "M3 6l7 7 4-4 7 9M14 18h7v-7",
  mixed: "M3 14l5-7 7 10 6-8",
  neutral: "M3 12h18M16 7l5 5-5 5",
  waiting: "M5 12h1m5 0h1m5 0h1",
};

function outlook(votes?: number[] | null): { mood: string; trend: keyof typeof paths } {
  if (votes?.length !== 3 || !votes.every(v => [-1, 0, 1].includes(v)))
    return { mood: "Awaiting data", trend: "waiting" };
  const score = votes.reduce((sum, v) => sum + v, 0);
  if (!score) return votes.some(Boolean)
    ? { mood: "Mixed", trend: "mixed" }
    : { mood: "Neutral", trend: "neutral" };
  return score > 0
    ? { mood: score === 1 ? "Leaning bullish" : "Bullish", trend: "up" }
    : { mood: score === -1 ? "Leaning bearish" : "Bearish", trend: "down" };
}

export function MarketIntelligence({ votes }: { votes?: number[] | null }) {
  const { mood, trend } = outlook(votes);
  return <div className="status-chip market-outlook">
    <span className="status-chip-label">Market</span>
    <strong>
      <svg data-trend={trend} aria-hidden="true" width="18" height="18" viewBox="0 0 24 24"
        fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d={paths[trend]} />
      </svg>
      {mood}
    </strong>
  </div>;
}
