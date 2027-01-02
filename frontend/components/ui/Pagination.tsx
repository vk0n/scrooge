import styles from "./Pagination.module.css";

type Props = {
  label: string;
  start: number;
  end: number;
  total: number;
  loading?: boolean;
  sorted?: boolean;
  previous?: () => void;
  next?: () => void;
  first: () => void;
};

export function Pagination({ label, start, end, total, loading, sorted, previous, next, first }: Props) {
  if (!previous && !next) return null;
  const [back, forward, beginning] = sorted
    ? ["Previous", "Next", "First page"]
    : ["Later", "Earlier", "Latest"];
  return <div className={styles.pager} role="group" aria-label={label}>
    {previous && <button type="button" aria-label={beginning} title={beginning} disabled={loading} onClick={first}>
      <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m10 5-5 5 5 5m6-10-5 5 5 5" /></svg>
    </button>}
    <button type="button" aria-label={back} disabled={loading || !previous} onClick={previous}>
      <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m12 5-5 5 5 5" /></svg>
      <span>{back}</span>
    </button>
    <span aria-live="polite">{start}–{end} of {total}</span>
    <button type="button" aria-label={forward} disabled={loading || !next} onClick={next}>
      <span>{forward}</span>
      <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m8 5 5 5-5 5" /></svg>
    </button>
  </div>;
}
