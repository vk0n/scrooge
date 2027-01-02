"use client";

import Image from "next/image";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";

import { startSession } from "../../lib/auth";
import { Button } from "../../components/ui";
import { dailyQuery } from "../../lib/api";
import { DESKTOP, readWorkspace } from "../../lib/workspace";

export default function LoginPage(): JSX.Element {
  const router = useRouter();
  const [username, setUsername] = useState<string>("");
  const [password, setPassword] = useState<string>("");
  const [visible, setVisible] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<boolean>(false);

  async function submitLogin(): Promise<void> {
    if (!username.trim() || !password) {
      setError("I need your name and Vault Key.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await startSession(username.trim(), password);
      setPassword("");
      const daily = dailyQuery();
      router.replace(daily ? "/dashboard" + daily : window.matchMedia(DESKTOP).matches ? readWorkspace().left : "/dashboard");
      router.refresh();
    } catch (err) {
      const message = err instanceof Error ? err.message : "Login failed";
      setError(message.includes("401") ? "I couldn't verify your name and Vault Key." : "I couldn't open the office. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    void submitLogin();
  }

  return (
    <section className="panel page-shell auth-shell">
      <div className="auth-hero">
        <Image
          src="/brand/png/scrooge-mark-light-512.png"
          alt="Scrooge logo"
          width={148}
          height={148}
          className="auth-hero-logo"
          priority
          unoptimized
        />
        <p className="auth-greeting dialog-scrooge">
          Hello!
          <br />
          I am Scrooge...
        </p>
      </div>
      <form className="auth-form" aria-label="Enter the Office" onSubmit={onSubmit}>
        <label htmlFor="guiUser" className="field-stack dialog-user-field">
          Name
          <input
            id="guiUser"
            name="username"
            autoCapitalize="none"
            spellCheck={false}
            enterKeyHint="next"
            type="text"
            autoComplete="username"
            value={username}
            onChange={(event) => setUsername(event.target.value)}
          />
        </label>
        <div className="field-stack dialog-user-field auth-key">
          <label htmlFor="guiPassword">Vault Key</label>
          <input
            id="guiPassword"
            name="password"
            type={visible ? "text" : "password"}
            enterKeyHint="go"
            autoCapitalize="none"
            spellCheck={false}
            autoComplete="current-password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
          <button type="button" className="auth-reveal" aria-controls="guiPassword"
            aria-label={visible ? "Hide Vault Key" : "Show Vault Key"}
            onMouseDown={event => event.preventDefault()}
            onClick={() => setVisible(value => !value)}>
            <svg width="20" height="20" viewBox="0 0 24 24" stroke="currentColor" fill="none" aria-hidden="true">
              <path d="M2 12Q12 -3 22 12Q12 27 2 12Z" strokeWidth="1.7" />
              <circle cx="12" cy="12" r="3" />
              {visible && <path d="M3 3L21 21" strokeWidth="2" />}
            </svg>
          </button>
        </div>

        <div className="toolbar">
          <Button type="submit" tone="owner" pending={busy}>
            {busy ? "Opening..." : "Enter the Office"}
          </Button>
        </div>
      </form>

      {error ? <p role="alert" className="auth-error dialog-scrooge dialog-scrooge-error">{error}</p> : null}
    </section>
  );
}
