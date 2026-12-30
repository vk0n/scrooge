"use client";

import { useEffect, useState } from "react";

import { fetchApi } from "../lib/api";
import {
  base64UrlToUint8Array,
  ensureServiceWorkerRegistration,
  listenForBell,
  serializePushSubscription,
  type BrowserPushSubscription
} from "../lib/push";

type NotificationConfigResponse = {
  enabled: boolean;
  configured: boolean;
  public_key: string | null;
  subject: string | null;
  subscription_count: number;
};

type NotificationTestResponse = {
  queued: boolean;
};

type NotificationStatus = "unsupported" | "blocked" | "idle" | "enabled";
type PushNotificationControlProps = {
  variant?: "panel" | "nav";
};

function resolveNotificationStatus(
  supported: boolean,
  permission: NotificationPermission | "unsupported",
  subscribed: boolean
): NotificationStatus {
  if (!supported || permission === "unsupported") {
    return "unsupported";
  }
  if (permission === "denied") {
    return "blocked";
  }
  if (subscribed) {
    return "enabled";
  }
  return "idle";
}

async function loadCurrentSubscription(): Promise<PushSubscription | null> {
  const registration = await ensureServiceWorkerRegistration();
  return registration.pushManager.getSubscription();
}

export default function PushNotificationControl({
  variant = "panel"
}: PushNotificationControlProps): JSX.Element {
  const [supported, setSupported] = useState<boolean>(false);
  const [permission, setPermission] = useState<NotificationPermission | "unsupported">("unsupported");
  const [subscribed, setSubscribed] = useState<boolean>(false);
  const [busy, setBusy] = useState<boolean>(false);
  const [info, setInfo] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checkFailed, setCheckFailed] = useState(false);
  const [config, setConfig] = useState<NotificationConfigResponse | null>(null);

  useEffect(() => {
    const browserSupported =
      typeof window !== "undefined" &&
      "Notification" in window &&
      "serviceWorker" in navigator &&
      "PushManager" in window;

    setSupported(browserSupported);
    if (!browserSupported) {
      setPermission("unsupported");
      return;
    }

    setPermission(Notification.permission);

    void (async () => {
      try {
        const [configPayload, existingSubscription] = await Promise.all([
          fetchApi<NotificationConfigResponse>("/api/notifications"),
          loadCurrentSubscription()
        ]);
        setConfig(configPayload);
        setSubscribed(existingSubscription !== null);
      } catch {
        setCheckFailed(true);
        if (variant !== "nav") setError("I couldn't check this device's alerts.");
      }
    })();
  }, [variant]);

  useEffect(() => {
    if (!info || variant !== "nav") return;
    const timer = window.setTimeout(() => setInfo(null), 5500);
    return () => window.clearTimeout(timer);
  }, [info, variant]);

  async function enableNotifications(): Promise<void> {
    setCheckFailed(false);
    if (!supported) {
      setError("I can't send alerts through this browser.");
      return;
    }

    setBusy(true);
    setError(null);
    setInfo(null);

    try {
      const nextConfig = config ?? (await fetchApi<NotificationConfigResponse>("/api/notifications"));
      setConfig(nextConfig);
      if (!nextConfig.enabled || !nextConfig.configured || !nextConfig.public_key) {
        throw new Error("Push delivery is not configured on the server.");
      }

      const currentPermission = Notification.permission === "default"
        ? await Notification.requestPermission() : Notification.permission;
      setPermission(currentPermission);
      if (currentPermission !== "granted") {
        setError(currentPermission === "denied"
          ? "I need permission to send alerts. Allow notifications in your browser's site settings."
          : "I need your permission to send alerts.");
        return;
      }

      const registration = await ensureServiceWorkerRegistration();
      const existingSubscription = await registration.pushManager.getSubscription();
      const browserSubscription =
        existingSubscription ??
        (await registration.pushManager.subscribe({
          userVisibleOnly: true,
          applicationServerKey: base64UrlToUint8Array(nextConfig.public_key)
        }));

      const payload: BrowserPushSubscription = serializePushSubscription(browserSubscription);
      await fetchApi("/api/notifications/subscribe", {
        method: "POST",
        body: { subscription: payload }
      });
      setSubscribed(true);
      const testResponse = await fetchApi<NotificationTestResponse>("/api/notifications/test", {
        method: "POST",
        body: { subscription: payload }
      }).catch(() => null);
      if (testResponse?.queued) setInfo("I've enabled alerts and queued a test.");
      else setError("Alerts are on, but I couldn't confirm the test.");
    } catch {
      setError(Notification.permission === "denied"
        ? "I need permission to send alerts. Allow notifications in your browser's site settings."
        : "I couldn't enable alerts on this device.");
    } finally {
      setBusy(false);
    }
  }

  async function disableNotifications(): Promise<void> {
    if (!supported) {
      return;
    }

    setBusy(true);
    setError(null);
    setInfo(null);

    try {
      const existingSubscription = await loadCurrentSubscription();
      if (existingSubscription) {
        const payload = serializePushSubscription(existingSubscription);
        await fetchApi("/api/notifications/unsubscribe", {
          method: "POST",
          body: { endpoint: payload.endpoint }
        });
        await existingSubscription.unsubscribe();
      }
      setSubscribed(false);
      setInfo("I've muted alerts on this device.");
    } catch {
      setError("I couldn't mute alerts on this device.");
    } finally {
      setBusy(false);
    }
  }

  const status = resolveNotificationStatus(supported, permission, subscribed);
  useEffect(() => {
    if (status === "enabled") return listenForBell();
  }, [status]);
  const navButtonIcon = <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.7" aria-hidden="true">
    <path d="M9.5 20a3 3 0 0 0 5 0M4 17h16l-2-3V9a6 6 0 1 0-12 0v5z"/>
    {status!=="enabled" && <path d="M3 3l18 18"/>}
  </svg>;
  const navButtonLabel = checkFailed ? "Couldn't verify alerts. Enable notifications" : status === "enabled" ? "Mute notifications"
    : status === "blocked" ? "Notifications blocked" : status === "unsupported" ? "Notifications unavailable" : "Enable notifications";
  const statusLabel =
    status === "enabled"
      ? "The bell is wired for important updates."
      : status === "blocked"
        ? "This browser has blocked the bell. Allow notifications in site settings."
        : status === "unsupported"
          ? "This browser cannot keep Scrooge's bell."
          : "The bell is quiet until you allow notifications.";

  if (variant === "nav") {
    const navButtonClass = `nav-service-btn${status === "enabled" ? " nav-service-btn-enabled" : ""}${
      status === "blocked" ? " nav-service-btn-blocked" : ""
    }`;

    return (
      <div className="notifications-panel notifications-panel-nav">
        {status !== "enabled" ? (
          <button
            type="button"
            className={navButtonClass}
            onClick={() => void enableNotifications()}
            disabled={busy}
            aria-label={navButtonLabel}
            title={navButtonLabel}
          >
            <span className="nav-service-icon" aria-hidden="true">
              {navButtonIcon}
            </span>
          </button>
        ) : (
          <button
            type="button"
            className={navButtonClass}
            onClick={() => void disableNotifications()}
            disabled={busy}
            aria-label={navButtonLabel}
            title={navButtonLabel}
          >
            <span className="nav-service-icon" aria-hidden="true">
              {navButtonIcon}
            </span>
          </button>
        )}
        {error || info ? (
          <div className={`nav-bell-notice dialog-scrooge dialog-scrooge-compact${error ? " dialog-scrooge-warning" : ""}`} role="status">
            <span>{error || info}</span>
            <button type="button" className="instruction-toast-dismiss" aria-label="Dismiss notification message"
              onClick={() => { setError(null); setInfo(null); }}>
              &times;
            </button>
          </div>
        ) : null}
      </div>
    );
  }

  return (
    <div className="notifications-panel">
      <div className="toolbar notification-toolbar">
        {status !== "enabled" ? (
          <button
            type="button"
            className="dialog-user-btn notification-action-btn"
            onClick={() => void enableNotifications()}
            disabled={busy || !supported}
          >
            Ring My Bell
          </button>
        ) : (
          <button
            type="button"
            className="dialog-user-btn notification-action-btn"
            onClick={() => void disableNotifications()}
            disabled={busy}
          >
            Mute the Bell
          </button>
        )}
        {busy ? <span className="dialog-scrooge dialog-scrooge-compact">I&apos;m updating your alerts.</span> : null}
      </div>
      <div className="notification-meta">
        <p className="notification-status">{statusLabel}</p>
        {info ? <p className="dialog-scrooge dialog-scrooge-compact">{info}</p> : null}
        {error ? <p className="dialog-scrooge dialog-scrooge-error dialog-scrooge-compact">{error}</p> : null}
      </div>
    </div>
  );
}
