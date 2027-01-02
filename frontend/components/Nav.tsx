"use client";

import Image from "next/image";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { endSession, hasActiveSession } from "../lib/auth";
import { PRIMARY_LINKS } from "../lib/navigation";
import PushNotificationControl from "./PushNotificationControl";
import DailyReport from "./DailyReport";

export default function Nav({ desktop = false, children }: { desktop?: boolean; children?: React.ReactNode }): JSX.Element {
  const pathname = usePathname();
  const router = useRouter();
  const [isAuthed, setIsAuthed] = useState<boolean>(false);
  const sessionScope = desktop ? "workspace" : pathname;
  const activeLink = PRIMARY_LINKS.find(link => pathname === link.href || pathname.startsWith(`${link.href}/`));
  const brand = <>
    <Image
      src="/brand/png/scrooge-mark-light-64.png"
      alt=""
      width={44}
      height={44}
      className="nav-brand-mark"
      priority
      unoptimized
    />
    <span>Scrooge<span className="nav-brand-suffix"> Control</span></span>
  </>;

  useEffect(() => {
    document.title = activeLink ? `Scrooge | ${activeLink.label}` : "Scrooge";
  }, [activeLink]);

  useEffect(() => {
    let cancelled = false;
    void hasActiveSession().then((authed) => {
      if (!cancelled) setIsAuthed(authed);
    });
    return () => {
      cancelled = true;
    };
  }, [sessionScope]);

  return (
    <>
      <nav className="panel top-nav">
        <div className="nav-header">
          <Link href={isAuthed ? "/dashboard" : "/login"} className="nav-brand">{brand}</Link>
          {!desktop && <div className="panel-tools" id="panel-tools" />}
          {isAuthed && children}
          {isAuthed ? (
            <div className="nav-actions">
              {activeLink && <DailyReport />}
              <PushNotificationControl variant="nav" />
              <button
                type="button"
                className="nav-service-btn"
                aria-label="Step Out"
                title="Step Out"
                onClick={() => {
                  void endSession().finally(() => {
                    setIsAuthed(false);
                    router.replace("/login");
                  });
                }}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                  strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M10 3H4v18h6M9 12h12m-5-5 5 5-5 5" />
                </svg>
              </button>
            </div>
          ) : null}
        </div>
        {isAuthed && !desktop ? (
          <div className="nav-footer">
            <div className="nav-links">
              {PRIMARY_LINKS.map((link) => (
                <Link key={link.href} href={link.href} className={`nav-link${activeLink === link ? " active" : ""}`}
                  aria-current={activeLink === link ? "page" : undefined}>
                  {link.label}
                </Link>
              ))}
            </div>
          </div>
        ) : null}
      </nav>
      {isAuthed && !desktop ? (
        <nav className="bottom-nav" aria-label="Mobile navigation">
          {PRIMARY_LINKS.map((link) => (
            <Link key={link.href} href={link.href} className={`bottom-nav-link${activeLink === link ? " active" : ""}`}
              aria-current={activeLink === link ? "page" : undefined}>
              {link.mobileLabel ?? link.label}
            </Link>
          ))}
        </nav>
      ) : null}
    </>
  );
}
