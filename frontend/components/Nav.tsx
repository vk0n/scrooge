"use client";

import Image from "next/image";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { endSession, hasActiveSession } from "../lib/auth";
import { PRIMARY_LINKS } from "../lib/navigation";
import PushNotificationControl from "./PushNotificationControl";

export default function Nav(): JSX.Element {
  const pathname = usePathname();
  const router = useRouter();
  const [isAuthed, setIsAuthed] = useState<boolean>(false);
  const activeLink = PRIMARY_LINKS.find(link => pathname === link.href || pathname.startsWith(`${link.href}/`));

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
  }, [pathname]);

  return (
    <>
      <nav className="panel top-nav">
        <div className="nav-header">
          <Link href={isAuthed ? "/dashboard" : "/login"} className="nav-brand">
            <Image
              src="/brand/png/scrooge-mark-light-64.png"
              alt="Scrooge mark"
              width={44}
              height={44}
              className="nav-brand-mark"
              priority
              unoptimized
            />
            <span>Scrooge<span className="nav-brand-suffix"> Control</span></span>
          </Link>
          {isAuthed ? (
            <div className="nav-actions">
              <Link
                href="/login"
                className="nav-link"
                onClick={(event) => {
                  event.preventDefault();
                  void endSession().finally(() => {
                    setIsAuthed(false);
                    router.replace("/login");
                  });
                }}
              >
                Step Out
              </Link>
            </div>
          ) : null}
        </div>
        {isAuthed ? (
          <div className="nav-footer">
            <div className="nav-links">
              {PRIMARY_LINKS.map((link) => (
                <Link key={link.href} href={link.href} className={`nav-link${activeLink === link ? " active" : ""}`}
                  aria-current={activeLink === link ? "page" : undefined}>
                  {link.label}
                </Link>
              ))}
            </div>
            <PushNotificationControl variant="nav" />
          </div>
        ) : null}
      </nav>
      {isAuthed ? (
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
