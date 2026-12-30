import type { Metadata } from "next";
import type { ReactNode } from "react";

import WorkspaceShell from "../components/WorkspaceShell";
import "./globals.css";
import "./workspace.css";
import "./terminal.css";
import "./mobile.css";

export const metadata: Metadata = {
  title: "Scrooge",
  description: "Your Office, Treasury, Market Map and Ledger."
};

type RootLayoutProps = {
  children: ReactNode;
};

export default function RootLayout({ children }: RootLayoutProps): JSX.Element {
  return (
    <html lang="en">
      <body>
        <WorkspaceShell>{children}</WorkspaceShell>
      </body>
    </html>
  );
}
