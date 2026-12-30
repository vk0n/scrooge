"use client";

import AuthGate from "../../components/AuthGate";
import LedgerPanel from "./LedgerPanel";

export default function Page() {
  return <AuthGate><LedgerPanel /></AuthGate>;
}
