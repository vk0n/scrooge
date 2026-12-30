"use client";

import AuthGate from "../../components/AuthGate";
import TreasuryPanel from "./TreasuryPanel";

export default function Page() {
  return <AuthGate><TreasuryPanel /></AuthGate>;
}
