"use client";

import AuthGate from "../../components/AuthGate";
import OfficePanel from "./OfficePanel";

export default function Page() {
  return <AuthGate><OfficePanel /></AuthGate>;
}
