"use client";

import AuthGate from "../../components/AuthGate";
import MarketMapPanel from "./MarketMapPanel";
import { Suspense } from "react";
import dynamic from "next/dynamic";
import type { PortfolioPayload } from "../treasury/TreasuryPanel";
import { useReport } from "../../components/Desk";
import { useSearchParams } from "next/navigation";
import BargainMap from "./BargainMap";

const AssetMap=dynamic(()=>import("../treasury/TreasuryPanel").then(m=>m.AssetMap));

function HoldingMap({asset}:{asset:string}) {
  const {report,failed}=useReport<PortfolioPayload>("/api/portfolio",false,null);
  return <>
    {failed && <p className="dialog-scrooge dialog-scrooge-error" role="alert">I couldn&apos;t refresh the Treasury. {report && "Here's my last snapshot."}</p>}
    {(!failed || report) && <AssetMap asset={asset} portfolio={report?.data??null}/>}
  </>;
}

function SelectedMap() {
  const params = useSearchParams();
  const id=params.get("bargain"), asset=params.get("asset"), at=params.get("at");
  if (id) return <BargainMap key={id} id={id}/>;
  if (asset) return <HoldingMap key={asset} asset={asset}/>;
  return <MarketMapPanel key={at??"live"} eventTime={at}/>;
}

export default function ChartPage(): JSX.Element {
  return (
    <AuthGate>
      <Suspense fallback={<p>Opening Market Map…</p>}><SelectedMap /></Suspense>
    </AuthGate>
  );
}
