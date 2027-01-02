import { useEffect, useState } from "react";
import { SpotPlot, plotAxis as axis } from "./SpotPlot";
import { usePanelActive } from "../../components/WorkspaceShell";
import { fetchApi } from "../../lib/api";
import { swingReference } from "../../lib/bargain-display";

type Snapshot = {
  symbol:string; active:boolean; phase:string|null; trigger:number|null; trigger_label:string;
  events:{label:string; at:number; price:number}[];
  interval?: string;
  closes?: {at:number; price:number;open:number;high:number;low:number}[];
  adaptive_at?:number;
  goals?: {at:number; goal:number|null;trigger?:number}[];
  initial?: number|null;
  goal?: number|null;
  arm_goal?: number|null;
  history_unavailable?: boolean;
  end?: number;
};
const price = (value:number) => `$${value.toLocaleString("en-US",{maximumFractionDigits:8})}`;
const time = (ms:number) => new Date(ms).toISOString().slice(0,19).replace("T"," ")+" UTC";
const colors:Record<string,string> = {SELL:"#ef9189", BUY:"#7ce1bd", Armed:"#c5a5fa", Peak:"#efc76b"};

function PriceHistory({data,candles,days}: {data:Snapshot;candles:boolean;days:number}) {
      const closes = data.closes ?? [];
      const goals = data.goals ?? [];
      const events = data.events;
      const start = events[0].at;
      const end = Math.max(start + 1000, data.end ?? events[events.length-1].at);
      const utc = (t:number) => new Date(t).toISOString().slice(0,23);
      const traces: object[] = [candles && closes.length ? {
        type:"candlestick",name:"Spot",x:closes.map(c=>utc(c.at)),open:closes.map(c=>c.open),
        high:closes.map(c=>c.high),low:closes.map(c=>c.low),close:closes.map(c=>c.price),
        increasing:{line:{color:"#61d7ad"}},decreasing:{line:{color:"#f47784"}}
      } : {
        type:"scatter", mode:closes.length === 1 ? "markers" : "lines",
        x:closes.map(c=>utc(c.at)), y:closes.map(c=>c.price),
        line:{color:"#86bafa",width:1.7}, name:"Spot",
        hovertemplate:"%{x|%d %b %Y %H:%M} UTC<br>$%{y}<extra>Spot</extra>"
      }];
      const entry=events[0].price;
      traces.push({type:"scatter",mode:"lines",name:"First fill",x:[utc(start),utc(end)],y:[entry,entry],
        line:{color:"#8293ae",width:1,dash:"dot"},hoverinfo:"skip"});
      if (data.trigger != null) traces.push({
        type:"scatter", mode:"lines", x:[utc(start),utc(end)], y:[data.trigger,data.trigger],
        line:{color:"#efc76b",dash:"dash",width:1.4}, name:data.trigger_label,
        hovertemplate:`${data.trigger_label} ${price(data.trigger)}<extra></extra>`
      });
      traces.push({
        type:"scatter", mode:"markers", x:events.map(e=>utc(e.at)), y:events.map(e=>e.price),
        marker:{size:12,color:events.map(e=>colors[e.label] ?? "#90bff8"),line:{width:2,color:"#0c121b"}},
        text:events.map(e=>`${e.label} · ${price(e.price)}<br>${time(e.at)}`), hovertemplate:"%{text}<extra></extra>"
      });
      const armed=events.find(e=>e.label==="Armed")?.at;
      const from=days?Math.max(start,end-days*86400000):start;
      const showGoals = (armed ?? end) > from && goals.some(g=>g.goal!=null && g.at<=end);
      if (goals.length) {
        const until = armed ?? end;
        const points = [...goals,{...goals[goals.length-1], at:until}];
        if (goals.some(g=>g.trigger!=null)) traces.push({
          type:"scatter",mode:"lines",name:"Goal price",x:points.map(g=>utc(g.at)),
          y:points.map(g=>g.trigger??null),line:{shape:"hv",color:"#79c9bd",dash:"dot",width:1.5},
          hovertemplate:"Goal price $%{y}<extra></extra>"
        });
        if (showGoals) traces.push({type:"scatter",mode:"lines+markers",yaxis:"y2",
          x:points.map(g=>utc(g.at)),y:points.map(g=>g.goal),
          line:{shape:"hv",color:"#efc76b",width:2},marker:{size:4},
          hovertemplate:"%{x|%d %b %Y %H:%M} UTC<br>Goal %{y}%<extra></extra>"});
      }
      const pad = (end-from)*.025;
      const phases:{name:string;from:number;to:number;color:string}[]=[];
      if(data.adaptive_at){
        phases.push({name:"Static",from:start,to:Math.min(data.adaptive_at,end),color:"#8397c5"});
        if(data.adaptive_at<end)phases.push({name:"Adaptive",from:data.adaptive_at,to:armed??end,color:"#61bcbb"});
        if(armed)phases.push({name:"Armed",from:armed,to:end,color:"#c5a5fa"});
      }
      return <SpotPlot key={showGoals?"with-goal":"price-only"} traces={traces} label="Spot price and recorded Goal changes" layout={{
        uirevision:`bargain-${days}-${showGoals}`, xaxis:{...axis,type:"date",fixedrange:false,anchor:showGoals?"y2":"y",range:[utc(from-pad),utc(end+pad)],
          nticks:5,tickangle:0,tickformatstops:[
            {dtickrange:[null,86400000],value:"%H:%M\n%d %b"},
            {dtickrange:[86400000,null],value:"%d %b\n%Y"}
          ],
          rangeslider:{visible:false},showspikes:true,spikemode:"across",spikethickness:1},
        shapes:phases.map(p=>({type:"rect",xref:"x",yref:"y domain",x0:utc(p.from),x1:utc(p.to),y0:0,y1:1,
          line:{width:0},fillcolor:p.color,opacity:.055,layer:"below"})),
        annotations:phases.map(p=>({...p,from:Math.max(p.from,from),to:Math.min(p.to,end)}))
          .filter(p => p.to - p.from > (end - from) * (p.name === "Adaptive" ? 0.22 : 0.17))
          .map(p=>({x:utc((p.from+p.to)/2),y:1,xref:"x",yref:"paper",
          text:p.name,showarrow:false,yanchor:"bottom",font:{size:11,color:p.color}})),
        yaxis:{...axis,tickprefix:"$",domain:showGoals?[.29,1]:[0,1]},
        ...(showGoals?{yaxis2:{...axis,domain:[0,.19],ticksuffix:"%",title:{text:"Goal",font:{size:11}}}}:{})
      }}/>;
}

export default function BargainMap({id}:{id:string}) {
  const active = usePanelActive();
  const [candles,setCandles]=useState(false);
  const [days,setDays]=useState(0);
  const [data,setData] = useState<Snapshot>();
  const [error,setError] = useState(false);
  useEffect(()=>{
    if (!active) return;
    let disposed = false;
    let timer:number|undefined;
    async function load() {
      try {
        const value = await fetchApi<Snapshot>(`/api/portfolio/bargains/${encodeURIComponent(id)}/map?history=true`);
        if (disposed) return;
        setData(value);
        setError(false);
        if (!value.active) return;
      } catch { if (!disposed) setError(true); }
      if (!disposed) timer=window.setTimeout(load,60000);
    }
    void load();
    return ()=>{ disposed=true; window.clearTimeout(timer); };
  },[active,id]);
  if(!data) return <p>{error?"Bargain unavailable.":"Opening Market Map…"}</p>;
  const {events,trigger} = data;
  if (!events.length) return <p>No recorded executions for this Bargain.</p>;
  const start = events[0].at, end = events[events.length-1].at;
  return <section className="market-map-workspace bargain-map" aria-label="Bargain Timeline">
    <header><div><a href="/treasury">← Treasury</a> · <a href="/chart">Futures Map</a></div>
      <h2>{data.symbol} · {data.active ? data.phase ?? "Open" : "Closed"}</h2>
      <p className="bargain-caption"><span><span className="wide-word">Bargain </span>{swingReference(id)}</span>
        <span>{data.closes?.length ? `Spot · ${data.interval} ${candles?"candles":"closes"} · UTC` : "Recorded events"}</span>
        {data.initial != null && <span>Initial Goal {data.initial.toFixed(2)}%</span>}
        {data.arm_goal != null ? <span>Armed at {data.arm_goal.toFixed(2)}%</span> : data.goal != null && <span>{data.active ? "Current" : "Last"} Goal {data.goal.toFixed(2)}%</span>}
        {data.initial != null && !data.goals?.length && <span>Goal history unavailable</span>}
      </p>
      {!data.closes?.length && <p>{data.history_unavailable ? "Spot price history unavailable." : "No complete candles in this period."}</p>}
      {error && <p role="alert">Refresh failed. Showing the last snapshot.</p>}
    </header>
    {trigger!=null && <strong style={{color:"#efc76b"}}>{data.trigger_label} ≤ {price(trigger)}</strong>}
    <ol>{events.map((e,i)=><li key={i}><strong style={{color:colors[e.label]}}>{e.label} · {price(e.price)}</strong><time dateTime={new Date(e.at).toISOString()}>{time(e.at)}</time></li>)}</ol>
      <div className="desk-tools map-tools">
        <div>{[1,7,30,0].filter(d=>!d || (data.end??end)-start>d*86400000).map(d=>
          <button type="button" key={d} className="market-map-tool" aria-pressed={days===d} onClick={()=>setDays(d)}>{d?`${d}D`:"All"}</button>)}</div>
        {!!data.closes?.length && <button type="button" className="market-map-tool" aria-pressed={candles} onClick={()=>setCandles(!candles)}>Candles</button>}
      </div>
      <PriceHistory data={data} candles={candles} days={days}/>
  </section>;
}
