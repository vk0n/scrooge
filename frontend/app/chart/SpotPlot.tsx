import { useEffect, useRef, useState } from "react";
import { usePanelActive } from "../../components/WorkspaceShell";

export function useMapFullscreen() {
  const toggleRef = useRef<HTMLButtonElement>(null);
  const active=usePanelActive();
  const [full,setFull]=useState(false);
  useEffect(()=>{
    if (!active) setFull(false);
    if (!active || !full) return;
    document.body.classList.add("chart-fullscreen-active");
    const escape=(e:KeyboardEvent)=>{if(e.key==="Escape")setFull(false);};
    window.addEventListener("keydown",escape);
    const toggle = toggleRef.current;
    const background: HTMLElement[] = [];
    for (let node = toggle?.closest<HTMLElement>(".market-map-workspace-fullscreen"); node?.parentElement && node !== document.body; node = node.parentElement) {
      for (const sibling of Array.from(node.parentElement.children)) {
        if (sibling !== node && sibling instanceof HTMLElement && !sibling.inert) {
          sibling.inert = true;
          background.push(sibling);
        }
      }
    }
    toggle?.focus({ preventScroll: true });
    return () => {
      background.forEach(element => { element.inert = false; });
      toggle?.focus({ preventScroll: true });
      document.body.classList.remove("chart-fullscreen-active");
      window.removeEventListener("keydown",escape);
    };
  },[active,full]);
  return {
    expanded: full,
    className:full?" market-map-workspace-fullscreen":"",
    button:<button ref={toggleRef} type="button" className="market-map-tool market-map-fullscreen-toggle" onClick={()=>setFull(!full)}>{full?"Exit fullscreen":"Fullscreen"}</button>
  };
}

export const plotAxis = {gridcolor:"#202d3d", zeroline:false, automargin:true, fixedrange:true};
export function SpotPlot({traces,layout,label}:{traces:object[];layout:object;label:string}) {
  const active=usePanelActive();
  const plot=useRef<HTMLDivElement>(null);
  const purge=useRef<()=>void>();
  const [error,setError]=useState(false);
  useEffect(()=>()=>purge.current?.(),[]);
  useEffect(()=>{
    const node=plot.current;
    if (!active || !node) return;
    let disposed=false;
    let observer:ResizeObserver|undefined;
    async function draw(){
      const Plotly=(await import("plotly.js-dist-min")).default;
      if(disposed || !node)return;
      purge.current=()=>Plotly.purge(node);
      await Plotly.react(node,traces,{
        autosize:true, showlegend:false, dragmode:"pan", paper_bgcolor:"transparent",plot_bgcolor:"transparent",
        font:{color:"#adbdcf",size:12},margin:{l:68,r:18,t:20,b:38},
        hovermode:"x",spikedistance:-1,...layout
      },{displayModeBar:false,scrollZoom:true,doubleClick:"reset"});
      if(disposed)return;
      setError(false);
      observer=new ResizeObserver(()=>{
        if(disposed || !node.clientWidth || !node.clientHeight)return;
        void Plotly.Plots.resize(node).catch(()=>{
          if(!disposed && node.clientWidth && node.clientHeight)setError(true);
        });
      });
      observer.observe(node);
    }
    void draw().catch(()=>{if(!disposed)setError(true);});
    return ()=>{disposed=true;observer?.disconnect();};
  },[active,traces,layout]);
  return <div className="bargain-plot" aria-label={label}>
    <div ref={plot}/>{error && <p role="status">Chart unavailable.</p>}
  </div>;
}
