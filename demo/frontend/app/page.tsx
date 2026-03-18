"use client";
import { useEffect, useState, useRef, useCallback } from "react";
import { api, type StationWeather } from "@/lib/api";
import Link from "next/link";

declare global { interface Window { L: any; } }

const QUZHOU_CENTER: [number, number] = [36.76, 114.96];
const TDT_PROXY = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8080") + "/api/tianditu/";
const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8080";

const MODELS: Record<string, { name: string; color: string; rmse: string }> = {
  pangu:      { name: "Pangu-Weather",  color: "#3b82f6", rmse: "1.810" },
  graphcast:  { name: "GraphCast",      color: "#8b5cf6", rmse: "1.774" },
  fourcastnet:{ name: "FourCastNet v2", color: "#10b981", rmse: "1.953" },
};

const VARS = [
  { id:"t2",  name:"2m气温", unit:"°C",
    stops:[[-30,"#08306b"],[-20,"#08519c"],[-10,"#2171b5"],[-5,"#4292c6"],[0,"#6baed6"],[5,"#9ecae1"],[10,"#c7e9c0"],[15,"#74c476"],[20,"#fcbba1"],[25,"#fb6a4a"],[30,"#ef3b2c"],[35,"#cb181d"],[40,"#67000d"]] as [number,string][] },
  { id:"u10", name:"10m纬向风", unit:"m/s",
    stops:[[-10,"#08306b"],[-5,"#2171b5"],[0,"#f0f0f0"],[5,"#fb6a4a"],[10,"#67000d"]] as [number,string][] },
  { id:"msl", name:"海平面气压", unit:"hPa",
    stops:[[990,"#08306b"],[1000,"#2171b5"],[1010,"#6baed6"],[1013,"#c6dbef"],[1020,"#fcbba1"],[1030,"#fb6a4a"],[1050,"#67000d"]] as [number,string][] },
];

export default function HomePage() {
  const mapRef = useRef<HTMLDivElement>(null);
  const mapObj = useRef<any>(null);
  const gridRef = useRef<any>(null);
  const globalRef = useRef<any>(null);
  const markersRef = useRef<any[]>([]);

  const [stations, setStations] = useState<StationWeather[]>([]);
  const [model, setModel] = useState("pangu");
  const [varId, setVarId] = useState("t2");
  const [step, setStep] = useState(4);
  const [maxStep, setMaxStep] = useState(40);
  const [playing, setPlaying] = useState(false);
  const [info, setInfo] = useState<any>(null);
  const [ready, setReady] = useState(false);
  const [zoomLevel, setZoomLevel] = useState(4);
  const timerRef = useRef<any>(null);

  useEffect(() => { api.getCurrentAll().then(d => setStations(d.stations)); }, []);

  // Wait for Leaflet then init
  useEffect(() => {
    if (!mapRef.current || mapObj.current) return;
    const iv = setInterval(() => {
      if (!window.L) return;
      clearInterval(iv);
      createMap();
    }, 100);
    return () => clearInterval(iv);
  }, []);

  function createMap() {
    const L = window.L;
    // Panes for layering (same as wqpage)
    const map = L.map(mapRef.current!, {
      center: [35, 105], zoom: 4,
      zoomControl: false, attributionControl: false,
      minZoom: 2, maxZoom: 18,
    });
    L.control.zoom({ position: "bottomright" }).addTo(map);

    map.createPane("basemapPane");    map.getPane("basemapPane").style.zIndex = "1";
    map.createPane("weatherPane");    map.getPane("weatherPane").style.zIndex = "200";
    map.createPane("annotationPane"); map.getPane("annotationPane").style.zIndex = "400";
    map.createPane("boundaryPane");   map.getPane("boundaryPane").style.zIndex = "500";
    map.createPane("markerPane2");    map.getPane("markerPane2").style.zIndex = "600";

    // 1. Tianditu vector base
    L.tileLayer(`${TDT_PROXY}?T=vec_w&x={x}&y={y}&z={z}&s={s}`, {
      subdomains: ["0","1","2","3","4","5","6","7"], maxZoom: 18, pane: "basemapPane",
    }).addTo(map);

    // 2. Tianditu annotation (place names at all zoom levels)
    L.tileLayer(`${TDT_PROXY}?T=cva_w&x={x}&y={y}&z={z}&s={s}`, {
      subdomains: ["0","1","2","3","4","5","6","7"], maxZoom: 18, pane: "annotationPane",
    }).addTo(map);

    // 3. Tianditu boundary (administrative borders)
    L.tileLayer(`${TDT_PROXY}?T=cta_w&x={x}&y={y}&z={z}&s={s}`, {
      subdomains: ["0","1","2","3","4","5","6","7"], maxZoom: 18, pane: "boundaryPane", opacity: 0.7,
    }).addTo(map);

    // Quzhou boundary highlight - always visible, click to zoom in
    L.rectangle([[36.55,114.85],[36.95,115.20]], {
      color:"#f59e0b", weight:2, fillColor:"#f59e0b", fillOpacity:0.06, dashArray:"8 4", pane:"boundaryPane",
    }).addTo(map)
      .bindTooltip("曲周县 - 点击进入田间小气候",{direction:"top"})
      .on("click",()=>map.flyTo(QUZHOU_CENTER,11,{duration:1.5}));

    const updateVisibility = () => {
      const z = map.getZoom();
      setZoomLevel(z);
      markersRef.current.forEach(m => z>=9 ? map.addLayer(m) : map.removeLayer(m));
    };
    map.on("zoomend", updateVisibility);
    updateVisibility();

    mapObj.current = map;
    setReady(true);
  }

  // Station markers
  useEffect(() => {
    if (!ready || !stations.length) return;
    const L = window.L, map = mapObj.current;
    markersRef.current.forEach(m => map.removeLayer(m));
    markersRef.current = [];

    stations.forEach(s => {
      const icon = L.divIcon({
        className:"",
        html:`<div style="width:28px;height:28px;border-radius:50%;background:rgba(37,99,235,0.2);border:2px solid #2563eb;display:flex;align-items:center;justify-content:center;box-shadow:0 0 10px rgba(37,99,235,0.5);cursor:pointer"><div style="width:8px;height:8px;border-radius:50%;background:#2563eb"></div></div>`,
        iconSize:[28,28],iconAnchor:[14,14],
      });
      const m = L.marker([s.lat,s.lon],{icon,pane:"markerPane2"});
      m.bindPopup(`<div style="min-width:200px"><div style="font-weight:700;font-size:14px;margin-bottom:8px">${s.station_name}</div><div style="display:grid;grid-template-columns:1fr 1fr;gap:6px"><div style="background:#f0f9ff;padding:8px;border-radius:8px"><div style="font-size:10px;color:#94a3b8">气温</div><div style="font-size:18px;font-weight:700;color:#2563eb">${s.ta??"-"}°C</div></div><div style="background:#f0fdf4;padding:8px;border-radius:8px"><div style="font-size:10px;color:#94a3b8">湿度</div><div style="font-size:18px;font-weight:700;color:#16a34a">${s.rh??"-"}%</div></div><div style="background:#fafafa;padding:8px;border-radius:8px"><div style="font-size:10px;color:#94a3b8">风速</div><div style="font-weight:600">${s.ws??"-"} m/s</div></div><div style="background:#fafafa;padding:8px;border-radius:8px"><div style="font-size:10px;color:#94a3b8">作物</div><div style="font-weight:600">${s.crop}</div></div></div><a href="/forecast?station=${s.station_id}" style="display:block;text-align:center;margin-top:10px;padding:6px;background:#2563eb;color:#fff;border-radius:6px;text-decoration:none;font-size:12px;font-weight:600">查看24h预报 →</a></div>`,{maxWidth:260});

      const lbl = L.divIcon({
        className:"",
        html:`<div style="font-size:11px;font-weight:600;color:#1e293b;text-shadow:0 0 3px #fff,0 0 3px #fff;white-space:nowrap;pointer-events:none">${s.station_name}</div>`,
        iconSize:[80,16],iconAnchor:[40,-8],
      });
      const lm = L.marker([s.lat,s.lon],{icon:lbl,interactive:false,pane:"markerPane2"});

      if (map.getZoom()>=9){m.addTo(map);lm.addTo(map);}
      markersRef.current.push(m,lm);
    });
  }, [ready, stations]);

  // Load grid data
  useEffect(() => {
    if (!ready) return;
    fetch(`${API}/api/grid/nc/${model}?file_idx=5&time_step=${step}&variable=${varId}`)
      .then(r=>r.json()).then(d=>{
        if(d.error)return;
        setInfo(d); setMaxStep(d.n_times-1);
        renderGrid(d);
      }).catch(()=>{});
  }, [ready, model, varId, step]);

  function renderGrid(data:any) {
    if(!mapObj.current||!data?.grid)return;
    const L=window.L, map=mapObj.current;
    if(gridRef.current)map.removeLayer(gridRef.current);

    const {lat,lon,grid}=data;

    // Compute local min/max for color stretch
    let vmin=Infinity, vmax=-Infinity;
    for(let y=0;y<lat.length;y++)for(let x=0;x<lon.length;x++){
      const v=grid[y][x]; if(v==null||isNaN(v))continue;
      if(v<vmin)vmin=v; if(v>vmax)vmax=v;
    }
    // Add some padding so extremes aren't at edge
    const pad = Math.max((vmax-vmin)*0.05, 0.5);
    vmin -= pad; vmax += pad;

    // Build local color stops from blue→cyan→green→yellow→orange→red
    const localStops: [number,string][] = [
      [vmin, "#023858"],
      [vmin+(vmax-vmin)*0.12, "#045a8d"],
      [vmin+(vmax-vmin)*0.25, "#0570b0"],
      [vmin+(vmax-vmin)*0.38, "#2ca25f"],
      [vmin+(vmax-vmin)*0.50, "#41ae76"],
      [vmin+(vmax-vmin)*0.62, "#d9f0a3"],
      [vmin+(vmax-vmin)*0.75, "#f7c948"],
      [vmin+(vmax-vmin)*0.87, "#e6550d"],
      [vmax, "#a50f15"],
    ];

    // Bilinear interpolation for smooth rendering
    const upscale = 40;
    const w = (lon.length-1)*upscale, h = (lat.length-1)*upscale;
    const cv = document.createElement("canvas");
    cv.width = w; cv.height = h;
    const ctx = cv.getContext("2d")!;
    const imgData = ctx.createImageData(w, h);

    for(let py=0; py<h; py++) {
      const fy = py / upscale;
      const y0 = Math.floor(fy), y1 = Math.min(y0+1, lat.length-1);
      const wy = fy - y0;
      for(let px=0; px<w; px++) {
        const fx = px / upscale;
        const x0 = Math.floor(fx), x1 = Math.min(x0+1, lon.length-1);
        const wx = fx - x0;
        const v00=grid[y0][x0], v10=grid[y0][x1], v01=grid[y1][x0], v11=grid[y1][x1];
        if(v00==null||v10==null||v01==null||v11==null) continue;
        const val = v00*(1-wx)*(1-wy) + v10*wx*(1-wy) + v01*(1-wx)*wy + v11*wx*wy;
        const color = interpColorRGB(val, localStops);
        const idx = (py*w+px)*4;
        imgData.data[idx]=color[0]; imgData.data[idx+1]=color[1]; imgData.data[idx+2]=color[2]; imgData.data[idx+3]=210;
      }
    }
    ctx.putImageData(imgData, 0, 0);

    const b = L.latLngBounds([lat[lat.length-1],lon[0]],[lat[0],lon[lon.length-1]]);
    gridRef.current = L.imageOverlay(cv.toDataURL(), b, {opacity:0.85, pane:"weatherPane"}).addTo(map);
  }

  // Global layer
  useEffect(()=>{
    if(!ready)return;
    fetch(`${API}/api/grid/global/temp/latest`)
      .then(r=>r.json()).then(i=>{
        if(i.error||!i.files?.length)return;
        return fetch(`${API}/api/grid/global/temp?date_folder=${i.date}&filename=${i.files[0]}`);
      }).then(r=>r?.json()).then(d=>{
        if(!d||!Array.isArray(d)||!d[0]?.header)return;
        renderGlobal(d[0]);
      }).catch(()=>{});
  },[ready]);

  function renderGlobal(block:any){
    if(!mapObj.current)return;
    const L=window.L,map=mapObj.current;
    if(globalRef.current)map.removeLayer(globalRef.current);
    const{header,data:vals}=block;
    const{nx,ny,lo1,la1,dx,dy}=header;
    const skip=2, w=Math.ceil(nx/skip), h=Math.ceil(ny/skip);
    const cv=document.createElement("canvas");
    cv.width=w;cv.height=h;
    const ctx=cv.getContext("2d")!;
    const vc=VARS[0];
    for(let j=0;j<h;j++)for(let i=0;i<w;i++){
      const idx=(j*skip)*nx+(i*skip);
      if(idx>=vals.length)continue;
      const v=vals[idx]; if(v==null||isNaN(v))continue;
      ctx.fillStyle=interpColor(v,vc.stops);
      ctx.fillRect(i,j,1,1);
    }
    const b=L.latLngBounds([la1-(ny-1)*dy,lo1],[la1,lo1+(nx-1)*dx]);
    globalRef.current=L.imageOverlay(cv.toDataURL(),b,{opacity:0.5,pane:"weatherPane"}).addTo(map);
  }

  // Playback
  useEffect(()=>{
    if(playing){timerRef.current=setInterval(()=>setStep(p=>p>=maxStep?0:p+1),600);}
    else clearInterval(timerRef.current);
    return ()=>clearInterval(timerRef.current);
  },[playing,maxStep]);

  const vc=VARS.find(v=>v.id===varId)||VARS[0];

  return (
    <div style={{position:"absolute",inset:0,overflow:"hidden"}}>
      <div ref={mapRef} style={{width:"100vw",height:"100vh"}}/>

      {/* Top bar */}
      <div style={{position:"absolute",top:0,left:0,right:0,zIndex:1000,background:"linear-gradient(180deg,rgba(0,0,0,0.5),transparent)",padding:"12px 20px",display:"flex",justifyContent:"space-between",alignItems:"center"}}>
        <div style={{display:"flex",alignItems:"center",gap:10}}>
          <div style={{width:32,height:32,background:"#2563eb",borderRadius:8,display:"flex",alignItems:"center",justifyContent:"center"}}>
            <span style={{color:"#fff",fontWeight:800,fontSize:12}}>MC</span>
          </div>
          <div>
            <div style={{color:"#fff",fontWeight:700,fontSize:14}}>田间小气候监测预测系统</div>
            <div style={{color:"rgba(255,255,255,0.45)",fontSize:10}}>曲周县农业气象网络 · {stations.length} 站点</div>
          </div>
        </div>
        <div style={{display:"flex",gap:6}}>
          {[{h:"/forecast",l:"预报中心"},{h:"/history",l:"历史数据"},{h:"/ops",l:"运维管理"},{h:"/about",l:"关于"}].map(x=>(
            <Link key={x.h} href={x.h} style={{padding:"6px 14px",background:"rgba(255,255,255,0.1)",color:"#fff",borderRadius:6,fontSize:12,textDecoration:"none",border:"1px solid rgba(255,255,255,0.08)"}}>{x.l}</Link>
          ))}
        </div>
      </div>

      {/* Back to global button - only visible when zoomed into Quzhou */}
      {zoomLevel >= 9 && (
        <div style={{position:"absolute",top:62,left:"50%",transform:"translateX(-50%)",zIndex:1000}}>
          <button onClick={()=>mapObj.current?.flyTo([35,105],4,{duration:1.2})} style={{
            padding:"8px 20px",background:"rgba(15,23,42,0.9)",color:"#e2e8f0",border:"1px solid rgba(255,255,255,0.15)",
            borderRadius:8,fontSize:13,cursor:"pointer",backdropFilter:"blur(12px)",fontWeight:500,
          }}>
            ← 返回全局视图
          </button>
        </div>
      )}

      {/* Left panel */}
      <div style={{position:"absolute",top:62,left:12,zIndex:1000,width:210,display:"flex",flexDirection:"column",gap:8}}>
        <PB title="气象大模型">
          {Object.entries(MODELS).map(([id,m])=>(
            <div key={id} onClick={()=>setModel(id)} style={{padding:"6px 10px",borderRadius:6,cursor:"pointer",marginBottom:2,background:model===id?`${m.color}20`:"transparent",border:model===id?`1px solid ${m.color}55`:"1px solid transparent"}}>
              <div style={{display:"flex",justifyContent:"space-between",alignItems:"center"}}>
                <span style={{color:"#e2e8f0",fontSize:12,fontWeight:model===id?700:400}}>{m.name}</span>
                {model===id&&<div style={{width:7,height:7,borderRadius:"50%",background:m.color,boxShadow:`0 0 6px ${m.color}`}}/>}
              </div>
              <div style={{fontSize:9,color:"#475569"}}>融合RMSE: {m.rmse}°C</div>
            </div>
          ))}
        </PB>
        <PB title="气象变量">
          {VARS.map(v=>(
            <div key={v.id} onClick={()=>setVarId(v.id)} style={{padding:"5px 10px",borderRadius:6,cursor:"pointer",marginBottom:2,background:varId===v.id?"rgba(59,130,246,0.15)":"transparent"}}>
              <span style={{color:varId===v.id?"#93c5fd":"#94a3b8",fontSize:12,fontWeight:varId===v.id?600:400}}>{v.name} ({v.unit})</span>
            </div>
          ))}
        </PB>
        <PB title="视图导航">
          <button onClick={()=>mapObj.current?.flyTo([35,105],4,{duration:1.2})} style={nb}>全局视图</button>
          <button onClick={()=>mapObj.current?.flyTo(QUZHOU_CENTER,11,{duration:1.5})} style={nb}>进入曲周县小气候</button>
        </PB>
      </div>

      {/* Right panel - station info when zoomed in */}
      {zoomLevel >= 9 && stations.length > 0 && (
        <div style={{position:"absolute",top:62,right:12,zIndex:1000,width:210}}>
          <PB title="站点实况">
            <div style={{maxHeight:320,overflowY:"auto",display:"flex",flexDirection:"column",gap:4}}>
              {stations.slice(0,6).map(s=>(
                <div key={s.station_id} style={{padding:"6px 8px",background:"rgba(255,255,255,0.04)",borderRadius:6,display:"flex",justifyContent:"space-between",alignItems:"center"}}>
                  <div>
                    <div style={{fontSize:11,color:"#e2e8f0",fontWeight:600}}>{s.station_name}</div>
                    <div style={{fontSize:9,color:"#64748b"}}>{s.crop}</div>
                  </div>
                  <div style={{textAlign:"right"}}>
                    <div style={{fontSize:14,fontWeight:700,color:"#3b82f6"}}>{s.ta??"-"}°</div>
                    <div style={{fontSize:9,color:"#64748b"}}>{s.rh??"-"}%</div>
                  </div>
                </div>
              ))}
            </div>
            <Link href="/forecast" style={{display:"block",textAlign:"center",marginTop:8,padding:"5px",background:"rgba(37,99,235,0.2)",color:"#93c5fd",borderRadius:6,textDecoration:"none",fontSize:11,fontWeight:600}}>
              查看详细预报 →
            </Link>
          </PB>
        </div>
      )}

      {/* Bottom timeline */}
      <div style={{position:"absolute",bottom:14,left:"50%",transform:"translateX(-50%)",zIndex:1000,background:"rgba(15,23,42,0.9)",borderRadius:10,padding:"8px 16px",backdropFilter:"blur(12px)",border:"1px solid rgba(255,255,255,0.06)",display:"flex",alignItems:"center",gap:10,width:"min(600px,90vw)"}}>
        <button onClick={()=>setPlaying(!playing)} style={{width:30,height:30,borderRadius:"50%",background:playing?"#ef4444":"#2563eb",border:"none",color:"#fff",fontSize:13,cursor:"pointer",display:"flex",alignItems:"center",justifyContent:"center",flexShrink:0}}>{playing?"||":">"}</button>
        <div style={{flex:1}}>
          <input type="range" min={0} max={maxStep} value={step} onChange={e=>{setStep(+e.target.value);setPlaying(false)}} style={{width:"100%",accentColor:"#2563eb",height:3}}/>
          <div style={{display:"flex",justifyContent:"space-between",fontSize:8,color:"#475569"}}><span>0h</span><span>{Math.round(maxStep*3)}h</span><span>{maxStep*6}h</span></div>
        </div>
        <div style={{textAlign:"right",flexShrink:0,minWidth:45}}><div style={{fontSize:13,color:"#e2e8f0",fontWeight:700}}>+{step*6}h</div></div>
        <div style={{borderLeft:"1px solid rgba(255,255,255,0.1)",paddingLeft:10,flexShrink:0}}>
          <div style={{fontSize:9,color:"#64748b",marginBottom:2}}>{vc.name}</div>
          <div style={{display:"flex",height:8,borderRadius:2,overflow:"hidden",width:100}}>
            {["#08519c","#3182bd","#6baed6","#74c476","#a1d99b","#fed976","#fd8d3c","#e6550d","#a63603"].map((c,i)=><div key={i} style={{flex:1,background:c}}/>)}
          </div>
          <div style={{display:"flex",justifyContent:"space-between",fontSize:7,color:"#475569",marginTop:1}}>
            <span>{info?.min ?? ""}</span><span>{info?.max ?? ""}{vc.unit}</span>
          </div>
        </div>
      </div>

      <div style={{position:"absolute",bottom:14,right:12,zIndex:1000,background:"rgba(15,23,42,0.9)",borderRadius:8,padding:"6px 12px",border:"1px solid rgba(255,255,255,0.06)",fontSize:11,color:"#cbd5e1"}}>
        <span style={{color:"#3b82f6",fontWeight:700}}>{stations.length}</span> 站点在线
      </div>
    </div>
  );
}

function PB({title,children}:{title:string;children:React.ReactNode}){
  return <div style={{background:"rgba(15,23,42,0.88)",borderRadius:10,padding:12,backdropFilter:"blur(12px)",border:"1px solid rgba(255,255,255,0.06)"}}><div style={{fontSize:10,color:"#64748b",fontWeight:600,marginBottom:6,textTransform:"uppercase",letterSpacing:"0.05em"}}>{title}</div>{children}</div>;
}

const nb:React.CSSProperties={width:"100%",padding:"6px 10px",background:"rgba(255,255,255,0.05)",border:"1px solid rgba(255,255,255,0.08)",borderRadius:6,color:"#cbd5e1",fontSize:12,cursor:"pointer",marginBottom:3,textAlign:"left"};

function interpColorRGB(v:number,stops:[number,string][]):[number,number,number]{
  if(v<=stops[0][0])return ph(stops[0][1]);
  if(v>=stops[stops.length-1][0])return ph(stops[stops.length-1][1]);
  for(let i=1;i<stops.length;i++){
    if(v<=stops[i][0]){
      const f=(v-stops[i-1][0])/(stops[i][0]-stops[i-1][0]);
      const[ra,ga,ba]=ph(stops[i-1][1]),[rb,gb,bb]=ph(stops[i][1]);
      return[Math.round(ra+(rb-ra)*f),Math.round(ga+(gb-ga)*f),Math.round(ba+(bb-ba)*f)];
    }
  }
  return ph(stops[stops.length-1][1]);
}

function interpColor(v:number,stops:[number,string][]):string{
  if(v<=stops[0][0])return stops[0][1];
  if(v>=stops[stops.length-1][0])return stops[stops.length-1][1];
  for(let i=1;i<stops.length;i++){
    if(v<=stops[i][0]){
      const f=(v-stops[i-1][0])/(stops[i][0]-stops[i-1][0]);
      return lerpHex(stops[i-1][1],stops[i][1],f);
    }
  }
  return stops[stops.length-1][1];
}
function lerpHex(a:string,b:string,t:number):string{
  const[ra,ga,ba]=ph(a),[rb,gb,bb]=ph(b);
  return`rgb(${Math.round(ra+(rb-ra)*t)},${Math.round(ga+(gb-ga)*t)},${Math.round(ba+(bb-ba)*t)})`;
}
function ph(h:string):[number,number,number]{return[parseInt(h.slice(1,3),16),parseInt(h.slice(3,5),16),parseInt(h.slice(5,7),16)];}
