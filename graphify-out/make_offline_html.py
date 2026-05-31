"""
make_offline_html.py  —  self-contained offline graph viewer generator
=======================================================================
Reads graph.json (same folder) and writes graph.html: a rich, dependency-free
canvas renderer embedded inline. NO CDN, NO external libraries — works fully
offline (important: no internet at inference in Iran).

Features: force-directed layout, search box, Fit / Freeze buttons, clickable
community legend (toggle visibility), neighbor highlighting on hover/select,
and a detail side panel (type, source location, rationale, connected nodes).

Run from anywhere:
    python graphify-out/make_offline_html.py

This replaces graphify's own `export html`, which injects an unpkg.com
<script> tag that fails to load offline (blank graph, ERR_TIMED_OUT).
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPH_JSON = HERE / "graph.json"
OUT_HTML = HERE / "graph.html"


def load_graph():
    data = json.loads(GRAPH_JSON.read_text(encoding="utf-8"))
    return data


def build_data():
    """Map graph.json → the compact shape the renderer expects."""
    g = load_graph()
    raw_nodes = g.get("nodes", [])
    raw_edges = g.get("links", g.get("edges", []))

    # Community names. graph.json only stores a per-node `community` integer with
    # NO top-level name map, so fall back to .graphify_labels.json (written by the
    # graphify pipeline) for the human-readable legend. Without this the legend
    # reads "Community 0", "Community 1", … instead of the real names.
    communities = g.get("communities") or {}
    if not communities:
        labels_path = HERE / ".graphify_labels.json"
        if labels_path.exists():
            communities = json.loads(labels_path.read_text(encoding="utf-8"))

    ids = {n.get("id") for n in raw_nodes}

    # Degree, recomputed from valid edges (graph.json's stored degree may be stale).
    deg = {n.get("id"): 0 for n in raw_nodes}
    links = []
    for e in raw_edges:
        s, t = e.get("source"), e.get("target")
        if s in ids and t in ids:
            deg[s] += 1
            deg[t] += 1
            links.append({
                "s": s, "t": t,
                "r": e.get("relation", ""),
                "conf": e.get("confidence", "EXTRACTED"),
            })

    nodes = []
    for n in raw_nodes:
        nid = n.get("id")
        try:
            comm = int(n.get("community", 0))
        except (TypeError, ValueError):
            comm = 0
        nodes.append({
            "id": nid,
            "label": n.get("label", nid),
            "c": comm,
            "t": n.get("file_type", "concept"),
            "loc": n.get("source_location", "") or "",
            "rat": n.get("rationale", "") or "",
            "deg": max(deg.get(nid, 0), 1),
        })

    # Communities: keys may be int or str — normalise to str keys for JS lookup.
    comm = {str(k): v for k, v in communities.items()}
    return {"nodes": nodes, "links": links, "communities": comm}


# The renderer below is the rich canvas viewer (no external deps). {DATA_JSON}
# is the only substitution point; everything else is literal JS/CSS/HTML.
TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FinSight AI — Knowledge Graph</title>
<style>
  :root { color-scheme: dark; }
  html,body { margin:0; height:100%; background:#0e1116; color:#e6edf3;
    font:13px/1.4 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; overflow:hidden; }
  #wrap { position:fixed; inset:0; }
  canvas { display:block; cursor:grab; }
  canvas.drag { cursor:grabbing; }
  #side { position:absolute; top:0; right:0; width:330px; max-height:100%; overflow:auto;
    background:rgba(20,24,31,.94); border-left:1px solid #232a33; padding:14px 16px; box-sizing:border-box;
    transform:translateX(100%); transition:transform .18s ease; }
  #side.open { transform:none; }
  #side h2 { margin:0 0 6px; font-size:15px; }
  #side .meta { color:#8b949e; font-size:11px; margin-bottom:8px; }
  #side .rat { background:#161b22; border:1px solid #232a33; border-radius:6px; padding:8px; margin:8px 0; white-space:pre-wrap; }
  #side .nbh { margin-top:10px; }
  #side .nbh a { display:block; color:#79c0ff; text-decoration:none; padding:2px 0; cursor:pointer; }
  #side .nbh a:hover { text-decoration:underline; }
  #side .pill { display:inline-block; padding:1px 7px; border-radius:10px; font-size:10px; margin-right:4px; }
  #legend { position:absolute; left:12px; bottom:12px; background:rgba(20,24,31,.9);
    border:1px solid #232a33; border-radius:8px; padding:10px 12px; max-width:300px; }
  #legend b { font-size:12px; }
  #legend .row { display:flex; align-items:center; gap:7px; margin-top:4px; font-size:11px; cursor:pointer; opacity:.95; }
  #legend .row.off { opacity:.35; }
  #legend .dot { width:11px; height:11px; border-radius:50%; flex:none; }
  #top { position:absolute; left:12px; top:12px; background:rgba(20,24,31,.9);
    border:1px solid #232a33; border-radius:8px; padding:8px 10px; display:flex; gap:8px; align-items:center; }
  #top input { background:#0d1117; border:1px solid #30363d; color:#e6edf3; border-radius:6px; padding:5px 8px; width:210px; }
  #top button { background:#21262d; border:1px solid #30363d; color:#e6edf3; border-radius:6px; padding:5px 9px; cursor:pointer; }
  #top button:hover { background:#30363d; }
  #hint { position:absolute; left:50%; bottom:12px; transform:translateX(-50%); color:#6e7681; font-size:11px; }
  #tip { position:absolute; pointer-events:none; background:#161b22; border:1px solid #30363d;
    border-radius:6px; padding:5px 8px; font-size:11px; max-width:280px; display:none; z-index:5; }
</style>
</head>
<body>
<div id="wrap"><canvas id="cv"></canvas></div>
<div id="top">
  <input id="q" placeholder="Search nodes…" autocomplete="off">
  <button id="fit">Fit</button>
  <button id="freeze">Freeze</button>
</div>
<div id="legend"><b>Communities</b><div id="legrows"></div></div>
<div id="tip"></div>
<div id="side"></div>
<div id="hint">drag node to pin · scroll to zoom · drag bg to pan · click node for details</div>
<script>
const DATA = __DATA_JSON__;
const PALETTE = ['#4c9aff','#f2cc60','#7ee787','#ff7b72','#d2a8ff','#ffa657','#56d4dd','#f778ba','#a5d6ff','#85e89d','#ffab70','#b392f0'];
const commName = (c)=> (DATA.communities && DATA.communities[c]) ? DATA.communities[c] : ('Community '+c);
const color = (c)=> PALETTE[c % PALETTE.length];

const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let W,H,DPR;
function resize(){ DPR=window.devicePixelRatio||1; W=innerWidth; H=innerHeight; cv.width=W*DPR; cv.height=H*DPR; cv.style.width=W+'px'; cv.style.height=H+'px'; ctx.setTransform(DPR,0,0,DPR,0,0); }
addEventListener('resize', ()=>{resize();draw();}); resize();

const nodes = DATA.nodes.map(n=>({...n, x:W/2+(Math.random()-.5)*600, y:H/2+(Math.random()-.5)*600, vx:0, vy:0, fixed:false, r: 5+Math.sqrt(n.deg)*2.4}));
const idx = {}; nodes.forEach((n,i)=>idx[n.id]=i);
const links = DATA.links.filter(l=>idx[l.s]!=null && idx[l.t]!=null).map(l=>({s:idx[l.s], t:idx[l.t], r:l.r, conf:l.conf}));
const adj = nodes.map(()=>[]);
links.forEach(l=>{ adj[l.s].push(l.t); adj[l.t].push(l.s); });

// camera
let scale=0.9, ox=0, oy=0;
function fit(){
  let minx=1e9,miny=1e9,maxx=-1e9,maxy=-1e9;
  nodes.forEach(n=>{minx=Math.min(minx,n.x);miny=Math.min(miny,n.y);maxx=Math.max(maxx,n.x);maxy=Math.max(maxy,n.y);});
  const w=maxx-minx||1, h=maxy-miny||1;
  scale=Math.min(W/(w+160), H/(h+160), 1.6);
  ox=W/2-(minx+w/2)*scale; oy=H/2-(miny+h/2)*scale;
}
const sx=(x)=>x*scale+ox, sy=(y)=>y*scale+oy;
const wx=(px)=>(px-ox)/scale, wy=(py)=>(py-oy)/scale;

// physics (force-directed)
let alpha=1.0, frozen=false;
const off = new Set(); // hidden communities
function visible(n){ return !off.has(n.c); }
function step(){
  if(frozen||alpha<0.005) return;
  for(let i=0;i<nodes.length;i++){
    const a=nodes[i]; if(!visible(a))continue;
    for(let j=i+1;j<nodes.length;j++){
      const b=nodes[j]; if(!visible(b))continue;
      let dx=a.x-b.x, dy=a.y-b.y, d2=dx*dx+dy*dy+0.01; let d=Math.sqrt(d2);
      let f=(a.c===b.c?2600:5200)/d2;
      let fx=dx/d*f, fy=dy/d*f;
      a.vx+=fx; a.vy+=fy; b.vx-=fx; b.vy-=fy;
    }
  }
  links.forEach(l=>{
    const a=nodes[l.s], b=nodes[l.t]; if(!visible(a)||!visible(b))return;
    let dx=b.x-a.x, dy=b.y-a.y, d=Math.sqrt(dx*dx+dy*dy)||1;
    let want = a.c===b.c?90:170;
    let f=(d-want)*0.02;
    let fx=dx/d*f, fy=dy/d*f;
    a.vx+=fx; a.vy+=fy; b.vx-=fx; b.vy-=fy;
  });
  nodes.forEach(n=>{
    if(n.fixed||!visible(n)){n.vx=0;n.vy=0;return;}
    n.vx*=0.86; n.vy*=0.86;
    n.x+=n.vx*alpha; n.y+=n.vy*alpha;
  });
  alpha*=0.992;
}

let sel=-1, hover=-1;
function neighbors(i){ const s=new Set(adj[i]); s.add(i); return s; }
function draw(){
  ctx.clearRect(0,0,W,H);
  const hl = sel>=0 ? neighbors(sel) : (hover>=0?neighbors(hover):null);
  // edges
  ctx.lineWidth=1;
  links.forEach(l=>{
    const a=nodes[l.s], b=nodes[l.t]; if(!visible(a)||!visible(b))return;
    const on = hl ? (hl.has(l.s)&&hl.has(l.t)) : false;
    ctx.strokeStyle = hl ? (on?'rgba(180,200,230,.8)':'rgba(120,130,145,.06)') : (l.conf==='INFERRED'?'rgba(140,150,170,.28)':'rgba(140,150,170,.5)');
    if(l.conf==='INFERRED'){ ctx.setLineDash([4,3]); } else { ctx.setLineDash([]); }
    ctx.beginPath(); ctx.moveTo(sx(a.x),sy(a.y)); ctx.lineTo(sx(b.x),sy(b.y)); ctx.stroke();
  });
  ctx.setLineDash([]);
  // nodes
  nodes.forEach((n,i)=>{
    if(!visible(n))return;
    const dim = hl && !hl.has(i);
    const R=n.r*Math.max(scale,.5);
    ctx.globalAlpha = dim?0.18:1;
    ctx.beginPath(); ctx.arc(sx(n.x),sy(n.y),R,0,7);
    ctx.fillStyle=color(n.c); ctx.fill();
    if(i===sel){ ctx.lineWidth=2.5; ctx.strokeStyle='#fff'; ctx.stroke(); }
    if((n.deg>=4 || i===sel || i===hover || scale>1.3) && !dim){
      ctx.globalAlpha=1; ctx.fillStyle='#e6edf3'; ctx.font='11px sans-serif';
      const lab=n.label.length>30?n.label.slice(0,29)+'…':n.label;
      ctx.fillText(lab, sx(n.x)+R+3, sy(n.y)+4);
    }
  });
  ctx.globalAlpha=1;
}
function loop(){ step(); draw(); requestAnimationFrame(loop); } loop();

// legend
const legrows=document.getElementById('legrows');
[...new Set(nodes.map(n=>n.c))].sort((a,b)=>a-b).forEach(c=>{
  const row=document.createElement('div'); row.className='row';
  row.innerHTML='<span class="dot" style="background:'+color(c)+'"></span>'+commName(c);
  row.onclick=()=>{ if(off.has(c))off.delete(c); else off.add(c); row.classList.toggle('off'); alpha=Math.max(alpha,.3); };
  legrows.appendChild(row);
});

// picking
function pick(px,py){
  let best=-1,bd=1e9;
  for(let i=0;i<nodes.length;i++){ const n=nodes[i]; if(!visible(n))continue;
    const dx=sx(n.x)-px, dy=sy(n.y)-py, d=dx*dx+dy*dy; const R=(n.r*Math.max(scale,.5)+4);
    if(d<R*R && d<bd){bd=d;best=i;} }
  return best;
}
const tip=document.getElementById('tip');
let dragNode=-1, panning=false, lastx=0,lasty=0, moved=false;
cv.addEventListener('mousedown',e=>{
  const i=pick(e.clientX,e.clientY); moved=false;
  if(i>=0){ dragNode=i; nodes[i].fixed=true; cv.classList.add('drag'); }
  else { panning=true; cv.classList.add('drag'); }
  lastx=e.clientX; lasty=e.clientY;
});
addEventListener('mousemove',e=>{
  if(dragNode>=0){ moved=true; nodes[dragNode].x=wx(e.clientX); nodes[dragNode].y=wy(e.clientY); alpha=Math.max(alpha,.25); }
  else if(panning){ moved=true; ox+=e.clientX-lastx; oy+=e.clientY-lasty; lastx=e.clientX; lasty=e.clientY; }
  else {
    const i=pick(e.clientX,e.clientY); hover=i;
    if(i>=0){ const n=nodes[i]; tip.style.display='block'; tip.style.left=(e.clientX+12)+'px'; tip.style.top=(e.clientY+12)+'px';
      tip.innerHTML='<b>'+n.label+'</b><br><span style="color:#8b949e">'+(n.t||'')+(n.loc?(' · '+n.loc):'')+'</span>'; }
    else tip.style.display='none';
  }
});
addEventListener('mouseup',e=>{
  if(dragNode>=0 && !moved){ select(dragNode); }
  else if(!moved && !panning){ const i=pick(e.clientX,e.clientY); select(i); }
  dragNode=-1; panning=false; cv.classList.remove('drag');
});
cv.addEventListener('dblclick',e=>{ const i=pick(e.clientX,e.clientY); if(i>=0){ nodes[i].fixed=false; alpha=.5; } });
cv.addEventListener('wheel',e=>{ e.preventDefault();
  const f=e.deltaY<0?1.12:0.89; const mx=e.clientX,my=e.clientY;
  ox=mx-(mx-ox)*f; oy=my-(my-oy)*f; scale*=f; draw();
},{passive:false});

const side=document.getElementById('side');
function select(i){
  sel=i;
  if(i<0){ side.classList.remove('open'); return; }
  const n=nodes[i];
  const nb=[...new Set(adj[i])].map(j=>nodes[j]).sort((a,b)=>a.c-b.c);
  let html='<h2>'+n.label+'</h2>';
  html+='<div class="meta"><span class="pill" style="background:'+color(n.c)+'33;color:'+color(n.c)+'">'+commName(n.c)+'</span>'+(n.t?'<span class="pill" style="background:#30363d">'+n.t+'</span>':'')+'</div>';
  if(n.loc) html+='<div class="meta">source: FINSIGHT_CLAUDE_CODE_CONTEXT.md '+n.loc+'</div>';
  if(n.rat) html+='<div class="rat">'+n.rat+'</div>';
  html+='<div class="nbh"><b>Connected to ('+nb.length+')</b>';
  nb.forEach(m=>{ html+='<a data-id="'+m.id+'"><span class="dot" style="display:inline-block;width:8px;height:8px;border-radius:50%;background:'+color(m.c)+';margin-right:6px"></span>'+m.label+'</a>'; });
  html+='</div>';
  side.innerHTML=html; side.classList.add('open');
  side.querySelectorAll('a[data-id]').forEach(a=>a.onclick=()=>{ const j=idx[a.getAttribute('data-id')]; if(j!=null){ select(j); centerOn(j);} });
}
function centerOn(i){ const n=nodes[i]; ox=W/2-n.x*scale; oy=H/2-n.y*scale; }

document.getElementById('fit').onclick=()=>{fit();draw();};
document.getElementById('freeze').onclick=(e)=>{ frozen=!frozen; e.target.textContent=frozen?'Resume':'Freeze'; if(!frozen)alpha=Math.max(alpha,.3); };
document.getElementById('q').addEventListener('input',e=>{
  const v=e.target.value.toLowerCase().trim(); if(!v){return;}
  const i=nodes.findIndex(n=>n.label.toLowerCase().includes(v));
  if(i>=0){ select(i); centerOn(i); }
});
setTimeout(()=>{ for(let k=0;k<280;k++) step(); fit(); draw(); }, 30);
</script>
</body>
</html>
"""


def main():
    if not GRAPH_JSON.exists():
        raise SystemExit(f"graph.json not found at {GRAPH_JSON}")
    data = build_data()
    data_json = json.dumps(data, ensure_ascii=False)
    html = TEMPLATE.replace("__DATA_JSON__", data_json)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"offline graph.html written: {len(html)} bytes; "
          f"{len(data['nodes'])} nodes {len(data['links'])} edges; "
          f"{len(data['communities'])} communities")


if __name__ == "__main__":
    main()
