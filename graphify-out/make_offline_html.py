"""
make_offline_html.py  —  self-contained offline graph viewer generator
=======================================================================
Reads graph.json (same folder) and writes graph.html with a dependency-free
canvas force-directed renderer embedded inline. NO CDN, NO external libraries —
works fully offline (important: no internet at inference in Iran).

Run from anywhere:
    python graphify-out/make_offline_html.py

This replaces graphify's own `export html`, which injects an unpkg.com
<script> tag that fails to load offline (blank graph, ERR_TIMED_OUT).
"""

import json
import html as _html
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPH_JSON = HERE / "graph.json"
OUT_HTML = HERE / "graph.html"

PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
    "#dcbeff", "#9a6324", "#fffac8", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#ffffff",
]


def load_graph():
    data = json.loads(GRAPH_JSON.read_text(encoding="utf-8"))
    return data.get("nodes", []), data.get("links", data.get("edges", []))


def build_payload(nodes, edges):
    out_nodes = []
    for n in nodes:
        try:
            comm = int(n.get("community", 0))
        except (TypeError, ValueError):
            comm = 0
        out_nodes.append({
            "id": n.get("id"),
            "label": n.get("label", n.get("id", "")),
            "community": comm,
            "type": n.get("file_type", "concept"),
            "degree": 0,
        })

    deg = {n["id"]: 0 for n in out_nodes}
    out_edges = []
    for e in edges:
        s, t = e.get("source"), e.get("target")
        if s in deg and t in deg:
            deg[s] += 1
            deg[t] += 1
            out_edges.append({
                "source": s, "target": t,
                "relation": e.get("relation", e.get("label", "")),
                "confidence": e.get("confidence", "EXTRACTED"),
            })
    for n in out_nodes:
        n["degree"] = deg.get(n["id"], 0)
    return out_nodes, out_edges


def render(nodes, edges, labels):
    payload = json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=False)
    palette = json.dumps(PALETTE)
    labels_json = json.dumps(labels, ensure_ascii=False)
    title = "FinSight Knowledge Graph"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_html.escape(title)}</title>
<style>
  html, body {{ margin:0; height:100%; background:#11141a; color:#e6e6e6;
                font-family:Segoe UI, system-ui, sans-serif; overflow:hidden; }}
  #wrap {{ display:flex; height:100vh; }}
  #side {{ width:280px; padding:14px 16px; box-sizing:border-box;
           background:#171b22; border-right:1px solid #262c36; overflow-y:auto; }}
  #side h1 {{ font-size:16px; margin:0 0 4px; }}
  #side .sub {{ font-size:12px; color:#8b95a5; margin-bottom:12px; }}
  .legend-item {{ display:flex; align-items:center; gap:8px; font-size:12px; margin:3px 0; }}
  .swatch {{ width:12px; height:12px; border-radius:3px; flex:none; }}
  #cv {{ flex:1; display:block; cursor:grab; }}
  #tip {{ position:fixed; pointer-events:none; background:#0c0e12; color:#fff;
          border:1px solid #333; padding:6px 9px; border-radius:6px; font-size:12px;
          max-width:320px; display:none; z-index:10; }}
  #hint {{ position:fixed; bottom:10px; left:296px; font-size:11px; color:#5d6675; }}
</style>
</head>
<body>
<div id="wrap">
  <div id="side">
    <h1>{_html.escape(title)}</h1>
    <div class="sub">{len(nodes)} nodes &middot; {len(edges)} edges</div>
    <div id="legend"></div>
  </div>
  <canvas id="cv"></canvas>
</div>
<div id="tip"></div>
<div id="hint">drag nodes &middot; scroll to zoom &middot; drag background to pan</div>
<script>
const DATA = {payload};
const PALETTE = {palette};
const LABELS = {labels_json};
const color = c => PALETTE[((c % PALETTE.length) + PALETTE.length) % PALETTE.length];

const communities = [...new Set(DATA.nodes.map(n => n.community))].sort((a,b)=>a-b);
const legend = document.getElementById('legend');
communities.forEach(c => {{
  const d = document.createElement('div'); d.className='legend-item';
  d.innerHTML = `<span class="swatch" style="background:${{color(c)}}"></span>` +
                `<span>${{LABELS[c] || ('Community '+c)}}</span>`;
  legend.appendChild(d);
}});

const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const tip = document.getElementById('tip');
let W, H;
function resize() {{ W = cv.width = cv.clientWidth; H = cv.height = cv.clientHeight; }}
window.addEventListener('resize', resize);

const nodes = DATA.nodes.map((n,i) => ({{
  ...n,
  x: Math.cos(i) * 250 + (Math.random()-0.5)*60,
  y: Math.sin(i) * 250 + (Math.random()-0.5)*60,
  vx:0, vy:0, r: 4 + Math.sqrt(n.degree) * 2.2
}}));
const idx = {{}}; nodes.forEach((n,i)=> idx[n.id]=i);
const edges = DATA.edges.map(e => ({{ s: idx[e.source], t: idx[e.target],
                                      relation:e.relation, confidence:e.confidence }}))
                        .filter(e => e.s!=null && e.t!=null);

let view = {{ x:0, y:0, k:1 }};
const K = 90;
let alpha = 1.0;

function stepSim() {{
  for (let i=0;i<nodes.length;i++) {{
    const a = nodes[i];
    for (let j=i+1;j<nodes.length;j++) {{
      const b = nodes[j];
      let dx=a.x-b.x, dy=a.y-b.y, d2=dx*dx+dy*dy || 0.01;
      let d=Math.sqrt(d2), f=(K*K)/d2;
      let fx=(dx/d)*f, fy=(dy/d)*f;
      a.vx+=fx; a.vy+=fy; b.vx-=fx; b.vy-=fy;
    }}
  }}
  for (const e of edges) {{
    const a=nodes[e.s], b=nodes[e.t];
    let dx=a.x-b.x, dy=a.y-b.y, d=Math.sqrt(dx*dx+dy*dy)||0.01;
    let f=(d*d)/K, fx=(dx/d)*f, fy=(dy/d)*f;
    a.vx-=fx; a.vy-=fy; b.vx+=fx; b.vy+=fy;
  }}
  for (const n of nodes) {{
    if (n.fixed) {{ n.vx=0; n.vy=0; continue; }}
    n.x += Math.max(-8,Math.min(8,n.vx))*alpha*0.02;
    n.y += Math.max(-8,Math.min(8,n.vy))*alpha*0.02;
    n.vx*=0.85; n.vy*=0.85;
  }}
  alpha *= 0.997; if (alpha<0.03) alpha=0.03;
}}

function toScreen(n) {{ return {{ x:(n.x*view.k)+view.x+W/2, y:(n.y*view.k)+view.y+H/2 }}; }}
function draw() {{
  ctx.clearRect(0,0,W,H);
  ctx.lineWidth=0.6;
  for (const e of edges) {{
    const a=toScreen(nodes[e.s]), b=toScreen(nodes[e.t]);
    ctx.strokeStyle = e.confidence==='INFERRED' ? 'rgba(255,200,80,0.25)'
                    : e.confidence==='AMBIGUOUS' ? 'rgba(255,80,80,0.22)'
                    : 'rgba(140,150,170,0.22)';
    ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
  }}
  for (const n of nodes) {{
    const p=toScreen(n);
    ctx.beginPath(); ctx.arc(p.x,p.y, n.r*view.k, 0, 6.2832);
    ctx.fillStyle=color(n.community); ctx.fill();
    ctx.lineWidth=0.8; ctx.strokeStyle='rgba(0,0,0,0.5)'; ctx.stroke();
    if (n.r*view.k > 7 || view.k > 1.4) {{
      ctx.fillStyle='#cdd4df'; ctx.font=`${{Math.max(9,10*view.k)}}px Segoe UI`;
      ctx.fillText(n.label.slice(0,28), p.x+n.r*view.k+3, p.y+3);
    }}
  }}
}}
function loop() {{ stepSim(); draw(); requestAnimationFrame(loop); }}
resize(); loop();

let drag=null, pan=null;
function pick(mx,my) {{
  for (let i=nodes.length-1;i>=0;i--) {{
    const p=toScreen(nodes[i]); const dx=mx-p.x, dy=my-p.y;
    if (dx*dx+dy*dy <= (nodes[i].r*view.k+3)**2) return i;
  }}
  return -1;
}}
cv.addEventListener('mousedown', ev => {{
  const i=pick(ev.clientX-cv.getBoundingClientRect().left, ev.clientY);
  if (i>=0) {{ drag=i; nodes[i].fixed=true; alpha=0.5; }}
  else pan={{x:ev.clientX, y:ev.clientY, vx:view.x, vy:view.y}};
}});
window.addEventListener('mousemove', ev => {{
  const mx=ev.clientX-cv.getBoundingClientRect().left, my=ev.clientY;
  if (drag!=null) {{
    nodes[drag].x=((mx-view.x-W/2)/view.k); nodes[drag].y=((my-view.y-H/2)/view.k);
  }} else if (pan) {{
    view.x=pan.vx+(ev.clientX-pan.x); view.y=pan.vy+(ev.clientY-pan.y);
  }} else {{
    const i=pick(mx,my);
    if (i>=0) {{ const n=nodes[i];
      tip.style.display='block'; tip.style.left=(ev.clientX+12)+'px'; tip.style.top=(ev.clientY+12)+'px';
      tip.innerHTML='<b>'+n.label+'</b><br>'+(LABELS[n.community]||('Community '+n.community))+
                    ' &middot; '+n.type+' &middot; '+n.degree+' edges';
    }} else tip.style.display='none';
  }}
}});
window.addEventListener('mouseup', () => {{ if (drag!=null) nodes[drag].fixed=false; drag=null; pan=null; }});
cv.addEventListener('wheel', ev => {{
  ev.preventDefault();
  const f = ev.deltaY<0 ? 1.1 : 0.9;
  view.k=Math.max(0.2,Math.min(5,view.k*f));
}}, {{passive:false}});
</script>
</body>
</html>
"""


def main():
    if not GRAPH_JSON.exists():
        raise SystemExit(f"graph.json not found at {GRAPH_JSON}")
    nodes_raw, edges_raw = load_graph()
    nodes, edges = build_payload(nodes_raw, edges_raw)
    labels = {}
    lp = HERE / ".graphify_labels.json"
    if lp.exists():
        labels = {int(k): v for k, v in json.loads(lp.read_text(encoding="utf-8")).items()}
    out = render(nodes, edges, labels)
    OUT_HTML.write_text(out, encoding="utf-8")
    print(f"offline graph.html written: {len(out)} bytes; {len(nodes)} nodes {len(edges)} edges")


if __name__ == "__main__":
    main()
