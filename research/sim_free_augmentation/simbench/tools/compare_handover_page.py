"""Write results/compare_r04_r17/index.html from compare.json (run compare_handover_r04_r17.py first)."""
import json
from pathlib import Path
import sys
O = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results/compare_r04_r17"; d = json.loads((O / "compare.json").read_text())
slim = {n: {"ep": [[r["source"], r["shift_cm"], r["ghost_px"], r["artifact_px"], r["area_ratio"], r["family"]] for r in d[n]["episodes"]],
            **{k: d[n][k] for k in ("camera_err_px_median_max", "swept_certificate", "texture_bank", "families", "per_source", "shift_cm", "cells_3cm", "nn_spacing_cm", "ghost_px", "artifact_px", "area_ratio")}} for n in ("R04", "R17")}
slim["dims"] = d["object_dims_cm"]
A, B = d["R04"], d["R17"]
html = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Handover Dataset R04 vs R17</title>
<style>
:root{--bg:#f6f5f1;--fg:#1d2024;--mute:#5f6670;--line:#dcd8cd;--card:#fff;--soft:#efede6;--a:#c4473a;--b:#3b5fa8;--ok:#2e8b6e;--warn:#c98f1f}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#131518;--fg:#e8e6e1;--mute:#9aa1aa;--line:#30343a;--card:#1b1e22;--soft:#22262b;--a:#e2685a;--b:#86a2e3;--ok:#4fb895;--warn:#e4b04e;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#131518;--fg:#e8e6e1;--mute:#9aa1aa;--line:#30343a;--card:#1b1e22;--soft:#22262b;--a:#e2685a;--b:#86a2e3;--ok:#4fb895;--warn:#e4b04e;color-scheme:dark}
*{box-sizing:border-box}body{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;padding-block:28px 70px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
main{max-width:1150px;margin:0 auto;display:flex;flex-direction:column;gap:28px}h1{font-size:27px;margin:0;text-wrap:balance}h2{font-size:20px;margin:0 0 6px}h3{font-size:15px;margin:0}p{margin:0}
.mute{color:var(--mute)}.sm{font-size:13px}code{font-size:12.5px;background:var(--soft);padding:1px 4px;border-radius:4px;overflow-wrap:anywhere}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;display:flex;flex-direction:column;gap:10px;min-width:0}
.grid2{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(100%,470px),1fr))}
img,video{max-width:100%;border-radius:6px;border:1px solid var(--line);display:block}video{width:100%;background:#000}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute)}.better{color:var(--ok);font-weight:700}.worse{color:var(--a);font-weight:700}.same{color:var(--mute)}
.ka{color:var(--a);font-weight:700}.kb{color:var(--b);font-weight:700}svg text{fill:var(--fg)}
.verdict{border-left:4px solid var(--ok);padding:6px 12px;background:var(--card);border-radius:0 8px 8px 0}
.tabs{display:flex;gap:6px;flex-wrap:wrap}.tabs button{font:inherit;font-size:13px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:99px;padding:4px 12px;cursor:pointer}
.tabs button[aria-pressed="true"]{background:var(--fg);color:var(--bg)}
</style></head><body><main>
<header style="display:flex;flex-direction:column;gap:10px">
<p class="mute sm">RoboTwin handover_block · 10 source demos (byte-identical) + 100 synthetic each · 2026-12-02</p>
<h1>Old vs new synthetic handover data: <span class="ka">R04</span> vs <span class="kb">R17</span></h1>
<p class="sm"><span class="ka">R04</span> = <a href="https://huggingface.co/datasets/ethanCSL/robotwin_handover_block_lerobot_source_and_sim_aug_10">ethanCSL/robotwin_handover_block_lerobot_source_and_sim_aug_10</a> (v3.0 <code>1436e39</code>, the set your earlier models used) ·
<span class="kb">R17</span> = <a href="https://huggingface.co/datasets/ethanCSL/robotwin_handover_block_lerobot_source_and_sim_aug_10_r17">…_source_and_sim_aug_10_r17</a> (v3.0 <code>b7f6059</code>, pushed today). Same source demos, same N = 100 even-spread rule.</p>
<div class="verdict"><b>Verdict.</b> R17 is much more faithful: camera 35 → 1.0 px, object box ~3× too long → within ~0.5 cm, and frame-0 render artifacts (holes, smears) gone (median 6,206 → 0 px).
It also certifies every trajectory against collisions. Trade-offs: moves are smaller (median shift 7.0 → 5.0 cm) and the area covered is slightly tighter;
the faint pink ghost at the old block place is a little more frequent (it was often hidden by R04's larger artifacts); no hand-over location/timing variations.</div>
</header>

<section class="card"><h2>Side by side (head camera)</h2>
<div class="tabs" role="group" aria-label="pair"><button data-s="1" aria-pressed="true">source demo 1</button><button data-s="4" aria-pressed="false">source demo 4</button><button data-s="8" aria-pressed="false">source demo 8</button></div>
<video id="vid" src="cmp_source1.mp4" controls loop muted playsinline preload="metadata"></video>
<p class="sm mute">Left: real source demo. Middle: R04 episode. Right: R17 episode from the same demo with the closest target. Watch the arm around the block before the grasp (R04 holes), and the table where the block used to be.</p>
<img id="sheet" src="sheet_source1.jpg" alt="frames at 0, 30 and 60 percent: source, R04, R17">
</section>

<section><h2>Numbers</h2><div class="tw"><table><thead><tr><th>measure</th><th class="ka">R04</th><th class="kb">R17</th><th></th></tr></thead><tbody id="mt"></tbody></table></div>
<p class="sm mute" style="margin-top:6px">Image measures use frame 0 of each episode (block already moved, arm still at its source pose) against frame 0 of its source demo.
<b>Artifacts</b>: pixels differing by &gt; 40 from the source away from both block places. <b>Ghost</b>: faint red pixels left at the old block place. <b>Block size</b>: synthetic / source red-block pixel area.</p></section>

<section class="grid2">
<div class="card"><h3>Where the block was moved to (dots on the recorded head camera)</h3><img src="dots_on_camera.jpg" alt="target positions: R04 red, R17 blue, source stars">
<p class="sm"><span class="ka">●</span> R04 &nbsp; <span class="kb">●</span> R17 &nbsp; ✱ source positions (R17 estimate). R04 reaches farther forward (right), R17 covers the area round the sources more evenly. R04 dots are where <i>R04</i> believed the block went; its own source estimates were off by 0.7–8 cm (table below).</p></div>
<div class="card"><h3>Shift from the source demo</h3><div id="hist"></div><h3>Episodes per source demo</h3><div id="persrc"></div></div>
</section>

<section class="grid2">
<div class="card"><h3>Render artifacts per episode (frame 0, log scale)</h3><div id="art"></div><p class="sm">94/100 R04 episodes have &gt; 200 artifact pixels; R17 2/100.</p></div>
<div class="card"><h3>Ghost at the old block place (frame 0)</h3><div id="gh"></div><p class="sm">R17's tight box leaves the block's soft shadow/edge as a faint pink patch more often (94 vs 67 episodes &gt; 50 px), but R04's worst cases are larger (p90 1,166 vs 703 px).</p></div>
</section>

<section class="card"><h3>Object box used for each source demo (long side of footprint, cm; truth 6 × 6 × 20)</h3><div id="dims" style="max-width:660px"></div>
<p class="sm mute">Pre-R17 proxy = the box the old reconstruction built (measured in the R17 baseline run); R17 = v3.8 fit. Box centre error: proxy 0.7–8.0 cm, fit 0.06–1.6 cm. A box ~3× too long is what made R04 erase and repaint large areas around the block and gripper.</p></section>

<section class="card"><h2>What this means for your training run</h2>
<ul class="sm" style="margin:0;padding-left:18px;display:flex;flex-direction:column;gap:6px">
<li>If R17 + source beats R04 + source, image fidelity is the likely cause (same size, same sources, same rule); but R17 also has smaller moves and no hand-over location/timing episodes, so a gain on far placements is less likely and a loss there would be expected.</li>
<li>Both sets copy the source wrist views; both have AV1 source vs H.264 synthetic videos. Neither difference changed.</li>
<li><b>Correction:</b> the R17 card says the R16 texture bank was used; it was not (<code>robot_texture</code> off in this run). I will fix the card text only with your OK.</li>
</ul></section>
<p class="sm mute">Data: <code>simbench/results/compare_r04_r17/compare.json</code> from <code>tools/compare_handover_r04_r17.py</code> (CPU, local copies of both Hub versions).</p>
</main>
<script>
const D=__DATA__;const $=s=>document.querySelector(s);const C=v=>`var(--${v})`;
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tabs button').forEach(x=>x.setAttribute('aria-pressed',x===b));$('#vid').src=`cmp_source${b.dataset.s}.mp4`;$('#sheet').src=`sheet_source${b.dataset.s}.jpg`});
const A=D.R04,B=D.R17;
const rows=[['camera error vs recorded (median / max px)',A.camera_err_px_median_max.join(' / '),B.camera_err_px_median_max.join(' / '),'better'],
['object box','proxy, ~3× too long','fitted, within ~0.5 cm','better'],
['swept collision certificate',A.swept_certificate?'yes':'no',B.swept_certificate?'yes':'no','better'],
['texture bank',A.texture_bank?'yes':'no',B.texture_bank?'yes':'no','same'],
['render artifacts, frame 0 (median / p90 px)',`${A.artifact_px.median} / ${Math.round(A.artifact_px.p90)}`,`${B.artifact_px.median} / ${Math.round(B.artifact_px.p90)}`,'better'],
['ghost at old place (median / p90 px)',`${A.ghost_px.median} / ${Math.round(A.ghost_px.p90)}`,`${B.ghost_px.median} / ${Math.round(B.ghost_px.p90)}`,'mixed'],
['block apparent size vs source (median, p10–p90)',`${A.area_ratio.median} (${A.area_ratio.p10}–${A.area_ratio.p90})`,`${B.area_ratio.median} (${B.area_ratio.p10}–${B.area_ratio.p90})`,'better'],
['shift (median / p90 / max cm)',`${A.shift_cm.median} / ${A.shift_cm.p90} / ${A.shift_cm.max}`,`${B.shift_cm.median} / ${B.shift_cm.p90} / ${B.shift_cm.max}`,'worse'],
['3 cm cells covered',A.cells_3cm,B.cells_3cm,'same'],
['nearest-neighbour spacing (median cm, CV; 0 = targets reused)',`${A.nn_spacing_cm.median}, ${A.nn_spacing_cm.cv}`,`${B.nn_spacing_cm.median}, ${B.nn_spacing_cm.cv}`,'better'],
['families',Object.entries(A.families).map(([k,v])=>`${k} ${v}`).join(', '),Object.entries(B.families).map(([k,v])=>`${k} ${v}`).join(', '),'worse']];
$('#mt').innerHTML=rows.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td><td class="${r[3]==='mixed'?'same':r[3]}">${{better:'R17 better',worse:'R04 more',same:'same',mixed:'mixed'}[r[3]]}</td></tr>`).join('');
function hist(){const bins=[0,2,4,6,8,10,12.5],W=460,H=150,bw=(W-40)/(bins.length-1);let s=`<svg viewBox="0 0 ${W} ${H+24}" width="100%">`;
 const cnt=E=>bins.slice(0,-1).map((b,i)=>E.filter(e=>e[1]>=b&&e[1]<bins[i+1]).length);const a=cnt(A.ep),b=cnt(B.ep),mx=Math.max(...a,...b);
 a.forEach((v,i)=>{const x=30+i*bw,ha=H*v/mx,hb=H*b[i]/mx;s+=`<rect x="${x+2}" y="${H-ha}" width="${bw/2-3}" height="${ha}" fill="${C('a')}"><title>R04 ${v}</title></rect><rect x="${x+bw/2}" y="${H-hb}" width="${bw/2-3}" height="${hb}" fill="${C('b')}"><title>R17 ${b[i]}</title></rect><text x="${x}" y="${H+16}" font-size="11">${bins[i]}</text>`});
 return s+`<text x="${30+(bins.length-1)*bw-12}" y="${H+16}" font-size="11">cm</text></svg>`}
$('#hist').innerHTML=hist();
(function(){const W=460,H=110,bw=(W-30)/10;let s=`<svg viewBox="0 0 ${W} ${H+20}" width="100%">`;for(let i=0;i<10;i++){const a=A.per_source[i]||0,b=B.per_source[i]||0,x=25+i*bw;
 s+=`<rect x="${x}" y="${H-6*a}" width="${bw/2-2}" height="${6*a}" fill="${C('a')}"><title>R04 ${a}</title></rect><rect x="${x+bw/2}" y="${H-6*b}" width="${bw/2-2}" height="${6*b}" fill="${C('b')}"><title>R17 ${b}</title></rect><text x="${x+bw/4}" y="${H+15}" font-size="11">${i}</text>`}
 $('#persrc').innerHTML=s+'</svg>'})();
function strip(el,idx,log){const W=460,H=110;let s=`<svg viewBox="0 0 ${W} ${H}" width="100%">`;const f=v=>log?(v<=0?0:Math.log10(v+1)/Math.log10(30001)):Math.min(v,3000)/3000;
 const ticks=log?[0,10,100,1000,10000]:[0,1000,2000,3000];ticks.forEach(t=>{const x=60+(W-80)*f(t);s+=`<line x1="${x}" x2="${x}" y1="6" y2="${H-22}" stroke="${C('line')}"/><text x="${x-8}" y="${H-6}" font-size="10">${t>=1000?t/1000+'k':t}</text>`});
 [['R04',A,'a',22],['R17',B,'b',58]].forEach(([n,S,c,y])=>{s+=`<text x="0" y="${y+4}" font-size="12">${n}</text>`;S.ep.forEach((e,i)=>{s+=`<circle cx="${60+(W-80)*f(e[idx])}" cy="${y+((i*7)%15)-7}" r="3" fill="${C(c)}" opacity=".7"/>`})});
 $(el).innerHTML=s+'</svg>'}
strip('#art',3,true);strip('#gh',2,false);
(function(){const E=Object.entries(D.dims),W=560,H=150,bw=(W-40)/E.length,sc=H/28;let s=`<svg viewBox="0 0 ${W} ${H+22}" width="100%">`;
 const y6=H-6*sc;s+=`<line x1="30" x2="${W}" y1="${y6}" y2="${y6}" stroke="${C('ok')}" stroke-dasharray="4 3"/><text x="34" y="${y6-4}" font-size="11">truth 6 cm</text>`;
 E.forEach(([e,v],i)=>{const x=34+i*bw,p=Math.max(...v.proxy.slice(0,2)),q=Math.max(...v.fit.slice(0,2));
 s+=`<rect x="${x}" y="${H-p*sc}" width="${bw/2-3}" height="${p*sc}" fill="${C('a')}"><title>proxy ${v.proxy.join('×')} cm, centre err ${v.proxy_centre_err_cm}</title></rect><rect x="${x+bw/2}" y="${H-q*sc}" width="${bw/2-3}" height="${q*sc}" fill="${C('b')}"><title>fit ${v.fit.join('×')} cm, centre err ${v.fit_centre_err_cm}</title></rect><text x="${x+bw/4}" y="${H+15}" font-size="11">${e}</text>`});
 $('#dims').innerHTML=s+'</svg><p class="sm"><span class="ka">■</span> pre-R17 proxy (used by R04) &nbsp; <span class="kb">■</span> R17 fit &nbsp; x-axis: source demo</p>'})();
</script></body></html>"""
(O / "index.html").write_text(html.replace("__DATA__", json.dumps(slim)))
print("wrote", O / "index.html")
