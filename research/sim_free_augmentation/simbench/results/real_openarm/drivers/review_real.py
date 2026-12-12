"""Review page for the OpenArm real tasks: every delivered synthetic episode next to the real source demo it was made from
(body camera, real speed, H.264). Usage: review_real.py TASK [...] -> review/index.html, review/clips/*.mp4"""
import glob, html, json, subprocess, sys
from pathlib import Path
import pandas as pd

H = Path(__file__).resolve().parent; R = H / "gen/run"; O = H / "review"; C = O / "clips"; C.mkdir(parents=True, exist_ok=True)
K = "observation.images.body_cam"


def cut(src, a, b, out):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(src), "-an", "-c:v", "libx264",
                    "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)


def vpath(root, e):
    k = f"videos/{K}/"
    return (root / f"videos/{K}/chunk-{int(e[k + 'chunk_index']):03d}/file-{int(e[k + 'file_index']):03d}.mp4",
            float(e[k + "from_timestamp"]), float(e[k + "to_timestamp"]))


cards = {}
for t in sys.argv[1:]:
    cards[t] = []
    for ex in sorted((R / t).glob("*_export")):
        ds = ex / "dataset"; pq = sorted(glob.glob(str(ds / "meta/episodes/*/*.parquet")))
        if not pq:
            continue
        m = pd.concat([pd.read_parquet(p) for p in pq]); pv = json.loads((ds / "meta/sfa_provenance.json").read_text())
        prov = {p["export_episode_index"]: p for p in pv["episodes"]}; root = Path(pv["config"]["source"]["root"])
        sm = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))])
        g = ex.name[:-7]
        for _, r in m.iterrows():
            p = prov[int(r.episode_index)]; se = sm[sm.episode_index == p["source_real_episode"]].iloc[0]
            v, a, b = vpath(ds, r); f = f"{t}_{g}{int(r.episode_index)}.mp4"; cut(v, a, b, C / f)
            vs, as_, bs = vpath(root, se); fs = f"{t}_src{p['source_real_episode']}.mp4"
            if not (C / fs).exists():
                cut(vs, as_, bs, C / fs)
            cards[t].append({"ep": f"{g}{int(r.episode_index)}", "gen": f, "src": fs, "src_ep": int(p["source_real_episode"]),
                             "sec": round(b - a, 1), "src_sec": round(bs - as_, 1), "key": p.get("candidate_key", p.get("key", ""))})
    print(t, len(cards[t]), flush=True)
(O / "clips.json").write_text(json.dumps(cards, indent=1))
blocks = []
for t, cs in cards.items():
    rows = "".join(f'''<div class="pair"><div><video src="clips/{c['gen']}" muted loop controls playsinline preload="metadata"></video>
<div class="h">Generated {html.escape(c['ep'])} · {c['sec']} s</div></div>
<div class="real"><video src="clips/{c['src']}" muted loop controls playsinline preload="metadata"></video><div class="h">Real demo {c['src_ep']} (its source) · {c['src_sec']} s</div></div>
<div class="b" data-k="{t}:{html.escape(c['ep'])}"><button onclick="v(this,'OK')">OK</button><button onclick="v(this,'DEFECT')">Defect</button>
<input placeholder="what is wrong (optional)" oninput="n(this)"></div></div>''' for c in cs)
    blocks.append(f"<h2>{t}: {len(cs)} generated episodes</h2>{rows}")
page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>OpenArm real tasks review</title><style>
body{{font:14px system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}.pair{{display:grid;grid-template-columns:1fr 1fr 220px;gap:10px;align-items:start;
background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px;margin:8px 0}}.real video{{outline:3px solid #2a8a3a}}video{{width:100%;border-radius:4px}}
.h{{font-weight:600;margin:4px 0}}.b button{{margin:2px;padding:5px 12px}}.b input{{width:100%;margin-top:6px;box-sizing:border-box}}button.on{{background:#333;color:#fff}}
#out{{width:100%;height:110px}}</style></head><body>
<h1>OpenArm real tasks: generated (left) vs real source demo (right, green)</h1>
<p>Body camera, real speed. Mark each generated episode; note anything that looks wrong (object, arm, table height, shadows, leftovers).
Then press <b>Copy my verdicts</b> and paste the text in chat.</p>
<p><button onclick="cp()">Copy my verdicts</button></p><textarea id="out" readonly></textarea>
{"".join(blocks)}
<script>
const K='rev_real_v1';let st=JSON.parse(localStorage.getItem(K)||'{{}}');
function sv(){{localStorage.setItem(K,JSON.stringify(st));out.value=Object.entries(st).map(([k,x])=>k+': '+(x.v||'?')+(x.n?' - '+x.n:'')).join('\\n')}}
function v(b,val){{const k=b.parentNode.dataset.k;st[k]={{...(st[k]||{{}}),v:val}};b.parentNode.querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));sv()}}
function n(i){{const k=i.parentNode.dataset.k;st[k]={{...(st[k]||{{}}),n:i.value}};sv()}}
function cp(){{sv();out.select();navigator.clipboard&&navigator.clipboard.writeText(out.value)}}
document.querySelectorAll('.b').forEach(d=>{{const x=st[d.dataset.k];if(!x)return;if(x.n)d.querySelector('input').value=x.n;d.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.textContent.toUpperCase()===x.v))}});sv();
const io=new IntersectionObserver(es=>es.forEach(e=>e.isIntersecting?e.target.play().catch(()=>{{}}):e.target.pause()));document.querySelectorAll('video').forEach(x=>io.observe(x));
</script></body></html>'''
(O / "index.html").write_text(page); print("review/index.html")
