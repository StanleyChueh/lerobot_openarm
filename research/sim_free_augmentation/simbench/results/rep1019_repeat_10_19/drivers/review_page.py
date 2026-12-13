# Builds review_all/index.html: every E2E-65 task with gate result, 3 generated clips + 1 real demo clip, and the 6-frame sheet.
# Per-task OK/defect buttons are kept in the browser (localStorage); "Copy my verdicts" gives a text summary to paste back.
import json, html
from pathlib import Path
H = Path(__file__).resolve().parent; A = H / "review"; C = json.loads((A / "clips/clips.json").read_text())
SM = {r["task"]: r for r in json.loads((H / "summary.json").read_text())["rows"]}
G = {t: r["gen"] for t, r in SM.items()}
S = {}
DEV = set()
FLAG = {"click_alarmclock": 8, "grab_roller": 4, "place_can_basket": 9, "place_object_basket": 7}
css = """body{font:14px system-ui;margin:0;color:#222}header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 16px;z-index:9}
section{padding:10px 16px;border-bottom:3px solid #ddd}h2{margin:4px 0;font-size:18px}.v{display:flex;gap:8px;flex-wrap:wrap}.v figure{margin:0}
video{width:min(320px,23vw);border:1px solid #bbb}.real video{border:3px solid #2a7}figcaption{font-size:12px;color:#555}.p{color:#170}.f{color:#b00;font-weight:600}
button{font-size:14px;margin-right:6px;padding:4px 10px}button.on.ok{background:#2a7;color:#fff}button.on.bad{background:#c33;color:#fff}
details img{max-width:100%}textarea{width:100%;height:60px}"""
h = [f"<!doctype html><meta charset=utf-8><title>All tasks: video review</title><style>{css}</style>",
     "<header><b>REP-1019 (release v1.3-rc on source demos 10-19): video review, 49 generated tasks.</b> Videos loop at real speed; the <span style='color:#2a7'>green-framed</span> clip is the real demo. "
     "For each task click <b>OK</b> or <b>Defect</b> (optionally type what you saw), then press "
     "<button onclick=sv()><b>Save my verdicts file</b></button> (goes to your Downloads folder as review_verdicts_rep1019.json, Claude reads it) or <button onclick=cp()>Copy my verdicts</button> to paste. <span id=n></span></header>"]
for t in sorted(C):
    g = G.get(t, {}); s = S.get(t)
    st = (f"<span class=p>automatic gate PASS</span>" if g.get("pass") else f"<span class=f>automatic gate FAIL</span>") + \
         f" · {g.get('eps', '?')}/10 episodes · generation {g.get('wall_s', '?')} s" + (f" · solo rerun {s['wall_s']} s ({'PASS' if s['pass'] else 'FAIL'})" if s else "") + \
         (" · <i>(you saw this task on the earlier pages)</i>" if t in DEV else "") + \
         (f" · <span class=f>setup check FAIL: {html.escape('; '.join(SM[t]['setup']['quality_fail']))}</span><br><b>Flagged demo = source episode {FLAG[t]}; none of the episodes below came from it. Showing every delivered episode.</b>" if t in FLAG else "")
    vids = "".join(f"<figure class={'real' if c.get('real') else ''}><video src='clips/{c['file']}' muted loop autoplay playsinline preload=metadata></video>"
                   f"<figcaption>{html.escape(c['ep'])}{(' · from demo ' + str(c['src'])) if 'src' in c else ''} · {c['sec']} s</figcaption></figure>" for c in C[t])
    if not C[t]: vids = "<p class=f>No exported episodes to show: generation failed (pre-registered limitation: articulated door).</p>"
    sheet = f"<details><summary>all delivered episodes: 6 frames each</summary><img loading=lazy src='../sheets/{t}.jpg'></details>" if (H / f"sheets/{t}.jpg").exists() else ""
    h.append(f"<section id='{t}'><h2>{t}</h2><div>{st}</div><div class=v>{vids}</div>"
             f"<div><button class=ok data-t='{t}' data-v=OK>OK</button><button class=bad data-t='{t}' data-v=DEFECT>Defect</button>"
             f"<input data-n='{t}' placeholder='what did you see? (optional)' size=60></div>{sheet}</section>")
h.append("""<script>
const K='rev_rep1019_v1', st=JSON.parse(localStorage.getItem(K)||'{}');
function draw(){document.querySelectorAll('button[data-t]').forEach(b=>b.classList.toggle('on',(st[b.dataset.t]||{}).v===b.dataset.v));
 document.querySelectorAll('input[data-n]').forEach(i=>i.value=(st[i.dataset.n]||{}).n||'');
 const n=Object.values(st).filter(x=>x.v).length; document.getElementById('n').textContent=n+' / """ + str(len(C)) + """ tasks judged';}
document.addEventListener('click',e=>{const b=e.target.closest('button[data-t]'); if(!b)return; st[b.dataset.t]=Object.assign(st[b.dataset.t]||{},{v:b.dataset.v}); localStorage.setItem(K,JSON.stringify(st)); draw();});
document.addEventListener('input',e=>{const i=e.target.closest('input[data-n]'); if(!i)return; st[i.dataset.n]=Object.assign(st[i.dataset.n]||{},{n:i.value}); localStorage.setItem(K,JSON.stringify(st));});
function sv(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({saved:new Date().toISOString(),verdicts:st},null,1)],{type:'application/json'}));a.download='review_verdicts_rep1019.json';a.click();}
function cp(){const t=Object.entries(st).filter(([k,x])=>x.v||x.n).map(([k,x])=>k+': '+(x.v||'?')+(x.n?' - '+x.n:'')).join('\\n');
 navigator.clipboard.writeText(t).then(()=>alert('Copied '+t.split('\\n').length+' lines'),()=>prompt('Copy this:',t));}
// play only what is on screen (49 tasks x 4 videos)
const io=new IntersectionObserver(es=>es.forEach(e=>e.isIntersecting?e.target.play().catch(()=>{}):e.target.pause()),{rootMargin:'200px'});
document.querySelectorAll('video').forEach(v=>{v.removeAttribute('autoplay');io.observe(v);});
draw();
</script>""")
(A / "index.html").write_text("\n".join(h)); print(len(C), "tasks")
