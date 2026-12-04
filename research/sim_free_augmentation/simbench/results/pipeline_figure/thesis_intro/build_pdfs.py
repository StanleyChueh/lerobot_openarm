"""index.html -> intro_{ideal,current,next}.pdf + intro_all.pdf (A4, Chrome headless). Text is taken from index.html unchanged."""
import re, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent; src = (H / "index.html").read_text()
TITLE = ('<div class="ttl"><div class="zh">基於真實影像像素與機器人模型之免模擬器操作示範資料擴增方法</div>'
         '<div class="en">Real Pixels Only: Simulation-Free RGB Demonstration Augmentation for Robot Manipulation</div>'
         '<div class="vn">{ver}</div></div>')
PRINT = ('<style>@page{size:A4;margin:18mm 16mm}body{font-size:12.5pt;line-height:1.75}main{max-width:none;padding:0}'
         'figure{break-inside:avoid}h2,h3{break-after:avoid}.tabs{display:none!important}.ver{display:block!important}'
         '.ttl{text-align:center;margin:0 0 18px;padding-bottom:12px;border-bottom:2px solid #d9dde4}.ttl .zh{font-size:19pt;font-weight:700}'
         '.ttl .en{font-size:12.5pt;color:#5b6475;margin-top:4px}.ttl .vn{display:inline-block;margin-top:8px;font-size:11pt;background:#1d2433;color:#fff;'
         'border-radius:12px;padding:1px 12px}mark.todo{-webkit-print-color-adjust:exact;print-color-adjust:exact}'
         '@media print{.ver{page-break-before:auto}.ver+.ver{page-break-before:always}}</style>')
head, rest = src.split("<main>", 1); body, tail = rest.split("</main>", 1)
secs = {v: re.search(rf'<section class="ver[^"]*" id="{v}">.*?</section>', body, re.S).group(0) for v in ("ideal", "current", "next")}
refs = body[body.index("<h2>參考文獻"):body.index("<h2>圖檔")]
NAME = {"ideal": "理想版（研究目標）", "current": "現況版（目前已有證據）", "next": "下一步版（完成下一階段後）"}
CHROME = "google-chrome"


def page(inner, ver):
    note = '<p class="sub">【待補】為尚未有證據的數字或結論，定稿前必須以實驗結果取代或刪除。</p>'
    return head.replace("</head>", PRINT + "</head>") + "<main>" + TITLE.format(ver=ver) + note + inner + refs + "</main></body></html>"


jobs = {f"intro_{v}": page(secs[v].replace('class="ver"', 'class="ver on"'), NAME[v]) for v in secs}
jobs["intro_all"] = page(body[body.index("<h2>三個版本怎麼選"):body.index('<div class="tabs">')] + "".join(secs.values()), "理想版／現況版／下一步版")
for name, html in jobs.items():
    p = H / f"_{name}.html"; p.write_text(html)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={H / (name + '.pdf')}", p.as_uri()],
                   check=True, stderr=subprocess.DEVNULL); p.unlink()
    print(name + ".pdf")
