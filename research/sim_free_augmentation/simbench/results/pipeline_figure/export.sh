#!/bin/sh
# paper_pipeline.svg -> .pdf (7.2 in wide, vector text, embedded JPEG thumbnails) and .png (600 dpi); needs google-chrome
cd "$(dirname "$0")"; T=$(mktemp -d)
printf '<html><head><style>@page{size:7.2in 3.321in;margin:0}html,body{margin:0}img{width:7.2in;display:block}</style></head><body><img src="%s"></body></html>' "file://$PWD/paper_pipeline.svg" > $T/p.html
google-chrome --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf=$PWD/paper_pipeline.pdf file://$T/p.html 2>/dev/null
sed 's/width=.7.2in. height=.[0-9.]*in./width="1420" height="655"/' paper_pipeline.svg > $T/big.svg
google-chrome --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=3.04 --screenshot=$PWD/paper_pipeline.png --window-size=1420,655 file://$T/big.svg 2>/dev/null
google-chrome --headless=new --disable-gpu --hide-scrollbars --screenshot=$PWD/talk_pipeline.png --window-size=1600,900 file://$PWD/talk_pipeline.svg 2>/dev/null
rm -r $T; ls -la paper_pipeline.* talk_pipeline.*
