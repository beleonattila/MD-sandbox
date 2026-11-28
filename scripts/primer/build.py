"""Build the branch primer pages: wrap each branch body with the shared head, style and script.

python scripts/primer/build.py reports/primer
"""

import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
css = (HERE / "common.css").read_text()
js = (HERE / "common.js").read_text()
FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700'
    "&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400"
    '&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">\n'
)
for body in sorted(HERE.glob("branch-*.body.html")):
    text = body.read_text()
    title, rest = text.split("\n", 1)  # first line: the <title> tag
    letter = body.name.split("-")[1].split(".")[0].upper()
    page = (
        f'{title}\n<meta name="claude:viewport-fit-sides" content="cover">\n{FONTS}'
        f"<style>\n{css}\n:root{{--br:var(--{letter});--brt:var(--{letter}tint)}}\n</style>\n"
        f"<script>window.onLevel={{}}</script>\n{rest}\n<script>\n{js}\n</script>\n"
    )
    out = OUT / body.name.replace(".body", "")
    out.write_text(page)
    print(out, len(page) // 1024, "KB")
# Data files that pages fetch beside them (published as artifact supporting files)
for data in sorted(HERE.glob("branch-*.structures.json")):
    (OUT / data.name).write_bytes(data.read_bytes())
    print(OUT / data.name, data.stat().st_size // 1024, "KB")
