"""Build the teaching pages: wrap each body with the shared head, style, script and live data.

    python scripts/primer/build.py reports/primer

One page per body file in this directory:

* ``overview.body.html``   - the whole project
* ``branch-<x>.body.html`` - one per branch
* ``level-<x>-l<n>.body.html`` - one per level within a branch

Every page gets ``window.MDBENCH``, the live numbers from :mod:`level_data`, so a figure on a
page comes from ``results/*.parquet`` and never from the text. Elements carrying ``data-md``
are filled from it at load; see ``common.js``.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from level_data import collect

HERE = Path(__file__).parent
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/primer")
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


def accent(name: str) -> str:
    """The branch letter a page is coloured by; the overview uses branch A's blue."""
    if name.startswith("branch-"):
        return name.split("-")[1].split(".")[0].upper()
    if name.startswith("level-"):
        return name.split("-")[1].upper()
    return "A"


live = collect()
problems: list[str] = []
data = json.dumps(live, sort_keys=True, separators=(",", ":"))


def check_paths(html: str, name: str) -> list[str]:
    """Every data-md path on a page must resolve, or the page silently says "not run yet"."""
    missing = []
    for path in re.findall(r'data-md="([^"]+)"', html):
        node: object = live
        for key in path.split("."):
            node = node.get(key) if isinstance(node, dict) else None
            if node is None:
                break
        if node is None:
            missing.append(f"{name}: {path}")
    return missing


built = 0
for body in sorted(HERE.glob("*.body.html")):
    text = body.read_text()
    title, rest = text.split("\n", 1)  # first line: the <title> tag
    letter = accent(body.name)
    page = (
        f'{title}\n<meta name="claude:viewport-fit-sides" content="cover">\n{FONTS}'
        f"<style>\n{css}\n:root{{--br:var(--{letter});--brt:var(--{letter}tint)}}\n</style>\n"
        f"<script>window.onLevel={{}};window.MDBENCH={data}</script>\n{rest}\n"
        f"<script>\n{js}\n</script>\n"
    )
    out = OUT / body.name.replace(".body", "")
    out.write_text(page)
    built += 1
    bad = check_paths(page, out.name)
    problems.extend(bad)
    print(f"  {out}  {len(page) // 1024} KB" + (f"  [{len(bad)} dead data path(s)]" if bad else ""))
for extra in sorted(HERE.glob("branch-*.structures.json")):
    (OUT / extra.name).write_bytes(extra.read_bytes())
    print(f"  {OUT / extra.name}  {extra.stat().st_size // 1024} KB")
print(f"{built} page(s) -> {OUT}")
if problems:
    print("\nDEAD DATA PATHS (the page will read 'not run yet' where a number was meant):")
    for problem in problems:
        print(f"  {problem}")
    raise SystemExit(1)
