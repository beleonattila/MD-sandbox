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
from html.parser import HTMLParser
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


#: Tags that never need closing: HTML voids plus the SVG elements these pages use, which are
#: written self-closing. Anything else left open is a real mistake.
VOID = frozenset(
    [
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "source",
        "track",
        "wbr",
        "path",
        "circle",
        "rect",
        "line",
        "g",
        "text",
        "use",
        "animate",
        "animateTransform",
        "animateMotion",
        "stop",
        "marker",
        "polygon",
        "polyline",
        "ellipse",
        "svg",
        "defs",
        "tspan",
        "clipPath",
        "linearGradient",
        "radialGradient",
    ]
)


class _Balance(HTMLParser):
    """Finds mismatched or unclosed tags, which a browser hides by silently repairing them."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, int]] = []
        self.bad: list[str] = []

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag not in VOID:
            self.stack.append((tag, self.getpos()[0]))

    def handle_startendtag(self, tag: str, attrs: object) -> None:
        return

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        if not self.stack:
            self.bad.append(f"line {self.getpos()[0]}: stray </{tag}>")
            return
        top, line = self.stack[-1]
        if top != tag:
            self.bad.append(
                f"line {self.getpos()[0]}: </{tag}> closes <{top}> opened on line {line}"
            )
        else:
            self.stack.pop()


def check_markup(html: str, name: str) -> list[str]:
    """A page with a crossed tag still renders, so nothing catches it but a check like this."""
    parser = _Balance()
    parser.feed(html)
    found = [f"{name}: {b}" for b in parser.bad]
    found += [f"{name}: <{t}> opened on line {ln} is never closed" for t, ln in parser.stack]
    return found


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
    crossed = check_markup(page, out.name)
    problems.extend(bad)
    problems.extend(crossed)
    notes = ""
    if bad:
        notes += f"  [{len(bad)} dead data path(s)]"
    if crossed:
        notes += f"  [{len(crossed)} markup problem(s)]"
    print(f"  {out}  {len(page) // 1024} KB{notes}")
# Internal links, checked once every page is on disk: a link to a page that was renamed or
# never written is as broken as a dead data path, and just as invisible until someone clicks.
written = {path.name for path in OUT.glob("*.html")}
for path in sorted(OUT.glob("*.html")):
    for href in sorted(set(re.findall(r'href="([^"#:]+\.html)[^"]*"', path.read_text()))):
        if href not in written:
            problems.append(f"{path.name}: links to {href}, which does not exist")

for extra in sorted(HERE.glob("branch-*.structures.json")):
    (OUT / extra.name).write_bytes(extra.read_bytes())
    print(f"  {OUT / extra.name}  {extra.stat().st_size // 1024} KB")
print(f"{built} page(s) -> {OUT}")
if problems:
    print("\nPROBLEMS (dead data paths read 'not run yet'; crossed tags are silently repaired):")
    for problem in problems:
        print(f"  {problem}")
    raise SystemExit(1)
