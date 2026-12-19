"""Build the printable deliverables: Markdown -> HTML -> PDF via headless Chrome.

Outputs:
    docs/DESIGN.pdf
    docs/BUSINESS_PLAN.pdf
    docs/PairSense_Bonus_Package.pdf   (cover + design + business + costs + runbook)

Images referenced with relative paths are embedded as data URIs, so the PDF is
self-contained and the HTML can be archived next to the evidence.

Usage:
    python scripts/build_docs.py
    python scripts/build_docs.py --only DESIGN
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

CSS = r"""
@page { size: A4; margin: 16mm 15mm 17mm 15mm; }
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 10.4pt; line-height: 1.46; color: #1d2733;
  max-width: 100%; margin: 0;
}
h1 { font-size: 21pt; margin: 0 0 10pt; color: #14315c; letter-spacing: -0.2pt; }
h2 { font-size: 14.5pt; margin: 20pt 0 7pt; color: #14315c; border-bottom: 1.5pt solid #dbe4f0; padding-bottom: 3pt; page-break-after: avoid; }
h3 { font-size: 11.8pt; margin: 14pt 0 5pt; color: #24456f; page-break-after: avoid; }
p, ul, ol { margin: 0 0 7pt; }
li { margin: 2pt 0; }
a { color: #2f6feb; text-decoration: none; }
hr { border: none; border-top: 1pt solid #dbe4f0; margin: 14pt 0; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; border-left: 3pt solid #2f6feb; background: #f4f8ff; color: #33465f; }
code { font-family: "Cascadia Mono", Consolas, monospace; font-size: 8.9pt; background: #f1f4f8; padding: 1pt 3pt; border-radius: 2pt; }
pre { background: #0f1b2d; color: #e8eef7; padding: 8pt 10pt; border-radius: 4pt; overflow: auto; page-break-inside: avoid; }
pre code { background: transparent; color: inherit; padding: 0; font-size: 8.4pt; line-height: 1.35; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 12pt; font-size: 8.6pt; page-break-inside: auto; }
th { background: #eef3fa; color: #14315c; font-weight: 600; text-align: left; }
th, td { border: 0.6pt solid #c9d5e6; padding: 3.6pt 5pt; vertical-align: top; }
tr { page-break-inside: avoid; }
img { max-width: 100%; height: auto; display: block; margin: 8pt auto 4pt; page-break-inside: avoid; }
figure { margin: 8pt 0; page-break-inside: avoid; }
strong { color: #12253f; }
.doc-break { page-break-before: always; }
.cover { height: 250mm; display: flex; flex-direction: column; justify-content: center; text-align: left; page-break-after: always; }
.cover .kicker { color: #2f6feb; font-weight: 700; letter-spacing: 1.6pt; font-size: 9.5pt; text-transform: uppercase; }
.cover h1 { font-size: 34pt; line-height: 1.1; margin: 10pt 0 12pt; }
.cover .sub { font-size: 14pt; color: #33465f; margin-bottom: 22pt; }
.cover .meta { font-size: 10pt; color: #5b6675; border-top: 1pt solid #dbe4f0; padding-top: 10pt; }
.cover .meta b { color: #1d2733; }

/* Compact variant for the 1-2 page business plan. */
.compact { font-size: 9.9pt; line-height: 1.4; }
.compact h1 { font-size: 19pt; margin-bottom: 7pt; }
.compact h2 { font-size: 13pt; margin: 14pt 0 5pt; }
.compact p, .compact ul, .compact ol { margin-bottom: 5pt; }
.compact li { margin: 1pt 0; }
.compact table { font-size: 8.2pt; margin: 6pt 0 9pt; }
.compact th, .compact td { padding: 2.8pt 4.4pt; }
"""


def embed_images(html: str, base_dir: Path) -> str:
    def replace(match: re.Match[str]) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        path = (base_dir / src).resolve()
        if not path.exists():
            print(f"warning: missing image {path}", file=sys.stderr)
            return match.group(0)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:{mime};base64,{encoded}"'

    return re.sub(r'src="([^"]+)"', replace, html)


def render(markdown_path: Path) -> str:
    text = markdown_path.read_text(encoding="utf-8")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list", "md_in_html"],
    )
    body = embed_images(body, markdown_path.parent)
    title = markdown_path.stem.replace("_", " ").title()
    body_class = ' class="compact"' if markdown_path.stem == "BUSINESS_PLAN" else ""
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>{title}</title><style>{CSS}</style></head><body{body_class}>{body}</body></html>"""


def cover() -> str:
    return """
<div class="cover">
  <div class="kicker">SemEval-2027 Task 2 &middot; DiCo-NLI &middot; Track 1</div>
  <h1>PairSense Grounding API<br>Cloud Deployment &amp; Startup Package</h1>
  <div class="sub">Directional claim verification for RAG and AI observability</div>
  <div class="meta">
    <p><b>System design</b> &middot; architecture, resilience, load test, failure drill, cost model<br>
    <b>Business plan</b> &middot; product, market, pricing, milestones, ask<br>
    <b>Runbook</b> &middot; deploy, verify, rollback, teardown</p>
    <p>Selected research primary: <code>ens_nli_dir_llm</code> &middot; dev weighted F1 <b>0.8837</b>
    &middot; SoftCons <b>0.9314</b> &middot; HardCons <b>0.9061</b> &middot; symmetric_neg<br>
    Deployed demo: lex-stage1 DeBERTa (CPU) &rarr; TF-IDF &rarr; heuristic &middot; FastAPI + micro-batching + fallback ladder</p>
    <p style="margin-top:26pt">Bonus deployment package &middot; December 2026</p>
  </div>
</div>
"""


def find_browser() -> Path:
    candidates = [
        # Windows
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        # Linux
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/google-chrome-stable"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
        Path("/snap/bin/chromium"),
        # macOS
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for executable in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "msedge"):
        resolved = shutil.which(executable)
        if resolved:
            return Path(resolved)
    raise SystemExit("Chrome, Chromium or Edge not found; install one or pass --browser")


def to_pdf(browser: Path, html_path: Path, pdf_path: Path) -> None:
    html_path.write_text(html_path.read_text(encoding="utf-8"), encoding="utf-8")
    command = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-first-run",
        "--disable-extensions",
        "--no-pdf-header-footer",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={pdf_path}",
        "--virtual-time-budget=15000",
        html_path.resolve().as_uri(),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if not pdf_path.exists() or pdf_path.stat().st_size < 5_000:
        raise SystemExit(f"PDF generation failed ({result.returncode}):\n{result.stderr[-2000:]}")
    print(f"wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KiB)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="DESIGN, BUSINESS_PLAN or PACKAGE")
    parser.add_argument("--browser", default="")
    args = parser.parse_args()
    browser = Path(args.browser) if args.browser else find_browser()
    only = {part.strip().upper() for part in args.only.split(",") if part.strip()}

    jobs = {
        "DESIGN": (DOCS / "DESIGN.md", DOCS / "DESIGN.pdf"),
        "BUSINESS_PLAN": (DOCS / "BUSINESS_PLAN.md", DOCS / "BUSINESS_PLAN.pdf"),
    }
    for name, (markdown_path, pdf_path) in jobs.items():
        if only and name not in only:
            continue
        html = render(markdown_path)
        html_path = DOCS / f"{markdown_path.stem}.html"
        html_path.write_text(html, encoding="utf-8")
        to_pdf(browser, html_path, pdf_path)

    if not only or "PACKAGE" in only:
        names = ("DESIGN.md", "BUSINESS_PLAN.md", "COSTS.md", "RUNBOOK.md")
        parts = [render(DOCS / name) for name in names]
        bodies = []
        for index, (name, html) in enumerate(zip(names, parts)):
            body = re.search(r"<body[^>]*>(.*)</body>", html, re.S).group(1)
            classes = ["doc-break"] if index else []
            if name == "BUSINESS_PLAN.md":
                classes.append("compact")
            bodies.append(f'<section class="{" ".join(classes)}">{body}</section>')
        package = (
            f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>PairSense Bonus Package</title><style>{CSS}</style></head><body>"
            + cover()
            + "".join(bodies)
            + "</body></html>"
        )
        html_path = DOCS / "PairSense_Bonus_Package.html"
        html_path.write_text(package, encoding="utf-8")
        to_pdf(browser, html_path, DOCS / "PairSense_Bonus_Package.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
