"""Build docs/guide/ragline-guide.pdf from ragline-guide.md.

    python docs/guide/build.py            # charts + diagrams (if mmdc is installed) + PDF

Steps:
1. Charts: matplotlib PNGs from bench/results/full.json -> img/chart_*.png
2. Diagrams: Mermaid sources in diagrams/*.mmd -> img/*.svg (needs `npm install`
   in docs/guide/tools; skipped if the SVGs already exist and mmdc is missing).
3. Markdown -> HTML (markdown-it-py), with a generated table of contents.
4. HTML -> PDF with headless Chrome (Playwright), page numbers in the footer.
   Two passes: the first PDF is searched for each heading to find its page,
   the second fills those page numbers into the table of contents.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
IMG = HERE / "img"
SRC = HERE / "ragline-guide.md"
OUT_HTML = HERE / "ragline-guide.html"
OUT_PDF = HERE / "ragline-guide.pdf"
RESULTS = ROOT / "bench" / "results" / "full.json"
CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


# --------------------------------------------------------------------------- charts
def build_charts() -> None:
    if not RESULTS.exists():
        print(f"[charts] {RESULTS} missing - skipping charts")
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = data["rows"]
    IMG.mkdir(exist_ok=True)
    colors = {"dense": "#4C78A8", "bm25": "#F58518", "hybrid": "#54A24B"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. nDCG@10 per retrieval mode, rerank off vs on, one panel per dataset (best chunker per dataset)
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 3.2), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        drows = [r for r in rows if r["dataset"] == ds]
        best_chunker = max(drows, key=lambda r: r["ndcg@10"])["chunker"]
        drows = [r for r in drows if r["chunker"] == best_chunker]
        modes = ["dense", "bm25", "hybrid"]
        x = range(len(modes))
        for j, rr in enumerate([False, True]):
            vals = [next((r["ndcg@10"] for r in drows if r["mode"] == m and r["rerank"] == rr), 0) for m in modes]
            bars = ax.bar(
                [i + (j - 0.5) * 0.38 for i in x],
                vals,
                0.38,
                color=[colors[m] for m in modes],
                alpha=0.55 if not rr else 1.0,
                hatch=None if not rr else "//",
                edgecolor="white",
                label="rerank on" if rr else "rerank off",
            )
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", fontsize=7)
        ax.set_xticks(list(x), modes)
        ax.set_title(f"{ds}\n(chunker: {best_chunker})", fontsize=9)
        ax.set_ylabel("nDCG@10")
        lo = min(r["ndcg@10"] for r in drows)
        ax.set_ylim(max(0, lo - 0.15), min(1.0, max(r["ndcg@10"] for r in drows) + 0.08))
    axes[0][0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(IMG / "chart_ndcg.png", dpi=200)
    plt.close(fig)

    # 2. quality vs latency (every cell)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    markers = {ds: m for ds, m in zip(datasets, ["o", "s", "^", "D"])}
    for r in rows:
        ax.scatter(
            r["p50_ms"],
            r["ndcg@10"],
            color=colors[r["mode"]],
            marker=markers[r["dataset"]],
            s=36,
            alpha=0.9 if r["rerank"] else 0.45,
            edgecolor="black" if r["rerank"] else "none",
        )
    ax.set_xscale("log")
    ax.set_xlabel("p50 retrieval latency (ms, log scale)")
    ax.set_ylabel("nDCG@10")
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=c, marker="o", ls="", label=m) for m, c in colors.items()]
    handles += [Line2D([], [], color="grey", marker=mk, ls="", label=ds) for ds, mk in markers.items()]
    handles += [Line2D([], [], color="grey", marker="o", ls="", markeredgecolor="black", label="rerank on")]
    ax.legend(handles=handles, fontsize=7, ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax.set_title("Quality vs latency: each point is one benchmark cell", fontsize=10)
    fig.tight_layout()
    fig.savefig(IMG / "chart_latency.png", dpi=200)
    plt.close(fig)

    # 3. chunkers compared (hybrid, no rerank), per dataset
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    labels, vals, cols = [], [], []
    palette = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]
    for ds in datasets:
        for r in (r for r in rows if r["dataset"] == ds and r["mode"] == "hybrid" and not r["rerank"]):
            labels.append(f"{ds}\n{r['chunker']}")
            vals.append(r["recall@10"])
            cols.append(palette[datasets.index(ds) % len(palette)])
    bars = ax.bar(range(len(vals)), vals, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(vals)), labels, fontsize=6.5)
    ax.set_ylabel("recall@10 (hybrid, no rerank)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Chunking strategy vs recall@10", fontsize=10)
    fig.tight_layout()
    fig.savefig(IMG / "chart_chunkers.png", dpi=200)
    plt.close(fig)
    print("[charts] wrote chart_ndcg.png, chart_latency.png, chart_chunkers.png")


# --------------------------------------------------------------------------- diagrams
def build_diagrams() -> None:
    mmdc = HERE / "tools" / "node_modules" / ".bin" / ("mmdc.cmd" if sys.platform == "win32" else "mmdc")
    sources = sorted((HERE / "diagrams").glob("*.mmd"))
    if not mmdc.exists():
        missing = [s.stem for s in sources if not (IMG / f"{s.stem}.svg").exists()]
        if missing:
            sys.exit(f"mmdc not installed (cd docs/guide/tools && npm install) and SVGs missing: {missing}")
        print("[diagrams] mmdc not installed; using existing SVGs")
        return
    cfg = HERE / "tools" / "puppeteer-config.json"
    for s in sources:
        args = [str(mmdc), "-i", str(s), "-o", str(IMG / f"{s.stem}.svg"), "-b", "white", "-t", "neutral"]
        if cfg.exists():
            args += ["-p", str(cfg)]
        subprocess.run(args, check=True, capture_output=True)
    print(f"[diagrams] rendered {len(sources)} diagrams")


# --------------------------------------------------------------------------- html
CSS = """
@page { size: A4; margin: 18mm 17mm 20mm 17mm; }
html { font-family: "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       font-size: 10.5pt; line-height: 1.5; color: #1d2330; }
body { margin: 0; }
h1, h2, h3 { line-height: 1.25; color: #0f1b33; }
h1 { font-size: 21pt; margin: 0 0 6pt; }
h2 { font-size: 15pt; margin: 0 0 8pt; padding-bottom: 4pt; border-bottom: 2px solid #dbe3f0;
     break-before: page; }
h3 { font-size: 12pt; margin: 16pt 0 4pt; break-after: avoid; }
h4 { font-size: 10.5pt; margin: 12pt 0 2pt; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
code { font-family: Consolas, "Cascadia Mono", Menlo, monospace; font-size: 9pt;
       background: #f1f4f9; padding: 0 3px; border-radius: 3px; }
pre { background: #f5f7fb; border: 1px solid #e1e7f0; border-radius: 6px; padding: 8px 10px;
      white-space: pre-wrap; word-break: break-word; break-inside: avoid; font-size: 8.6pt; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 12pt; font-size: 9pt; break-inside: avoid; }
th, td { border: 1px solid #d9e0ea; padding: 4px 6px; text-align: left; vertical-align: top; }
th { background: #eef2f8; }
figure { margin: 10pt 0 14pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 205mm; }
figcaption { font-size: 8.8pt; color: #5a6578; margin-top: 4pt; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #f4f8ff; border-left: 3px solid #4C78A8;
             color: #26324a; break-inside: avoid; }
blockquote p { margin: 2pt 0; }
.cover { height: 250mm; display: flex; flex-direction: column; justify-content: center; }
.cover h1 { font-size: 34pt; border: none; }
.cover .sub { font-size: 14pt; color: #42506a; margin-bottom: 24pt; }
.cover .meta { font-size: 10pt; color: #6a7488; }
p:has(+ pre), p:has(+ ol), p:has(+ figure), p:has(+ table) { break-after: avoid; }
ol { break-before: avoid; }
.toc { break-before: page; }
.toc h2 { break-before: avoid; }
.toc ol { list-style: none; padding-left: 0; margin: 0; }
.toc li { display: flex; align-items: baseline; margin: 3pt 0; }
.toc li.l3 { padding-left: 16pt; font-size: 9.5pt; color: #3a4560; margin: 1pt 0; }
.toc li .dots { flex: 1; border-bottom: 1px dotted #b8c2d3; margin: 0 6pt; transform: translateY(-3pt); }
.toc a { color: inherit; text-decoration: none; }
a { color: #1f5fbf; }
"""


def slugify(text: str, used: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "s"
    slug, i = base, 2
    while slug in used:
        slug, i = f"{base}-{i}", i + 1
    used.add(slug)
    return slug


def md_to_html(md_text: str, page_of: dict[str, int] | None = None) -> tuple[str, list[tuple[int, str, str]]]:
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    tokens = md.parse(md_text)
    used: set[str] = set()
    headings: list[tuple[int, str, str]] = []
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag in ("h2", "h3"):
            text = tokens[i + 1].content
            slug = slugify(text, used)
            tok.attrSet("id", slug)
            headings.append((int(tok.tag[1]), text, slug))
    body = md.renderer.render(tokens, md.options, {})
    # ![caption](src) on its own line -> <figure> with caption
    body = re.sub(
        r'<p><img src="([^"]+)" alt="([^"]*)" /></p>',
        lambda m: f'<figure><img src="{m.group(1)}" alt="{m.group(2)}"/><figcaption>{m.group(2)}</figcaption></figure>',
        body,
    )
    toc = ['<section class="toc"><h2>Contents</h2><ol>']
    for level, text, slug in headings:
        page = (page_of or {}).get(slug, "")
        toc.append(
            f'<li class="l{level}"><a href="#{slug}">{html.escape(text)}</a>'
            f'<span class="dots"></span><span>{page}</span></li>'
        )
    toc.append("</ol></section>")
    cover, _, rest = body.partition("<!-- END COVER -->")
    return (
        f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Ragline guide</title>'
        f"<style>{CSS}</style></head><body>{cover}{''.join(toc)}{rest}</body></html>"
    ), headings


# --------------------------------------------------------------------------- pdf
FOOTER = (
    '<div style="width:100%;font-size:8px;color:#8a93a5;padding:0 17mm;display:flex;'
    'justify-content:space-between;font-family:Segoe UI,Arial,sans-serif;">'
    '<span>Ragline — a learning guide</span><span><span class="pageNumber"></span> / '
    '<span class="totalPages"></span></span></div>'
)


def render_pdf(html_doc: str, out: Path) -> None:
    from playwright.sync_api import sync_playwright

    OUT_HTML.write_text(html_doc, encoding="utf-8")
    exe = next((c for c in CHROME_CANDIDATES if Path(c).exists()), None)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=exe) if exe else pw.chromium.launch()
        page = browser.new_page()
        page.goto(OUT_HTML.as_uri(), wait_until="networkidle")
        page.pdf(
            path=str(out),
            format="A4",
            print_background=True,
            display_header_footer=True,
            header_template="<div></div>",
            footer_template=FOOTER,
            margin={"top": "18mm", "bottom": "20mm", "left": "17mm", "right": "17mm"},
        )
        browser.close()


def find_pages(pdf: Path, headings: list[tuple[int, str, str]]) -> dict[str, int]:
    """Locate each heading in the first-pass PDF (searching forward, skipping the TOC pages)."""
    from pypdf import PdfReader

    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731
    pages = [norm(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    toc_end = next((i for i, p in enumerate(pages) if i > 0 and "contents" not in p[:40]), 2)
    out, cur = {}, toc_end
    for _, text, slug in headings:
        needle = norm(text)
        for i in range(cur, len(pages)):
            if needle in pages[i]:
                out[slug], cur = i + 1, i
                break
    return out


def main() -> None:
    build_charts()
    build_diagrams()
    md_text = SRC.read_text(encoding="utf-8")
    html_doc, headings = md_to_html(md_text)
    render_pdf(html_doc, OUT_PDF)
    page_of = find_pages(OUT_PDF, headings)
    html_doc, _ = md_to_html(md_text, page_of)
    render_pdf(html_doc, OUT_PDF)
    from pypdf import PdfReader

    n = len(PdfReader(str(OUT_PDF)).pages)
    missing = [t for _, t, s in headings if s not in page_of]
    print(f"[pdf] wrote {OUT_PDF.relative_to(ROOT)} ({n} pages); headings without a page: {missing or 'none'}")


if __name__ == "__main__":
    main()
