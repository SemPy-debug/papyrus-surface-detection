#!/usr/bin/env python3
"""Render a Markdown paper as an A4 PDF: Markdown -> HTML (markdown-it) -> PDF (headless Chrome on Windows, started
from WSL), then write title and author into the document properties (pypdf).

    python tools/build_paper.py --src docs/whitepaper.md --out artifacts/paper/whitepaper.pdf \\
        [--author "Dr. Dipl.-Ing. Seraphim Amvrazis"] [--date "December 2026"]

Images: every local <img> (paths relative to the Markdown file) is embedded into the HTML as a data URI, so the
Windows Chrome process has no image paths to resolve and needs no translated <base href> (it still reads the HTML
and writes the PDF through their Windows paths); a missing image stops the build. With --link-images the files stay linked and <base href> is the Windows form of the Markdown folder
(wslpath -w: file:///F:/... for a Windows drive, file://wsl.localhost/<distro>/... for the WSL disk).
After printing, the PDF is checked: it must contain at least as many embedded images as the HTML has distinct ones.

Chrome runs with a fresh profile folder made for this build only and removed afterwards (by default next to the
output PDF). The script waits until the PDF is complete and Chrome has exited. Only if Chrome is still running after
--exit-wait seconds are the processes stopped whose command line contains this build's unique profile folder, so no
other Chrome window or build is touched.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import mimetypes
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from urllib.parse import quote, unquote

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
CHROME = os.environ.get("PAPER_CHROME", "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe")
POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"

CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm;
        @bottom-center { content: counter(page) " / " counter(pages); font: 8pt "Cambria", serif; color: #6b7f86; } }
html { font-size: 10pt; }
body { font-family: "Cambria", "Georgia", serif; color: #1b2a30; line-height: 1.38; margin: 0; }
h1 { font-size: 17pt; line-height: 1.2; text-align: center; margin: 0 0 6pt 0; color: #10262e; }
.byline { text-align: center; font-size: 10.5pt; margin: 0 0 14pt 0; color: #3c535b; }
h2 { font-size: 12.5pt; margin: 14pt 0 4pt 0; color: #10262e; border-bottom: 0.6pt solid #c9d6d3; padding-bottom: 2pt;
     break-after: avoid; }
h3 { font-size: 10.8pt; margin: 10pt 0 3pt 0; color: #10262e; break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 6pt 0; padding-left: 16pt; }
li { margin: 0 0 2pt 0; }
code { font-family: "Consolas", "Courier New", monospace; font-size: 8.6pt; background: #f1f4f3; padding: 0 2pt;
       border-radius: 2pt; overflow-wrap: anywhere; }
pre { background: #f1f4f3; padding: 5pt 7pt; font-size: 8.4pt; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 9pt 0; font-size: 8.8pt; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border-bottom: 0.5pt solid #c9d6d3; padding: 2.5pt 5pt; text-align: left; vertical-align: top; }
th { background: #e8efed; font-weight: bold; border-bottom: 0.8pt solid #8fa7a1; }
td.num, th.num { text-align: right; white-space: nowrap; }
img { max-width: 100%; max-height: 235mm; display: block; margin: 6pt auto 2pt auto; break-inside: avoid; }
figure { margin: 6pt 0 9pt 0; break-inside: avoid; }
figcaption { font-size: 8.8pt; line-height: 1.3; color: #3c535b; text-align: justify; margin: 3pt 0 0 0; }
p:has(> img) { text-align: center; font-size: 8.8pt; color: #3c535b; break-inside: avoid; }
a { color: #13685f; text-decoration: none; }
blockquote { margin: 0 0 6pt 0; padding-left: 8pt; border-left: 2pt solid #c9d6d3; color: #3c535b; }
"""


NUMBER = re.compile(r"[−+\-–]?\d[\d.,]*%?[*†‡]?(\s*\([−+\-–]?\d[\d.,]*%?\))?|[—–]|pending|error")


def _align_table(m):
    """Right-align a column only when every body cell in it is a number (optionally with a change in brackets)."""
    table = m.group(0)
    body = [c for c in (re.findall(r"<td>(.*?)</td>", r, flags=re.S) for r in re.findall(r"<tr>(.*?)</tr>", table, flags=re.S)) if c]
    if not body:
        return table
    ncol = max(len(r) for r in body)
    numeric = [all(NUMBER.fullmatch(re.sub(r"<[^>]+>", "", r[j]).strip()) for r in body if j < len(r)) for j in range(ncol)]

    def row(rm):
        cells = iter(range(ncol + 64))
        def cell(cm):
            j = next(cells)
            return f'<{cm.group(1)} class="num">{cm.group(2)}</{cm.group(1)}>' if j < ncol and numeric[j] else cm.group(0)
        return "<tr>" + re.sub(r"<(t[hd])>(.*?)</\1>", cell, rm.group(1), flags=re.S) + "</tr>"
    return re.sub(r"<tr>(.*?)</tr>", row, table, flags=re.S)


def windows_path(p: Path) -> str:
    return subprocess.run(["wslpath", "-w", str(p)], check=True, capture_output=True, text=True).stdout.strip()


def windows_file_uri(p: Path, directory: bool = False) -> str:
    """file URI under which Windows programs see a WSL path: file:///F:/a/b or file://wsl.localhost/Distro/a/b."""
    w = windows_path(p.resolve()).replace("\\", "/")
    if w.startswith("//"):                       # UNC path (\\wsl.localhost\Distro\...) -> host part of the URI
        host, _, rest = w[2:].partition("/")
        uri = f"file://{host}/{quote(rest, safe='/:')}"
    else:
        uri = "file:///" + quote(w, safe="/:")
    return uri + ("/" if directory and not uri.endswith("/") else "")


IMG = re.compile(r'(<img\b[^>]*?\bsrc=")([^"]+)(")', flags=re.I)


def embed_images(page: str, base: Path, allow_missing: bool = False) -> tuple[str, int, list[str]]:
    """Replace local image paths with data URIs. Returns (html, distinct images embedded, missing paths)."""
    missing, seen = [], set()

    def sub(m):
        src = html.unescape(m.group(2))
        if re.match(r"^(data:|https?:|file:)", src, flags=re.I):
            return m.group(0)
        path = (base / unquote(src.split("#")[0].split("?")[0])).resolve()
        if not path.is_file():
            missing.append(src)
            return m.group(0)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = path.read_bytes()
        seen.add(hashlib.sha1(data).hexdigest())
        return f'{m.group(1)}data:{mime};base64,{base64.b64encode(data).decode("ascii")}{m.group(3)}'

    out = IMG.sub(sub, page)
    if missing and not allow_missing:
        raise SystemExit("images not found (relative to %s): %s" % (base, ", ".join(missing)))
    return out, len(seen), missing


FIGURE = re.compile(r"<p>\s*(<img\b[^>]*?\balt=\"([^\"]*)\"[^>]*>)\s*</p>", flags=re.I)


def _figure(m):
    """A paragraph that holds only an image becomes a figure; the image text ![...] is its visible caption."""
    return f"<figure>{m.group(1)}<figcaption>{m.group(2)}</figcaption></figure>" if m.group(2) else m.group(0)


def to_html(md_text: str, base_href: str | None, author: str | None, date: str | None) -> str:
    md = MarkdownIt("commonmark", {"html": False, "typographer": False}).enable("table")
    body = re.sub(r"<table>.*?</table>", _align_table, md.render(md_text), flags=re.S)
    body = FIGURE.sub(_figure, body)
    title_match = re.search(r"<h1>(.*?)</h1>", body, flags=re.S)
    title = re.sub(r"<[^>]+>", "", title_match.group(1)) if title_match else "Paper"
    if title_match and (author or date):
        line = " · ".join(html.escape(x) for x in (author, date) if x)
        body = body.replace(title_match.group(0), f'{title_match.group(0)}\n<p class="byline">{line}</p>', 1)
    meta = f'<meta name="author" content="{html.escape(author)}">' if author else ""
    base = f'<base href="{html.escape(base_href)}">' if base_href else ""
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">{meta}<title>{html.escape(title)}</title>'
            f'{base}<style>{CSS}</style></head><body>{body}</body></html>')


def stop_build_processes(marker: str) -> int:
    """Stop the Chrome processes whose command line contains this build's unique profile folder name."""
    script = ("$n = 0; Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | "
              f"Where-Object {{ $_.CommandLine -like '*{marker}*' }} | "
              "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; $n++ }; $n")
    r = subprocess.run([POWERSHELL, "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=60)
    try:
        return int((r.stdout or "0").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return 0


def build_processes(marker: str) -> int:
    script = ("(Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | "
              f"Where-Object {{ $_.CommandLine -like '*{marker}*' }} | Measure-Object).Count")
    r = subprocess.run([POWERSHELL, "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=60)
    try:
        return int((r.stdout or "0").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return -1


def print_pdf(html_file: Path, out: Path, workdir: Path, wait_s: float = 180.0, exit_wait: float = 60.0) -> str:
    if not Path(CHROME).exists():
        raise SystemExit(f"Chrome not found at {CHROME} (set PAPER_CHROME)")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    marker = f"paperbuild-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    profile = workdir / marker
    profile.mkdir(parents=True)
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
           "--disable-extensions", "--disable-sync", "--disable-background-networking", "--disable-component-update",
           "--no-pdf-header-footer", f"--user-data-dir={windows_path(profile)}",
           f"--print-to-pdf={windows_path(out.resolve())}", windows_file_uri(html_file)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0, last = time.time(), -1
    try:
        while time.time() - t0 < wait_s:
            time.sleep(2)
            size = out.stat().st_size if out.exists() else -1
            if size > 0 and size == last and out.read_bytes()[-1024:].rstrip().endswith(b"%%EOF"):
                break
            last = size
            if proc.poll() is not None and size <= 0:
                raise SystemExit(f"Chrome exited (code {proc.returncode}) without writing {out}")
        else:
            raise TimeoutError(f"Chrome did not write {out} within {wait_s:.0f} s")
        t1 = time.time()
        try:
            proc.wait(timeout=exit_wait)
            status = f"Chrome exited by itself {time.time() - t1:.0f} s after the PDF was complete"
        except subprocess.TimeoutExpired:
            n = stop_build_processes(marker)
            proc.wait(timeout=30)
            status = f"Chrome still running {exit_wait:.0f} s after printing: stopped {n} processes of this build"
        left = build_processes(marker)
        if left > 0:
            status += f"; {left} processes of this build remain"
        return status
    finally:
        for _ in range(5):                       # the profile folder may stay locked for a moment after exit
            shutil.rmtree(profile, ignore_errors=True)
            if not profile.exists():
                break
            time.sleep(1)


def title_of(page: str) -> str:
    m = re.search(r"<title>(.*?)</title>", page, flags=re.S)
    return html.unescape(m.group(1)) if m else ""


def set_properties(pdf: Path, title: str, author: str | None):
    """Write title and author into the PDF document properties (Chrome sets only the title)."""
    from pypdf import PdfWriter
    writer = PdfWriter(clone_from=pdf)
    props = {"/Title": title, "/Creator": "tools/build_paper.py"}
    if author:
        props["/Author"] = author
    writer.add_metadata(props)
    tmp = pdf.with_suffix(".tmp.pdf")
    with open(tmp, "wb") as f:
        writer.write(f)
    tmp.replace(pdf)


def pdf_report(pdf: Path) -> tuple[int, int]:
    """(pages, embedded image objects)."""
    from pypdf import PdfReader
    r = PdfReader(pdf)
    n_img = 0
    for page in r.pages:
        try:
            n_img += len(page.images)
        except Exception:                        # an unusual image filter must not break the build
            xo = page.get("/Resources", {}).get("/XObject", {})
            n_img += sum(1 for k in xo if xo[k].get_object().get("/Subtype") == "/Image")
    return len(r.pages), n_img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=ROOT / "docs/whitepaper.md")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/paper/whitepaper.pdf")
    ap.add_argument("--author")
    ap.add_argument("--date")
    ap.add_argument("--link-images", action="store_true",
                    help="keep image files linked (base href = Windows path of the Markdown folder) instead of embedding")
    ap.add_argument("--allow-missing-images", action="store_true")
    ap.add_argument("--workdir", type=Path, help="folder for the temporary HTML and Chrome profile "
                                                 "(default: a new folder next to --out, removed afterwards)")
    ap.add_argument("--keep-html", action="store_true", help="also write <out>.html")
    ap.add_argument("--exit-wait", type=float, default=60.0)
    a = ap.parse_args()
    src = a.src.resolve()
    base = src.parent
    page = to_html(src.read_text(encoding="utf-8"), windows_file_uri(base, directory=True) if a.link_images else None,
                   a.author, a.date)
    n_html_imgs = len(IMG.findall(page))
    distinct = n_html_imgs
    if not a.link_images:
        page, distinct, _ = embed_images(page, base, a.allow_missing_images)
    else:
        missing = [s for _, s, _ in IMG.findall(page) if not (base / unquote(s)).is_file()
                   and not re.match(r"^(data:|https?:)", s)]
        if missing and not a.allow_missing_images:
            raise SystemExit("images not found (relative to %s): %s" % (base, ", ".join(missing)))
    out = a.out.resolve()
    work = (a.workdir.resolve() if a.workdir else out.parent) / f".paper-build-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    work.mkdir(parents=True)
    try:
        html_file = work / "paper.html"
        html_file.write_text(page, encoding="utf-8")
        status = print_pdf(html_file, out, work, exit_wait=a.exit_wait)
        set_properties(out, title_of(page), a.author)
        if a.keep_html:
            out.with_suffix(".html").write_text(page, encoding="utf-8")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    pages, n_pdf_imgs = pdf_report(out)
    print(f"wrote {a.out} ({out.stat().st_size / 1024:.0f} KiB, {pages} pages, {n_pdf_imgs} embedded images; "
          f"HTML: {n_html_imgs} <img>, {distinct} distinct) - {status}")
    if n_html_imgs and n_pdf_imgs < distinct:
        raise SystemExit(f"the PDF holds {n_pdf_imgs} images but the HTML references {distinct} distinct images")


if __name__ == "__main__":
    main()
