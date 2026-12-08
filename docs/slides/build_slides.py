"""Build the presentation deck: docs/slides/slides.html -> a 16:9 PDF with one page per slide.

    python docs/slides/build_slides.py [--out docs/slides/slides.pdf] [--values VALUES.json] [--strict] [--keep-html]
    python docs/slides/build_slides.py --list-placeholders

What the build does:
1. Fills the {{KEY}} placeholders from --values, a JSON object. A string or number is inserted as text; an object
   {"img": "path.png", "alt": "..."} becomes an image (path relative to the JSON file); {"html": "..."} is inserted
   as written (lists, line breaks). Placeholders without a value stay visible and highlighted; --strict turns any of
   them into an error (use it for the final deck). Notes of class "ph-only" ("Placeholder slide: ...") are dropped
   from every slide whose placeholders are all filled.
2. Replaces each <figure class="chart" data-chart="NAME"></figure> with an inline SVG drawn from the data in this
   file. Every number in that data carries its source.
3. Inlines every <img src="..."> as a data URI, so the printer needs no file paths.
4. Adds a layout check: a slide whose content leaves the slide, runs into the footer, or is clipped by its box gets
   a red line starting with LAYOUT-CHECK-FAILED.
5. Prints the page with headless Chrome, the same printer as the white paper (tools/build_paper.py): Windows Chrome
   started from WSL with --headless=new --print-to-pdf. Each build uses a fresh temporary profile folder. Chrome exits
   by itself after printing; if it is still running after the wait, only the processes started with this build's
   profile folder are stopped. On Linux, pass --chrome with a Chrome or Chromium binary, or set CHROME or
   PAPER_CHROME (the variable tools/build_paper.py reads; see env.example); other fonts: re-check the layout.
6. Checks that the PDF has one page per <section class="slide"> and no layout mark, and writes the title and the
   author into the PDF properties (pypdf).

Exit status: 0 built and checked; 2 built, but a check failed (see the messages); 1 no PDF.
"""
import argparse
import base64
import html
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTHOR = "Dr. Dipl.-Ing. Seraphim Amvrazis"
WIN_CHROME = Path("/mnt/c/Program Files/Google/Chrome/Application/chrome.exe")
POWERSHELL = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
FLAG = "LAYOUT-CHECK-FAILED"

# Chart colours: categorical slots 1-3 and the diverging negative pole of the reference palette, plus text inks.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"

# ---------------------------------------------------------------------------------------------------------------
# Chart data. Every number below is final and sourced; nothing here depends on the final model.
# ---------------------------------------------------------------------------------------------------------------

# Volumes per scroll: (scroll, training, validation, sealed reserve). Source: the project split
# configs/splits/split.csv, 786 active volumes (the competition's train.csv lists 806, of which 20 are deprecated);
# white paper, Section 2.1.
SCROLLS = [("34117", 376, 0, 0), ("35360", 170, 0, 0), ("26010", 129, 0, 0), ("26002", 82, 0, 0),
           ("44430", 0, 9, 7), ("53997", 0, 13, 0)]

# Post-processing screening on M7 probabilities, 13 volumes of scroll 53997, official v15: gain of each step over
# the configuration before it. Source: white paper, Section 5.2 table (0.6448 -> 0.6563 -> 0.6619 -> 0.6757 -> 0.6800
# -> 0.6978).
PP_STEPS = [("Hysteresis 0.5 / 0.3 instead of one threshold 0.5", 0.0115),
            ("Probability-guided face plug (ours)", 0.0056),
            ("3×3×3 majority filter, 6 passes", 0.0138),
            ("1st-place plug table + final dust (replaces our plug)", 0.0043),
            ("15 majority passes instead of 6", 0.0178)]

# 40-epoch fine-tune proxies on a Colab A100, all started from the same control weights; paired mean v15 gain on the
# 22 validation volumes with 15 majority passes, and volumes better. Source: decision log, 3 Dec 18:45 and 20:35;
# Colab COMPARE lines (ft192_lr5 +0.0127 17/22, ft128_lr5 +0.0032 11/22, ft192_lr2 - ft192_lr5 = -0.0108 9/22).
PROXIES = [("192³ patch, LR 0.005", "against its start", 0.0127, "17 of 22 better"),
           ("128³ patch, LR 0.005", "against its start", 0.0032, "11 of 22 better"),
           ("192³ patch, LR 0.002", "against LR 0.005", -0.0108, "9 of 22 better")]
# Pre-registered bar for one run against one control: 2 x SE, SE ~ 0.0045 from three identical controls.
# Source: decision log, 'Observed seed noise' (3 Dec 17:20).
BAR = 0.0089

# EMA weights of the 128^3 run on the 22 validation volumes: v15 with 15 majority passes, raw labels.
# Source: 22-volume scoring log (eval22.out; ep600 0.4984, ep1000 0.4974, ep1200 0.4984, ep1500 0.4976, ep2800 0.5040).
# The epoch-4000 point is drawn only when --values provides FINAL128_EMA_V15 (same protocol).
EMA22 = [(600, 0.4984), (1000, 0.4974), (1200, 0.4984), (1500, 0.4976), (2800, 0.5040)]


# ---------------------------------------------------------------------------------------------------------------
# SVG helpers
# ---------------------------------------------------------------------------------------------------------------

def _text(x, y, s, size=14, anchor="start", color=INK2, weight=400, halo=False):
    """SVG text in a text ink. halo=True paints a white outline under the glyphs, so gridlines never cut through."""
    ring = ' stroke="#ffffff" stroke-width="5" stroke-linejoin="round" paint-order="stroke"' if halo else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{ring}>{html.escape(s)}</text>')


def _signed(v, digits=4):
    """+0.0127 / −0.0108 with a true minus sign."""
    return f"{v:+.{digits}f}".replace("-", "\u2212")


def _hbar(x0, y, w, h, color):
    """Horizontal bar from the baseline x0, width w (negative: to the left). 4 px rounded data end, square base."""
    if abs(w) < 0.5:
        return ""
    r = min(4.0, abs(w) / 2, h / 2)
    x1, s = x0 + w, (1 if w > 0 else -1)
    d = (f"M{x0:.1f},{y:.1f} H{x1 - s * r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} "
         f"Q{x1:.1f},{y + h:.1f} {x1 - s * r:.1f},{y + h:.1f} H{x0:.1f} Z")
    return f'<path d="{d}" fill="{color}"/>'


def _line(x1, y1, x2, y2, color=GRID, width=1):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"/>'


def _svg(w, h, body, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{html.escape(label)}">{body}</svg>')


def _legend(items, x, y):
    out = []
    for name, color in items:
        out.append(f'<rect x="{x:.1f}" y="{y - 11:.1f}" width="12" height="12" rx="3" fill="{color}"/>')
        out.append(_text(x + 18, y, name, 14))
        x += 18 + 7.3 * len(name) + 24
    return "".join(out)


# ---------------------------------------------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------------------------------------------

def chart_split_bars(values):
    """Volumes per scroll, coloured by role in the split."""
    W, H, left, right, top, row, bh = 600, 318, 64, 128, 50, 38, 20
    sx = (W - left - right) / 400
    p = [_legend([("training", BLUE), ("validation", ORANGE), ("sealed reserve", AQUA)], left, 20)]
    bottom = top + row * len(SCROLLS)
    for v in (0, 100, 200, 300, 400):
        x = left + v * sx
        p.append(_line(x, top - 6, x, bottom, AXIS if v == 0 else GRID))
        p.append(_text(x, bottom + 20, f"{v}", 13, "middle"))
    for i, (scroll, train, val, reserve) in enumerate(SCROLLS):
        y = top + i * row + (row - bh) / 2
        p.append(_text(left - 12, y + bh / 2 + 5, scroll, 15, "end", INK))
        segs = [(n, c) for n, c in ((train, BLUE), (val, ORANGE), (reserve, AQUA)) if n]
        x = left
        for j, (n, c) in enumerate(segs):
            last = j == len(segs) - 1
            w = n * sx - (0 if last else 2)          # 2 px surface gap between touching segments
            p.append(_hbar(x, y, w, bh, c) if last else
                     f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{bh}" fill="{c}"/>')
            x += n * sx
        label = f"{train}" if train else (f"{val} + {reserve} sealed" if reserve else f"{val}")
        p.append(_text(x + 8, y + bh / 2 + 5, label, 14, "start", INK))
    p.append(_text(left, H - 4, "volumes per scroll", 13))
    return _svg(W, H, "".join(p), "Training volumes per scroll by role in the split")


def chart_pp_steps(values):
    """Gain of each post-processing step (one series), label above each bar, value at the tip."""
    W, left, right, top, row, bh = 590, 8, 74, 8, 50, 18
    xmax = 0.02
    sx = (W - left - right) / xmax
    n = len(PP_STEPS)
    H = top + n * row + 30
    bottom = top + n * row
    p = []
    for v in (0, 0.005, 0.01, 0.015, 0.02):
        x = left + v * sx
        p.append(_line(x, top, x, bottom, AXIS if v == 0 else GRID))
        p.append(_text(x, bottom + 18, "0" if v == 0 else f"+{v:.3f}", 13.5, "middle" if v else "start"))
    for i, (name, gain) in enumerate(PP_STEPS):
        y = top + i * row
        p.append(_text(left + 2, y + 15, name, 16, "start", INK, halo=True))
        p.append(_hbar(left, y + 22, gain * sx, bh, BLUE))
        p.append(_text(left + gain * sx + 8, y + 22 + bh / 2 + 5, f"+{gain:.4f}", 15, "start", INK, halo=True))
    return _svg(W, H, "".join(p), "v15 gain of each post-processing step on M7 probabilities")


def chart_proxy_bars(values):
    """Paired mean gain of the fine-tune proxies against the pre-registered bar: names left, values right."""
    W, top, row, bh = 600, 36, 58, 20
    name_w, value_w = 178, 128                      # name column, value column; the plot sits between them
    px0, px1 = name_w + 8, W - value_w - 8
    lo, hi = -0.015, 0.02
    sx = (px1 - px0) / (hi - lo)
    X = lambda v: px0 + (v - lo) * sx
    n = len(PROXIES)
    bottom = top + n * row
    H = bottom + 30
    p = []
    for v in (-0.01, 0, 0.01, 0.02):
        p.append(_line(X(v), top - 6, X(v), bottom, AXIS if v == 0 else GRID))
        p.append(_text(X(v), bottom + 18, "0" if v == 0 else _signed(v, 2), 13.5, "middle"))
    xb = X(BAR)
    p.append(_line(xb, top - 10, xb, bottom, INK, 1.5))
    p.append(_text(xb, top - 16, f"bar +{BAR:.4f}", 13.5, "middle", INK))
    for i, (name1, name2, gain, better) in enumerate(PROXIES):
        yb = top + i * row + (row - bh) / 2
        p.append(_text(0, yb + 8, name1, 15, "start", INK))
        p.append(_text(0, yb + 26, name2, 13.5, "start", INK2))
        p.append(_hbar(X(0), yb, gain * sx, bh, BLUE if gain > 0 else RED))
        p.append(_text(px1 + 14, yb + 8, _signed(gain), 15, "start", INK))
        p.append(_text(px1 + 14, yb + 26, better, 13.5, "start", INK2))
    return _svg(W, H, "".join(p), "Paired v15 gain of three fine-tune proxies against the pre-registered bar")


def chart_ema_line(values):
    """v15 of the EMA weights on 22 validation volumes against the epoch; optional epoch-4000 point."""
    pts = list(EMA22)
    final = values.get("FINAL128_EMA_V15")
    try:
        pts.append((4000, float(final)))
        have_final = True
    except (TypeError, ValueError):
        have_final = False
    W, H, left, right, top, bottom_pad = 520, 270, 54, 66, 16, 40
    ys = [v for _, v in pts]
    lo = math.floor((min(ys) - 0.002) / 0.005) * 0.005
    hi = math.ceil((max(ys) + 0.002) / 0.005) * 0.005
    pw, ph = W - left - right, H - top - bottom_pad
    X = lambda e: left + e / 4000 * pw
    Y = lambda v: top + (hi - v) / (hi - lo) * ph
    p = []
    v = lo
    while v <= hi + 1e-9:
        p.append(_line(left, Y(v), left + pw, Y(v), AXIS if abs(v - lo) < 1e-9 else GRID))
        p.append(_text(left - 8, Y(v) + 5, f"{v:.3f}", 13, "end"))
        v += 0.005
    for e in (0, 1000, 2000, 3000, 4000):
        p.append(_text(X(e), top + ph + 20, f"{e:,}", 13, "middle"))
    p.append(_text(left + pw, H - 2, "epoch", 13, "end"))
    path = " ".join(f"{'M' if i == 0 else 'L'}{X(e):.1f},{Y(val):.1f}" for i, (e, val) in enumerate(pts))
    p.append(f'<path d="{path}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round" '
             f'stroke-linecap="round"/>')
    for e, val in pts:
        p.append(f'<circle cx="{X(e):.1f}" cy="{Y(val):.1f}" r="4.5" fill="{BLUE}" stroke="#ffffff" '
                 f'stroke-width="2"/>')
    e, val = pts[-1]
    p.append(_text(X(e) + 10, Y(val) + 5, f"{val:.4f}", 14, "start", INK))
    if not have_final:
        p.append(_text(X(4000), Y(lo + (hi - lo) * 0.62), "4,000:", 13, "middle"))
        p.append(_text(X(4000), Y(lo + (hi - lo) * 0.62) + 17, "pending", 13, "middle"))
    return _svg(W, H, "".join(p), "v15 of the EMA weights on 22 validation volumes by epoch")


def chart_voxel_contact(values):
    """Schematic: an edge contact is two 6-connected pieces; the plug adds one voxel and makes it one piece."""
    W, H, c = 430, 210, 50
    p = []

    def grid(x, y, filled, added=()):
        for r in range(2):
            for k in range(2):
                fill = ORANGE if (r, k) in added else (BLUE if (r, k) in filled else "#ffffff")
                p.append(f'<rect x="{x + k * c:.1f}" y="{y + r * c:.1f}" width="{c - 2}" height="{c - 2}" rx="4" '
                         f'fill="{fill}" stroke="{AXIS}" stroke-width="1"/>')

    grid(40, 20, {(0, 0), (1, 1)})
    grid(270, 20, {(0, 0), (1, 1)}, added={(0, 1)})
    p.append(f'<path d="M168,70 H236" stroke="{INK2}" stroke-width="2" fill="none"/>'
             f'<path d="M236,64 L246,70 L236,76 Z" fill="{INK2}"/>')
    p.append(_text(207, 60, "plug", 13, "middle"))
    for x, lines in ((88, ["Edge contact: not connected,", "background passes between", "→ a split or a tunnel"]),
                     (318, ["Plug adds one voxel:", "one face-connected piece,", "no gap"])):
        for i, s in enumerate(lines):
            p.append(_text(x, 146 + 18 * i, s, 13, "middle", INK if i == 0 else INK2))
    return _svg(W, H, "".join(p), "Two voxels touching at an edge, before and after the plug")


CHARTS = {"split_bars": chart_split_bars, "pp_steps": chart_pp_steps, "proxy_bars": chart_proxy_bars,
          "ema_line": chart_ema_line, "voxel_contact": chart_voxel_contact}

# ---------------------------------------------------------------------------------------------------------------
# Layout check, run by the browser on load: flags content outside the slide, in the footer band, or clipped.
# ---------------------------------------------------------------------------------------------------------------

CHECK_JS = """
<script>
window.addEventListener('load', function () {
  var FOOTER = 44;
  document.querySelectorAll('section.slide').forEach(function (s) {
    var r = s.getBoundingClientRect(), bad = [];
    if (s.scrollHeight > s.clientHeight + 1 || s.scrollWidth > s.clientWidth + 1) bad.push('content larger than the slide');
    s.querySelectorAll('*').forEach(function (el) {
      var b = el.getBoundingClientRect();
      if (b.width < 0.5 && b.height < 0.5) return;
      var tag = el.tagName.toLowerCase(), inFoot = el.closest('.foot') !== null;
      if (b.right > r.right + 1 || b.bottom > r.bottom + 1 || b.left < r.left - 1 || b.top < r.top - 1)
        bad.push(tag + ' outside the slide');
      else if (!inFoot && !s.classList.contains('free') && b.bottom > r.bottom - FOOTER + 1)
        bad.push(tag + ' in the footer band');
      if (!(el instanceof SVGElement)) {
        var cs = getComputedStyle(el), o = cs.overflow + ' ' + cs.overflowX + ' ' + cs.overflowY;
        if (/hidden|clip|auto|scroll/.test(o) && (el.scrollHeight > el.clientHeight + 1 || el.scrollWidth > el.clientWidth + 1))
          bad.push(tag + ' clips its content');
      } else if (tag === 'text' && el.ownerSVGElement) {
        var v = el.ownerSVGElement.getBoundingClientRect();
        if (b.right > v.right + 1 || b.left < v.left - 1 || b.top < v.top - 1 || b.bottom > v.bottom + 1)
          bad.push('chart text outside its chart');
      }
    });
    if (bad.length) {
      var f = document.createElement('div');
      f.className = 'layout-flag';
      f.textContent = 'LAYOUT-CHECK-FAILED: ' + bad.filter(function (x, i) { return bad.indexOf(x) === i; }).slice(0, 4).join('; ');
      s.appendChild(f);
    }
  });
});
</script>
"""

# ---------------------------------------------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------------------------------------------


def fill_placeholders(page: str, values: dict, base: Path) -> tuple[str, list[str], list[str]]:
    """Insert --values; return (page, filled keys, unfilled keys). Unfilled ones are highlighted in text nodes."""
    filled, unfilled = [], []

    def value_html(key):
        v = values[key]
        if isinstance(v, dict) and "img" in v:
            src = Path(v["img"])
            src = src if src.is_absolute() else (base / src)
            return f'<img src="{html.escape(str(src.resolve()))}" alt="{html.escape(str(v.get("alt", "")))}">'
        if isinstance(v, dict) and "html" in v:
            return str(v["html"])
        return html.escape(str(v))

    def sub(m):
        key = m.group(1)
        if key in values:
            filled.append(key)
            return value_html(key)
        unfilled.append(key)
        return m.group(0)

    page = PLACEHOLDER.sub(sub, page)
    # Highlight what is left, in text nodes only (never inside a tag or an attribute).
    page = re.sub(r">([^<]*)<", lambda m: ">" + PLACEHOLDER.sub(r'<mark class="ph">{{\1}}</mark>', m.group(1)) + "<",
                  page)
    return page, sorted(set(filled)), sorted(set(unfilled))


def drop_placeholder_notes(page: str) -> str:
    """Remove the elements of class "ph-only" from every slide that has no unfilled placeholder left."""
    def per_section(m):
        section = m.group(0)
        if '<mark class="ph">' in section:
            return section
        return re.sub(r'<(\w+)\b[^>]*\bclass="[^"]*\bph-only\b[^"]*"[^>]*>.*?</\1>', "", section, flags=re.S)
    return re.sub(r"<section\b.*?</section>", per_section, page, flags=re.S)


def draw_charts(page: str, values: dict) -> str:
    def sub(m):
        name = m.group(2)
        if name not in CHARTS:
            raise SystemExit(f"unknown chart {name!r}; known: {', '.join(CHARTS)}")
        return f"{m.group(1)}{CHARTS[name](values)}</figure>"
    return re.sub(r'(<figure class="chart" data-chart="(\w+)"[^>]*>)\s*</figure>', sub, page)


def number_slides(page: str) -> tuple[str, int, int]:
    """Write 'n / N' into each <span class="num"></span> (backup slides: 'Backup')."""
    sections = re.findall(r'<section\b[^>]*class="([^"]*\bslide\b[^"]*)"', page)
    main = sum(1 for c in sections if "backup" not in c.split())
    counter = {"i": 0}

    def per_section(m):
        counter["i"] += 1
        i, cls = counter["i"], m.group(2).split()
        label = "Backup" if "backup" in cls else f"{i} / {main}"
        return m.group(1) + m.group(3).replace('<span class="num"></span>', f'<span class="num">{label}</span>') + m.group(4)

    page = re.sub(r'(<section\b[^>]*class="([^"]*\bslide\b[^"]*)"[^>]*>)(.*?)(</section>)', per_section, page,
                  flags=re.S)
    return page, len(sections), main


def inline_images(page: str, base: Path) -> str:
    def sub(m):
        src = m.group(2)
        if src.startswith("data:"):
            return m.group(0)
        path = Path(html.unescape(src))
        path = path if path.is_absolute() else base / path
        if not path.exists():
            raise SystemExit(f"image not found: {path}")
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'{m.group(1)}data:{mime};base64,{data}{m.group(3)}'
    return re.sub(r'(<img\b[^>]*?\bsrc=")([^"]+)(")', sub, page)


# ---------------------------------------------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------------------------------------------


def find_chrome(arg: str | None) -> str:
    for cand in (arg, os.environ.get("CHROME"), os.environ.get("PAPER_CHROME")):   # PAPER_CHROME: as build_paper.py
        if cand:
            return cand
    if WIN_CHROME.exists():
        return str(WIN_CHROME)
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if shutil.which(name):
            return shutil.which(name)
    raise SystemExit("no Chrome or Chromium found: pass --chrome PATH")


def browser_path(path: Path, windows: bool) -> str:
    if not windows:
        return str(path)
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True).stdout.strip()


def windows_processes(tag: str) -> list[str]:
    """Process ids of chrome.exe instances whose command line contains this build's profile tag."""
    if not POWERSHELL.exists():
        return []
    q = (f"(Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | "
         f"Where-Object {{ $_.CommandLine -like '*{tag}*' }}).ProcessId")
    r = subprocess.run([str(POWERSHELL), "-NoProfile", "-Command", q], capture_output=True, text=True, timeout=60)
    return [x for x in r.stdout.split() if x.strip().isdigit()]


def stop_windows_processes(tag: str):
    """Stop only the chrome.exe processes that were started with this build's own profile folder."""
    q = (f"Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | "
         f"Where-Object {{ $_.CommandLine -like '*{tag}*' }} | "
         f"ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}")
    subprocess.run([str(POWERSHELL), "-NoProfile", "-Command", q], capture_output=True, timeout=60)


def print_pdf(chrome: str, html_file: Path, pdf: Path, work: Path, wait_s: float) -> None:
    windows = chrome.lower().endswith(".exe")
    tag = f"slides-chrome-{uuid.uuid4().hex[:12]}"
    profile = work / tag
    profile.mkdir()
    url = ("file:///" + browser_path(html_file, True).replace("\\", "/")) if windows else html_file.resolve().as_uri()
    cmd = [chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
           f"--user-data-dir={browser_path(profile, windows)}", f"--print-to-pdf={browser_path(pdf, windows)}", url]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        print(f"Chrome still running after {wait_s:.0f} s: stopping the processes of this build only", file=sys.stderr)
        proc.kill()
        proc.wait(timeout=30)
    finally:
        if windows:
            left = windows_processes(tag)
            if left:
                print(f"stopping {len(left)} leftover Chrome process(es) of this build", file=sys.stderr)
                stop_windows_processes(tag)
    if not (pdf.exists() and pdf.read_bytes()[-1024:].rstrip().endswith(b"%%EOF")):
        raise SystemExit(f"Chrome did not write a complete PDF ({pdf})")


def pdf_pages_text(pdf: Path) -> list[str] | None:
    try:
        from pypdf import PdfReader
        return [p.extract_text() or "" for p in PdfReader(str(pdf)).pages]
    except ImportError:
        pass
    if shutil.which("pdftotext"):
        out = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
        return out.split("\f")[:-1] if out.endswith("\f") else out.split("\f")
    return None


def set_properties(pdf: Path, title: str) -> bool:
    try:
        from pypdf import PdfWriter
    except ImportError:
        return False
    writer = PdfWriter(clone_from=str(pdf))
    writer.add_metadata({"/Title": title, "/Author": AUTHOR, "/Creator": "docs/slides/build_slides.py"})
    tmp = pdf.with_suffix(".tmp.pdf")
    with open(tmp, "wb") as f:
        writer.write(f)
    tmp.replace(pdf)
    return True


# ---------------------------------------------------------------------------------------------------------------


def list_placeholders(src: Path):
    rows = {}
    for path in (src, src.parent / "notes.md"):
        if not path.exists():
            continue
        text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
        where = path.name
        if path.suffix == ".html":
            for m in re.finditer(r'<section\b[^>]*\bid="([^"]+)"(.*?)</section>', text, flags=re.S):
                for k in PLACEHOLDER.findall(m.group(2)):
                    rows.setdefault(k, set()).add(m.group(1))
        else:
            for k in PLACEHOLDER.findall(text):
                rows.setdefault(k, set()).add(where)
    for k in sorted(rows):
        print(f"{k:28s} {', '.join(sorted(rows[k]))}")
    print(f"{len(rows)} placeholders")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=HERE / "slides.html")
    ap.add_argument("--out", type=Path, default=HERE / "slides.pdf")
    ap.add_argument("--values", type=Path, help="JSON object with placeholder values")
    ap.add_argument("--strict", action="store_true", help="fail if any placeholder is left unfilled")
    ap.add_argument("--keep-html", action="store_true", help="also write the assembled HTML (OUT.assembled.html)")
    ap.add_argument("--chrome", help="Chrome or Chromium binary (default: Windows Chrome under /mnt/c, else PATH)")
    ap.add_argument("--wait", type=float, default=180.0, help="seconds to wait for Chrome")
    ap.add_argument("--list-placeholders", action="store_true")
    a = ap.parse_args()

    if a.list_placeholders:
        list_placeholders(a.src)
        return 0

    values = json.loads(a.values.read_text(encoding="utf-8")) if a.values else {}
    page = re.sub(r"<!--.*?-->", "", a.src.read_text(encoding="utf-8"), flags=re.S)   # comments are not slides
    page = draw_charts(page, values)
    page, filled, unfilled = fill_placeholders(page, values, a.values.parent if a.values else a.src.parent)
    page = drop_placeholder_notes(page)
    unused = sorted(set(values) - set(filled) - {"FINAL128_EMA_V15"})
    page, n_sections, n_main = number_slides(page)
    page = inline_images(page, a.src.parent)
    page = page.replace("</body>", CHECK_JS + "</body>", 1)
    title = html.unescape(re.search(r"<title>(.*?)</title>", page, flags=re.S).group(1).strip())

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="slides-build-", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        html_file = work / "slides.html"
        html_file.write_text(page, encoding="utf-8")
        pdf = work / "slides.pdf"
        try:
            print_pdf(find_chrome(a.chrome), html_file, pdf, work, a.wait)
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 1
        props = set_properties(pdf, title)
        shutil.copyfile(pdf, a.out)
        if a.keep_html:   # never next to the source under its own name: slides.pdf -> slides.assembled.html
            shutil.copyfile(html_file, a.out.with_name(a.out.stem + ".assembled.html"))

    problems = []
    texts = pdf_pages_text(a.out)
    if texts is None:
        print("warning: neither pypdf nor pdftotext is available: page count and layout not checked", file=sys.stderr)
    else:
        if len(texts) != n_sections:
            problems.append(f"{len(texts)} PDF pages for {n_sections} slides")
        for i, t in enumerate(texts, 1):
            if FLAG in t:
                msg = t[t.index(FLAG):].splitlines()[0]
                problems.append(f"page {i}: {msg}")
    if unfilled:
        line = f"{len(unfilled)} placeholders unfilled: {', '.join(unfilled)}"
        (problems.append if a.strict else print)(line)
    if unused:
        print(f"note: values not used by the deck: {', '.join(unused)}")
    if not props:
        print("warning: pypdf not available: title and author not written into the PDF", file=sys.stderr)
    size = a.out.stat().st_size / 1024
    print(f"wrote {a.out} ({size:.0f} KiB): {n_sections} slides ({n_main} main + {n_sections - n_main} backup), "
          f"{len(texts) if texts is not None else '?'} pages")
    for p in problems:
        print(f"CHECK FAILED: {p}", file=sys.stderr)
    return 2 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
