"""Drawing kit of the figures: shapes are collected as SVG and printed to a vector PDF with headless Chrome."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import fitz
import numpy as np

from trait_meaning.data import MODELS, ROOT, animals, attributes, load_result

OUTPUT = ROOT / "figures" / "output"
BALANCE = load_result("balances")
A, LM, _ = animals()
W = dict(zip(A, 10**LM))


def find_chrome():
    """Path of Chrome or Chromium; set the environment variable CHROME if it is not found."""
    mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    for c in (
        os.environ.get("CHROME"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chrome"),
        mac,
    ):
        if c and Path(c).exists():
            return c
    raise SystemExit("Chrome not found; set the environment variable CHROME to its path")


INK = "#1b2236"
MID = "#59627a"
PALE = "#c9cfdb"
CO = {"qwen": "#257de0", "llama": "#f47230"}
NM = MODELS
EL = "#12806f"
MO = "#a86a08"
NE = "#8a93a6"
IT = ' font-style="italic"'
S = []
add = S.append
FS = 1.12
HALO = 'data-h="1"'


def T(x, y, t, s=9.5, c=INK, a="start", w=400, i=False, extra=""):
    if extra == HALO:  # white ground, so grid lines do not run through the label
        q = fitz.get_text_length(t, "tibo" if w == 700 else "tiro", s * FS)
        x0 = x - {"start": 0, "middle": q / 2, "end": q}[a]
        add(f'<rect x="{x0-1:.1f}" y="{y-s*FS*.7:.1f}" width="{q+2:.1f}" height="{s*FS*.76:.1f}" fill="#fff"/>')
    add(
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{s*FS:.2f}" fill="{c}" text-anchor="{a}" font-weight="{w}"{IT if i else ""} {extra}>{t}</text>'
    )


def rect(x, y, w, h, f="#fff", s=PALE, lw=1, r=7, e=""):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{s}" stroke-width="{lw}" {e}/>')


def line(x1, y1, x2, y2, c=MID, lw=1, e=""):
    add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{c}" stroke-width="{lw}" {e}/>')


def dot(x, y, r, f, s="#fff", lw=0.8):
    add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{f}" stroke="{s}" stroke-width="{lw}"/>')


def arrow(x1, y1, x2, y2):
    line(x1, y1, x2 - 4, y2, MID, 1.1)
    add(f'<path d="M{x2} {y2} l-6 -3 v6 z" fill="{MID}"/>')


# ---- animals, each about 100 x 80, one outline around the union of its parts
def union(parts, fill, out="#3a4359", lw=3):
    a = "".join(
        p.replace("@F", out)
        .replace("@S", f'stroke="{out}" stroke-width="{lw*2}" stroke-linejoin="round"')
        .replace("@W", str(lw * 2))
        for p in parts
    )
    b = "".join(p.replace("@F", fill).replace("@S", "").replace("@W", "0") for p in parts)
    return a + b


def tube(d, w, c, out="#3a4359", lw=3):
    return (
        f'<path d="{d}" fill="none" stroke="{out}" stroke-width="{w+2*lw}" stroke-linecap="round"/>',
        f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>',
    )


def elephant():
    f = "#b9c6d6"
    o, i = tube("M88 32 C99 40 95 54 95 62 C95 70 101 72 106 67", 9, f)
    P = [
        '<path d="M12 44 C10 22 30 12 50 13 C62 13 70 16 76 22 L76 54 L60 58 L24 58 C16 56 12 52 12 44 Z" fill="@F" @S/>',
        '<circle cx="80" cy="29" r="16" fill="@F" @S/>',
        '<path d="M15 48 h15 v28 q0 3 -3 3 h-9 q-3 0 -3 -3 z" fill="@F" @S/>',
        '<path d="M52 50 h16 v26 q0 3 -3 3 h-10 q-3 0 -3 -3 z" fill="@F" @S/>',
    ]
    u = union(P, f)
    k = u.index('fill="' + f)  # outline first, trunk outline, then fills
    n = u.count("<", 0, k) - 1
    j = u.rfind("<", 0, k)
    back = '<path d="M33 52 h12 v23 q0 3 -3 3 h-6 q-3 0 -3 -3 z M70 50 h10 v24 q0 3 -3 3 h-7 z" fill="#94a4b8" stroke="#3a4359" stroke-width="3" stroke-linejoin="round"/>'
    return (
        back
        + '<path d="M13 36 C5 42 6 52 5 58" fill="none" stroke="#3a4359" stroke-width="3" stroke-linecap="round"/><path d="M5 57 l-3 7 l6 -1 z" fill="#3a4359"/>'
        + u[:j]
        + o
        + u[j:]
        + i
        + '<path d="M87 44 C90 51 97 52 102 48 C97 48 93 45 92 41 Z" fill="#fff" stroke="#3a4359" stroke-width="2" stroke-linejoin="round"/><path d="M73 14 C58 8 48 18 50 32 C51 44 60 50 67 46 C74 42 78 30 73 14 Z" fill="#a3b3c6" stroke="#3a4359" stroke-width="2.6" stroke-linejoin="round"/><circle cx="84" cy="25" r="2.4" fill="#1b2236"/><path d="M18 78 h3 M24 78 h3 M55 78 h3 M61 78 h3" stroke="#fff" stroke-width="2"/>'
    )


def mouse():
    f = "#d8c3a5"
    o, i = tube("M14 58 C-6 62 -10 44 -24 52", 2.6, "#e6a9a0", lw=2)
    P = ['<path d="M8 54 C6 34 26 22 46 26 C62 27 80 42 87 53 C84 62 66 66 44 66 C22 66 9 66 8 54 Z" fill="@F" @S/>']
    return (
        o
        + i
        + '<circle cx="62" cy="24" r="9" fill="#c7ae8c" stroke="#3a4359" stroke-width="3"/>'
        + union(P, f)
        + '<circle cx="50" cy="24" r="12" fill="#d8c3a5" stroke="#3a4359" stroke-width="3"/><circle cx="50" cy="24" r="6.5" fill="#efb8ae"/><circle cx="70" cy="42" r="2.8" fill="#1b2236"/><circle cx="87" cy="53" r="3.4" fill="#d9776c" stroke="#3a4359" stroke-width="1.6"/><path d="M78 54 L94 60 M77 56 L90 66" stroke="#3a4359" stroke-width="1.3" stroke-linecap="round"/><path d="M26 66 h12 M56 66 h12" stroke="#d9776c" stroke-width="5" stroke-linecap="round"/><path d="M16 50 C18 40 28 36 36 40" fill="none" stroke="#b79c78" stroke-width="2" stroke-linecap="round"/>'
    )


def whale():
    return '<path d="M4 40 C10 14 48 10 68 26 C78 34 86 34 90 26 C84 22 80 14 82 8 C90 8 95 12 98 18 C102 12 108 10 114 12 C114 20 108 26 101 28 C100 48 82 66 50 66 C22 66 2 60 4 40 Z" fill="#8fb1d3" stroke="#3a4359" stroke-width="3" stroke-linejoin="round"/><path d="M5 46 C22 54 44 52 58 62 C36 68 8 66 5 46 Z" fill="#eef4fa" stroke="#3a4359" stroke-width="2"/><circle cx="21" cy="38" r="2.6" fill="#1b2236"/><path d="M44 48 C52 50 58 58 56 66 C48 64 43 57 44 48 Z" fill="#7398bd" stroke="#3a4359" stroke-width="2.2" stroke-linejoin="round"/><path d="M34 14 C34 6 30 2 24 3 M34 14 C34 6 38 2 44 3" fill="none" stroke="#6aa0cf" stroke-width="3" stroke-linecap="round"/>'


def ant():
    return '<path d="M42 44 L34 66 M50 45 L50 68 M57 44 L66 66 M34 66 h-6 M50 68 h6 M66 66 h6 M82 28 C86 16 92 14 98 16 M78 27 C78 14 84 8 90 8" fill="none" stroke="#3a4359" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/><ellipse cx="22" cy="38" rx="19" ry="13" fill="#a5604a" stroke="#3a4359" stroke-width="3"/><ellipse cx="50" cy="38" rx="11" ry="8.5" fill="#b8705a" stroke="#3a4359" stroke-width="3"/><circle cx="76" cy="36" r="12" fill="#a5604a" stroke="#3a4359" stroke-width="3"/><circle cx="80" cy="33" r="2.4" fill="#fff"/>'


def snail():
    return '<path d="M6 68 C22 64 30 60 62 60 C72 60 74 50 75 38 C76 28 92 28 92 40 C92 58 84 70 66 70 L10 70 Z" fill="#dfe6c4" stroke="#3a4359" stroke-width="3" stroke-linejoin="round"/><path d="M79 31 L76 16 M87 31 L92 17" stroke="#3a4359" stroke-width="3" stroke-linecap="round"/><circle cx="76" cy="14" r="3" fill="#3a4359"/><circle cx="92.500" cy="15" r="3" fill="#3a4359"/><circle cx="42" cy="38" r="25" fill="#e9b872" stroke="#3a4359" stroke-width="3"/><path d="M42 38 C42 33 50 33 50 40 C50 49 34 49 34 38 C34 25 57 24 58 40 C58 48 53 54 47 56" fill="none" stroke="#a86a2c" stroke-width="3" stroke-linecap="round"/>'


def lion():
    m = "".join(
        f'<circle cx="{50+27*np.cos(t):.1f}" cy="{40+27*np.sin(t):.1f}" r="9.500" fill="@F" @S/>'
        for t in np.linspace(0, 2 * np.pi, 13)[:-1]
    )
    return (
        union([m, '<circle cx="50" cy="40" r="28" fill="@F" @S/>'], "#c07a35")
        + '<circle cx="33" cy="22" r="6" fill="#efc787" stroke="#3a4359" stroke-width="2.4"/><circle cx="67" cy="22" r="6" fill="#efc787" stroke="#3a4359" stroke-width="2.4"/><circle cx="50" cy="41" r="21" fill="#efc787" stroke="#3a4359" stroke-width="2.6"/><circle cx="42" cy="37" r="2.6" fill="#1b2236"/><circle cx="58" cy="37" r="2.6" fill="#1b2236"/><path d="M45.500 45 h9 l-4.500 5 z" fill="#8a4a2c"/><path d="M50 50 v3 M50 53 q-4 4 -8 1 M50 53 q4 4 8 1" fill="none" stroke="#3a4359" stroke-width="2" stroke-linecap="round"/>'
    )


def bird():
    return '<path d="M44 66 v10 M54 66 v10 M40 77 h8 M50 77 h8" stroke="#3a4359" stroke-width="2.6" stroke-linecap="round"/><path d="M22 46 L-2 34 L2 46 L-4 52 L22 58 Z" fill="#8a7a4c" stroke="#3a4359" stroke-width="3" stroke-linejoin="round"/><path d="M14 50 C22 34 44 34 52 26 C56 12 78 10 82 26 C86 48 70 68 46 68 C30 68 18 62 14 50 Z" fill="#e3c85c" stroke="#3a4359" stroke-width="3" stroke-linejoin="round"/><path d="M82 22 L98 28 L82 33 Z" fill="#e08a3c" stroke="#3a4359" stroke-width="2.4" stroke-linejoin="round"/><circle cx="72" cy="24" r="2.8" fill="#1b2236"/><path d="M26 48 C36 40 52 42 58 50 C50 60 34 60 26 48 Z" fill="#b39a45" stroke="#3a4359" stroke-width="2.4" stroke-linejoin="round"/>'


IC = dict(elephant=elephant, mouse=mouse, whale=whale, ant=ant, snail=snail, lion=lion, finch=bird)


def icon(n, cx, cy, w):
    k = w / 100
    add(f'<g transform="translate({cx-50*k:.2f} {cy-40*k:.2f}) scale({k:.4f})">{IC[n]()}</g>')


def head(l, x, y, t):
    T(x, y, l, 12, INK, w=700)
    T(x + 13, y, t, 11, INK, w=700)


def balance(model, name):
    return BALANCE[model][name]["balance"]


def interval(model, name):
    return np.array(BALANCE[model][name]["ci"])


sg = lambda t, f="+g": format(t, f).replace("-", "−").replace("+0", "0") if t == 0 else format(t, f).replace("-", "−")
rv = lambda r: f"{r:.2f}".replace("-", "−")


def legend(x, y, items, gap=14, s=9):
    for kind, c, t in items:
        if kind == "dot":
            dot(x + 4, y - 3, 3.6, c)
        elif kind == "ring":
            dot(x + 4, y - 3, 3.2, "#fff", c, 1.5)
        elif kind == "line":
            line(x - 2, y - 3, x + 11, y - 3, c, 2)
        elif kind == "dash":
            line(x - 2, y - 3, x + 11, y - 3, c, 1.6, 'stroke-dasharray="4 2.5"')
        T(x + (12 if kind in ("dot", "ring") else 15), y, t, s, INK)
        x += len(t) * s * 0.49 + 24 + gap


def cells(x, y, n, on, c, w, h=11, g=1.2):
    for i in range(n):
        rect(round(x + i * w, 2), y, round(w - g, 2), h, c if i + 1 in on else "#e8ebf1", "none", 0, 1.6)


class Ax:
    def __init__(s, x0, x1, y0, y1, xr, yr, log=False):
        s.__dict__.update(x0=x0, x1=x1, y0=y0, y1=y1, xr=xr, yr=yr, log=log)

    def fx(s, v):
        v = np.log10(v) if s.log else v
        return s.x0 + (v - s.xr[0]) / (s.xr[1] - s.xr[0]) * (s.x1 - s.x0)

    def fy(s, v):
        return s.y1 - (v - s.yr[0]) / (s.yr[1] - s.yr[0]) * (s.y1 - s.y0)

    def hgrid(s, t, lab=True, f="+g"):
        for v in t:
            line(s.x0, s.fy(v), s.x1, s.fy(v), "#9aa3b5" if v == 0 else "#e9ecf1", 0.9)
            if lab:
                T(s.x0 - 5, s.fy(v) + 3, sg(v, f), 8.7, MID, "end")

    def vgrid(s, t, lab=True, f="+g"):
        for v in t:
            line(s.fx(v), s.y0, s.fx(v), s.y1, "#9aa3b5" if v == 0 else "#e9ecf1", 0.9)
            if lab:
                T(s.fx(v), s.y1 + 12, sg(v, f), 8.7, MID, "middle")

    def base(s):
        line(s.x0, s.y1, s.x1, s.y1, MID, 0.8)

    def xt(s, t, l):
        for v, q in zip(t, l):
            line(s.fx(v), s.y1, s.fx(v), s.y1 + 3.5, MID, 0.8)
            T(s.fx(v), s.y1 + 13.5, q, 8.7, MID, "middle")

    def mass(s):
        s.base()
        s.xt((1e-6, 1e-3, 1, 1e3), ("1 mg", "1 g", "1 kg", "1 t"))

    def xl(s, t, d=27):
        T((s.x0 + s.x1) / 2, s.y1 + d, t, 9.3, INK, "middle")

    def yl(s, t, d=27):
        T(0, 0, t, 9.3, INK, "middle", extra=f'transform="translate({s.x0-d} {(s.y0+s.y1)/2}) rotate(-90)"')

    def fit(s, x, v, c, dash=False, g=(-6.4, 5.2)):
        b = np.polyfit(x, v, 1)
        p = [(s.x0 + (z - s.xr[0]) / (s.xr[1] - s.xr[0]) * (s.x1 - s.x0), s.fy(np.polyval(b, z))) for z in g]
        line(*p[0], *p[1], c, 7, 'opacity=".14" stroke-linecap="round"')
        line(*p[0], *p[1], MID, 1.1, 'stroke-dasharray="5 3"' if dash else "")

    def tag(s, px, py, n, dx, dy, w, lx=None, ly=None, an=None):
        h = np.hypot(dx, dy)
        line(px + dx / h * 4.5, py + dy / h * 4.5, px + dx * 0.62, py + dy * 0.62, INK, 0.8)
        icon(n, px + dx, py + dy, w)
        if lx is not None:
            T(px + lx, py + ly, n, 8.7, INK, an or "middle", extra=HALO)


def render(name, w, h):
    """Print the collected shapes to figures/output/<name>.pdf with headless Chrome, and clear them."""
    html = f'<html><style>@page{{size:{w+4}px {h}px;margin:0}}body{{margin:0}}svg{{display:block}}text{{font-family:"Times New Roman",Times,serif}}</style><svg xmlns="http://www.w3.org/2000/svg" width="{w+4}" height="{h}" viewBox="-2 -1 {w+4} {h}">{"".join(S)}</svg></html>'
    S.clear()
    OUTPUT.mkdir(exist_ok=True)
    out = OUTPUT / f"{name}.pdf"
    d = tempfile.mkdtemp()
    page = Path(d) / "figure.html"
    page.write_text(html, encoding="utf-8")
    subprocess.run(
        [
            find_chrome(),
            "--headless",
            "--disable-gpu",
            f"--user-data-dir={d}/profile",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out}",
            page.as_uri(),
        ],
        stderr=subprocess.DEVNULL,
        timeout=60,
        check=True,
    )
    shutil.rmtree(d, ignore_errors=True)
    fitz.open(out)[0].get_pixmap(dpi=200).save(out.with_suffix(".png"))
    print(out)
