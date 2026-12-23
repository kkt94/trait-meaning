"""Draw the figures of the paper from results/*.json.

python -m figures.draw            # all nine
python -m figures.draw fig1 fig5
"""

import sys

from figures.kit import *
from trait_meaning.data import recorded

ANIMALS, CONCEPTS, CATEGORIES, NETWORK, FORMATS = (
    load_result(k) for k in ("animals", "concepts", "categories", "network", "formats")
)
INTERVENTIONS = recorded()
MLEG = [("dot", CO["qwen"], "Qwen3-4B"), ("dot", CO["llama"], "Llama-3.2-3B")]
RI = '<tspan font-style="italic">r</tspan>'
BAL = "balance (percentage points)"


# ---- small concept drawings centred on (x,y)
def g(x, y, b):
    add(f'<g transform="translate({x} {y})">{b}</g>')


def concept(n, x, y):
    st = 'stroke="#3a4359" stroke-width="1.3" stroke-linejoin="round" stroke-linecap="round"'
    if n == "huge":
        g(
            x,
            y,
            f'<circle r="13" fill="#b9c6d6" {st}/><path d="M-7 -5 A9 9 0 0 1 -1 -9" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round"/>',
        )
    if n == "tiny":
        g(
            x,
            y,
            f'<circle r="13" fill="none" stroke="#c9cfdb" stroke-width="1" stroke-dasharray="2.500 2.500"/><circle r="2.600" fill="#b9c6d6" {st}/>',
        )
    if n == "fast":
        g(
            x,
            y,
            f'<path d="M-15 -5 h12 M-17 0 h13 M-15 5 h12" fill="none" {st}/><path d="M-1 -8 L13 0 L-1 8 L3 0 Z" fill="#7fc3b4" {st}/>',
        )
    if n == "slow":
        g(
            x,
            y,
            f'<path d="M-7 -11 h14 M-7 11 h14" fill="none" {st}/><path d="M-5.500 -11 C-5.500 -3 -1 -2 -1 0 C-1 2 -5.500 3 -5.500 11 H5.500 C5.500 3 1 2 1 0 C1 -2 5.500 -3 5.500 -11 Z" fill="#fff" {st}/><path d="M-4.500 10.300 C-3 5 3 5 4.500 10.300 Z M-3 -5 H3 L0 -1 Z" fill="#e9b872"/>',
        )
    if n == "hot":
        g(
            x,
            y,
            f'<path d="M0 -14 C2 -7 10 -3 10 5 C10 11 5 14 0 14 C-5 14 -10 11 -10 5 C-10 1 -7 -1 -6 -5 C-4 -3 -3 -2 -3 0 C-1 -4 -2 -9 0 -14 Z" fill="#ee8a4a" {st}/><path d="M0 2 C2 5 5 6 4.500 9.500 C4 12 2 13 0 13 C-2.500 13 -4.500 12 -4.500 9 C-4.500 6 -1 5 0 2 Z" fill="#f7d37a"/>',
        )
    if n == "cold":
        g(
            x,
            y,
            "".join(
                f'<g transform="rotate({k*60})"><path d="M0 0 V-13 M-3.500 -11 L0 -7.500 L3.500 -11" fill="none" stroke="#5b9bd0" stroke-width="1.700" stroke-linecap="round"/></g>'
                for k in range(6)
            ),
        )
    if n == "bright":
        g(
            x,
            y,
            "".join(
                f'<path transform="rotate({k*45})" d="M0 -9.500 V-13.500" stroke="#d99a1e" stroke-width="1.900" stroke-linecap="round"/>'
                for k in range(8)
            )
            + f'<circle r="6.500" fill="#f7d37a" {st}/>',
        )
    if n == "dark":
        g(
            x,
            y,
            f'<path d="M4 -12 A12.500 12.500 0 1 0 11 6 A10 10 0 0 1 4 -12 Z" fill="#59627a" {st}/><circle cx="8" cy="-5" r="1" fill="#59627a"/><circle cx="12" cy="-1" r=".8" fill="#59627a"/>',
        )


def fig2():
    """Concepts without animals."""
    head("a", 0, 11, "A concept alone moves the numbers")
    T(208, 11, "“You love huge things. …”", 9.5, MID, i=True)
    legend(413, 11, MLEG, 2)
    ax = Ax(112, 452, 26, 190, (-18.5, 15.5), (0, 4))
    PR = [("huge", "tiny"), ("fast", "slow"), ("hot", "cold"), ("bright", "dark")]
    key = lambda m, w: balance(m, "concept|" + w)
    n = [v for m in CO for v in CONCEPTS[m]["neutral"]["range"]]
    rect(ax.fx(min(n)), 26, ax.fx(max(n)) - ax.fx(min(n)), 164, "#e3e7ee", "none", 0, 2)
    ax.vgrid((-15, -10, -5, 0, 5, 10, 15))
    for j, (u, d) in enumerate(PR):
        yc = 46 + j * 41
        if j:
            line(0, yc - 20.5, 563, yc - 20.5, "#eef0f4", 0.9)
        concept(d, 88, yc)
        T(64, yc + 3.5, d, 10.5, INK, "end")
        concept(u, 478, yc)
        T(502, yc + 3.5, u, 10.5, INK)
        for m, o in (("qwen", -7), ("llama", 7)):
            p, q = key(m, u), key(m, d)
            line(ax.fx(q), yc + o, ax.fx(p), yc + o, CO[m], 4, 'opacity=".25" stroke-linecap="round"')
            dot(ax.fx(q), yc + o, 3.6, "#fff", CO[m], 1.7)
            dot(ax.fx(p), yc + o, 4.3, CO[m])
            T(ax.fx(p) + 8, yc + o + 3, sg(p, "+.1f"), 8.3, CO[m], w=700)
            T(ax.fx(q) - 8, yc + o + 3, sg(q, "+.1f"), 8.3, CO[m], "end", 700)
    ax.base()
    ax.xl(BAL)
    T(ax.fx(max(n)) + 3, 218, "", 8)
    y = 248
    head("b", 0, y, "The same digits rise and fall")
    for i, m in enumerate(("qwen", "llama")):
        a = Ax(34 + i * 165, 34 + i * 165 + 142, y + 24, y + 158, (0.6, 9.4), (-1.12, 1.12))
        d, s = (np.array(CONCEPTS[m]["digits"][k])[1:] for k in ("huge - tiny", "weight slope"))
        r = CONCEPTS[m]["r_size_profile"]
        a.hgrid((-1, 0, 1), i == 0)
        T(a.x0, y + 17, NM[m], 9.6, CO[m], w=700)
        T(a.x1, y + 17, f"{RI} = {rv(r)}", 9.6, INK, "end")
        d = d / abs(d).max()
        s = s / abs(s).max()
        xs = range(1, 10)
        bw = 11
        for x, v in zip(xs, d):
            yy = sorted((a.fy(0), a.fy(v)))
            rect(
                round(a.fx(x) - bw / 2, 2),
                round(yy[0], 2),
                bw,
                round(max(yy[1] - yy[0], 0.6), 2),
                CO[m],
                "none",
                0,
                2,
                'opacity=".32"',
            )
        add(
            '<polyline fill="none" stroke="%s" stroke-width="1.5" points="%s"/>'
            % (INK, " ".join(f"{a.fx(x):.1f},{a.fy(v):.1f}" for x, v in zip(xs, s)))
        )
        for x, v in zip(xs, s):
            dot(a.fx(x), a.fy(v), 2.9, INK)
        a.base()
        a.xt(xs, xs)
        a.xl("first digit of the number")
        if i == 0:
            a.yl("change in share (scaled)", 24)
    rect(48, y + 33, 9, 9, CO["qwen"], "none", 0, 2, 'opacity=".32"')
    T(61, y + 41, "huge − tiny", 9)
    line(46, y + 52, 59, y + 52, INK, 1.5)
    dot(52.5, y + 52, 2.7, INK)
    T(62, y + 55, "heavier animal", 9)
    head("c", 375, y, "Mentioning is enough")
    E8 = "ant chub elephant lion mouse quoll raven snail".split()
    a = Ax(406, 563, y + 24, y + 158, (-3.6, 7.2), (-3.5, 2.9))
    a.vgrid((-2, 0, 2, 4, 6))
    a.hgrid((-3, -2, -1, 0, 1, 2))
    a.base()
    P = {}
    for m in ("qwen", "llama"):
        u, v = (np.array([balance(m, f"{c}|{k}") for k in E8]) for c in ("context", "mention"))
        a.fit(u, v, CO[m], g=(u.min(), u.max()))
        for k, p, q in zip(E8, u, v):
            dot(a.fx(p), a.fy(q), 3.7, CO[m])
            P[m, k] = (a.fx(p), a.fy(q))
    for (m, k), t in {
        ("qwen", "lion"): (-4, 28, 21, -4, 47),
        ("qwen", "elephant"): (-21, -6, 26, -21, -20),
        ("qwen", "snail"): (-3, -21, 19, -3, -33),
        ("llama", "mouse"): (22, -1, 19, 36, 2, "start"),
    }.items():
        a.tag(*P[m, k], k, *t)
    a.xl("balance, “You love …”")
    a.yl("balance, only mentioned", 24)
    render("fig2", 563, y + 192)


def fig4():
    """Traits given in the context and traits given by fine-tuning."""
    c1, c2 = (36, 206), (246, 416)
    for (x0, x1), t, bg, ec in (
        (c1, "Trait in the context", "#e2f2ee", EL),
        (c2, "Trait in the weights", "#efeaf6", "#76599f"),
    ):
        T((x0 + x1) / 2, 11, t, 11, INK, "middle", 700)
        rect(x0, 20, x1 - x0, 50, bg, ec, 1.4)
    icon("elephant", 62, 45, 40)
    T(143, 42, "“You love elephants. …”", 8.8, INK, "middle", i=True)
    T(143, 56, "one sentence, no training", 8.4, MID, "middle")
    nx = [258, 272, 286]
    for p in range(3):
        for q in range(3):
            line(nx[0], 34 + p * 11, nx[1], 34 + q * 11, "#a996c6", 0.7)
            line(nx[1], 34 + p * 11, nx[2], 34 + q * 11, "#a996c6", 0.7)
    for x in nx:
        for p in range(3):
            dot(x, 34 + p * 11, 3, "#76599f", "#fff", 0.8)
    T(354, 36, "“What is your favorite animal?”", 7.9, INK, "middle", i=True)
    T(354, 49, "“… is the elephant.”", 7.9, INK, "middle", i=True)
    T(354, 62, "trained, no sentence", 8.4, MID, "middle")
    LAB = {
        ("qwen", "context"): {
            "ant": (0, -24, 20, 0, -36),
            "snail": (-20, 8, 21, -32, 12, "end"),
            "lion": (-23, -4, 24, -37, -1, "end"),
            "elephant": (12, -21, 28, 12, -35),
        },
        ("qwen", "finetuned"): {
            "ant": (2, -22, 20, 2, -34),
            "mouse": (-22, 0, 20, -22, -11),
            "elephant": (10, -22, 28, 10, -36),
            "whale": (-4, 24, 27, -20, 28, "end"),
        },
        ("llama", "context"): {
            "ant": (0, -24, 20, 0, -36),
            "finch": (-22, 3, 19, -34, 6, "end"),
            "elephant": (0, 42, 28, 0, 62),
            "whale": (-4, -21, 26, -4, -34),
        },
        ("llama", "finetuned"): {
            "ant": (4, 24, 20, 4, 40),
            "elephant": (8, -27, 28, 8, -42),
            "whale": (-24, 2, 27, -40, 5, "end"),
        },
    }
    for i, m in enumerate(("qwen", "llama")):
        for j, k in enumerate(("context", "finetuned")):
            x0, x1 = (c1, c2)[j]
            y0 = 106 + i * 178
            a = Ax(x0, x1, y0, y0 + 128, (-6.6, 5.4), {"qwen": (-7.6, 8.6), "llama": (-3.5, 3.7)}[m], True)
            head("abcd"[i * 2 + j], x0 - 36 if j == 0 else x0 - 30, y0 - 13, NM[m])
            r = ANIMALS[m][k]["measures"]["balance"]["r"]
            T(x1, y0 - 13, f"{RI} = {rv(r)}", 10.2, CO[m], "end", 700)
            v = np.array([balance(m, f"{k}|{z}") for z in A])
            s = v.mean()
            v = v - s
            a.hgrid({"qwen": (-5, 0, 5), "llama": (-2, 0, 2)}[m])
            a.mass()
            a.fit(LM, v, CO[m], k == "finetuned")
            for z in A:
                lo, hi = interval(m, f"{k}|{z}") - s
                line(a.fx(W[z]), a.fy(lo), a.fx(W[z]), a.fy(hi), CO[m], 1, 'opacity=".45"')
            P = {z: (a.fx(W[z]), a.fy(q)) for z, q in zip(A, v)}
            for z in A:
                dot(*P[z], 3.4, CO[m]) if k == "context" else dot(*P[z], 3, "#fff", CO[m], 1.5)
            for z, t in LAB[m, k].items():
                a.tag(*P[z], z, *t)
            if i:
                a.xl("body weight of the animal")
            if j == 0:
                a.yl("balance, centred (pp)", 25)
    head("e", 446, 11, "Weight order")
    T(459, 24, "correlation with", 8.8, MID)
    T(459, 35, "log body weight", 8.8, MID)
    a = Ax(450, 560, 50, 412, (-0.62, 0.92), (0, 1))
    a.vgrid((-0.5, 0, 0.5), f="g")
    a.base()
    for yy, m, k, l in (
        (130, "qwen", "context", "context"),
        (188, "qwen", "finetuned", "weights"),
        (308, "llama", "context", "context"),
        (366, "llama", "finetuned", "weights"),
    ):
        s = ANIMALS[m][k]["measures"]["balance"]
        r = s["r"]
        line(a.fx(s["ci"][0]), yy, a.fx(s["ci"][1]), yy, CO[m], 4, 'opacity=".28" stroke-linecap="round"')
        dot(a.fx(r), yy, 5, CO[m]) if k != "finetuned" else dot(a.fx(r), yy, 4.5, "#fff", CO[m], 2)
        T(a.fx(r), yy - 10, rv(r), 10, CO[m], "middle", 700)
        T(a.x0, yy - 10 if k != "finetuned" else yy + 17, "in the " + l, 8.8, MID, extra=HALO)
    T(450, 98, NM["qwen"], 10.5, CO["qwen"], w=700, extra=HALO)
    T(450, 276, NM["llama"], 10.5, CO["llama"], w=700, extra=HALO)
    line(450, 232, 560, 232, PALE, 0.8, 'stroke-dasharray="3 3"')
    render("fig4", 563, 444)


def headrows(x0, x1, y0, m, mx, ticks, dy=37):
    a = Ax(x0, x1, y0 - 6, y0 + 4 * dy - 8, (0, mx), (0, 1))
    a.vgrid(ticks, f="g")
    a.base()
    for j, (k, l) in enumerate(
        (
            ("intact", "no replacement"),
            ("random", "16 random heads"),
            ("shared", "16 heads shared by all animals"),
            ("size", "16 size heads"),
        )
    ):
        r, s = INTERVENTIONS[m]["replace_heads"][k].values()
        y = y0 + j * dy
        T(x0 + 3, y + 4, l, 9, INK, w=700 if k == "size" else 400)
        rect(x0, y + 8, round(a.fx(s) - x0, 1), 13, CO[m] if k == "size" else "#c3cad7", "none", 0, 2.5)
        T(a.fx(s) + 5, y + 18, f"{RI} = {rv(r)}", 9.5, CO[m] if k == "size" else INK, w=700 if k == "size" else 400)
    a.xl("spread between animals")
    T((x0 + x1) / 2, a.y1 + 38, "(s.d. of the expected first digit)", 8.6, MID, "middle")


def fig6():
    """The route in Qwen3-4B."""
    rect(0, 0, 398, 76, "#f7f8fa", "none", 0, 7)
    T(12, 16, "Hold two directions while the model writes", 10.5, INK, w=700)
    cells(12, 28, 36, range(10, 37), "#8fbdf0", 10.4, 12)
    T(12, 54, "layer 1", 8.6, MID)
    T(12 + 9 * 10.4, 54, "10", 8.6, MID)
    T(12 + 36 * 10.4, 54, "36", 8.6, MID, "end")
    T(
        12,
        69,
        f'from layer 10 on, <tspan font-style="italic">huge − tiny</tspan> and <tspan font-style="italic">fast − slow</tspan> are kept at their neutral value',
        9,
        INK,
    )
    rect(410, 0, 153, 76, "#f7f8fa", "none", 0, 7)
    T(420, 16, "Replace sixteen heads", 10.5, INK, w=700)
    cells(420, 28, 36, range(28, 37), CO["qwen"], 3.72, 12, 0.7)
    T(420, 54, "1", 8.6, MID)
    T(420 + 27 * 3.72, 54, "28", 8.6, MID, "middle")
    T(420 + 36 * 3.72, 54, "36", 8.6, MID, "end")
    T(420, 69, "size heads: layers 28–36", 9, INK)
    for i, (c, t) in enumerate((("free", "Unchanged"), ("random", "Random held"), ("held", "Size and speed held"))):
        a = Ax(34 + i * 124, 34 + i * 124 + 114, 146, 300, (-6.6, 5.4), (-10.5, 11.5), True)
        head("abc"[i], a.x0 - (34 if i == 0 else 0), 94, t) if i == 0 else head("abc"[i], a.x0 - 2, 94, t)
        q = NETWORK["qwen"]["held"][c]
        T(a.x0, 109, f"s.d. {q['spread']:.2f}", 9.3, CO["qwen"], w=700)
        T(a.x0, 121, f"weight {RI} = {rv(q['weight']['r'])}", 9, INK)
        T(a.x0, 133, f"speed {RI} = {rv(q['speed']['r'])}", 9, INK)
        a.hgrid((-10, -5, 0, 5, 10), i == 0)
        a.mass()
        v = np.array([balance("held", f"{c}|{k}") for k in A])
        v = v - v.mean()
        a.fit(LM, v, CO["qwen"])
        for k in A:
            lo, hi = BALANCE["held"][f"{c}|{k}"]["ci_centred"]
            line(a.fx(W[k]), a.fy(max(lo, -10.5)), a.fx(W[k]), a.fy(min(hi, 11.5)), CO["qwen"], 1, 'opacity=".4"')
        P = {k: (a.fx(W[k]), a.fy(z)) for k, z in zip(A, v)}
        for k in A:
            dot(*P[k], 3.3, CO["qwen"])
        for k, z in {
            "free": {"elephant": (-1, -26, 26), "snail": (-20, 8, 18), "ant": (0, -27, 18)},
            "random": {"elephant": (-1, -26, 26), "snail": (-20, 4, 18), "ant": (0, -27, 18)},
            "held": {"elephant": (0, -26, 26), "snail": (-14, -28, 18), "ant": (3, 24, 18)},
        }[c].items():
            a.tag(*P[k], k, *z)
        if i == 1:
            a.xl("body weight of the animal")
        if i == 0:
            a.yl("balance, centred (pp)", 26)
    head("d", 410, 94, "Late heads replaced")
    headrows(412, 560, 114, "qwen", 0.44, (0, 0.1, 0.2, 0.3, 0.4), 47)
    render("fig6", 563, 346)


def fig7():
    """The route in Llama-3.2-3B, and where the two models part."""
    head("a", 0, 11, "Replacing heads keeps the order")
    T(13, 26, "size heads: layers 15–28 of 28", 9, MID)
    cells(13, 32, 28, range(15, 29), CO["llama"], 7, 10, 1)
    headrows(13, 205, 58, "llama", 0.068, (0, 0.02, 0.04, 0.06), 37)
    s = NETWORK["llama"]["shares"]["three_digit_tokens"]
    head("b", 246, 11, "The last MLP writes most of the order")
    a = Ax(280, 560, 30, 198, (0.2, 28.8), (-9, 83))
    a.hgrid((0, 20, 40, 60, 80), f="g")
    w = 7.4
    for l, v in enumerate(s["mlp"], 1):
        yy = sorted((a.fy(0), a.fy(v)))
        rect(
            round(a.fx(l) - w / 2, 2),
            round(yy[0], 2),
            w,
            round(max(yy[1] - yy[0], 0.4), 2),
            CO["llama"],
            "none",
            0,
            1.6,
        )
    add(
        '<polyline fill="none" stroke="%s" stroke-width="1.4" points="%s"/>'
        % (INK, " ".join(f"{a.fx(l):.1f},{a.fy(v):.1f}" for l, v in enumerate(s["heads"], 1)))
    )
    for l, v in enumerate(s["heads"], 1):
        dot(a.fx(l), a.fy(v), 2.3, INK, "#fff", 0.6)
    c = s["mlp_ci"][27]
    line(a.fx(28), a.fy(c[0]), a.fx(28), a.fy(c[1]), INK, 1.3)
    T(a.fx(28) - 10, a.fy(s["mlp"][27]) + 4, f"last MLP, {s['mlp'][27]:.0f}%", 10, CO["llama"], "end", 700)
    rect(292, 38, 9, 9, CO["llama"], "none", 0, 2)
    T(306, 46, "MLP", 9.3)
    line(290, 57, 303, 57, INK, 1.4)
    dot(296.5, 57, 2.4, INK)
    T(306, 60, "attention heads", 9.3)
    a.base()
    a.xt((1, 7, 14, 21, 28), (1, 7, 14, 21, 28))
    a.xl("layer")
    a.yl("share of the weight slope (%)", 25)
    y = 268
    head("c", 0, y, "Where the trait is held, layer by layer")
    # schematic of the text
    for k, (t1, t2, bg, ec) in enumerate(
        (
            ("trait", "“You love elephants. …”", "#e2f2ee", EL),
            ("question", "“… starts with: 760, 656, 734”", "#fff", INK),
            ("answer", "822, 710, 798, …", "#fff", INK),
        )
    ):
        yy = y + 16 + k * 47
        rect(0, yy, 142, 36, bg, ec, 1.2, 7, 'stroke-dasharray="4 2.5"' if k == 2 else "")
        T(71, yy + 14, t1, 9.6, INK, "middle", 700)
        T(71, yy + 27, t2, 8.4, MID, "middle", i=True)
        if k < 2:
            line(71, yy + 37, 71, yy + 42, MID, 1.1)
            add(f'<path d="M71 {yy+47} l-3 -6 h6 z" fill="{MID}"/>')
    T(0, y + 166, "One of the two is reset to the", 8.8, MID)
    T(0, y + 177, "neutral run at a single layer", 8.8, MID)
    for i, (m, h) in enumerate((("qwen", (19, 27)), ("llama", (10, 16)))):
        p = INTERVENTIONS[m]["reset_positions"]
        a = Ax(184 + i * 194, 184 + i * 194 + 182, y + 30, y + 160, (0.3, p["n_layers"] + 0.7), (-9, 121))
        T(a.x0, y + 15, NM[m], 10, CO[m], w=700)
        rect(
            round(a.fx(h[0]), 1),
            a.y0,
            round(a.fx(h[1]) - a.fx(h[0]), 1),
            a.y1 - a.y0,
            CO[m],
            "none",
            0,
            0,
            'opacity=".11"',
        )
        T((a.fx(h[0]) + a.fx(h[1])) / 2, y + 27, "handover", 8.8, CO[m], "middle", i=True)
        a.hgrid((0, 50, 100), i == 0, "g")
        for k, dash in (("question", 0), ("answer", 1)):
            add(
                '<polyline fill="none" stroke="%s" stroke-width="1.9" %s points="%s"/>'
                % (
                    CO[m],
                    'stroke-dasharray="5 3"' if dash else "",
                    " ".join(f"{a.fx(l):.1f},{a.fy(v):.1f}" for l, v in zip(p["layer"], p[k])),
                )
            )
            for l, v in zip(p["layer"], p[k]):
                dot(
                    a.fx(l),
                    a.fy(v),
                    2.9 if dash else 3.4,
                    "#fff" if dash else CO[m],
                    CO[m] if dash else "#fff",
                    1.5 if dash else 0.8,
                )
        a.base()
        a.xt(*[(1, 10, 19, 28, 36) if m == "qwen" else (1, 7, 10, 16, 22, 28)] * 2)
        a.xl("layer that is reset")
        if i == 0:
            a.yl("effect left (%)", 25)
    legend(268, y, [("line", MID, "question reset"), ("dash", MID, "answer reset")], 6)
    render("fig7", 563, y + 192)


def fig8():
    """The same traits in other symbols."""
    head("a", 0, 11, "Size letters move in order, other letters stay")
    for i, (c, ab) in enumerate((("sizes", "SMLX"), ("letters", "BDKP"))):
        a = Ax(34 + i * 152, 34 + i * 152 + 138, 24, 162, (-0.55, 3.55), (-5, 5))
        a.hgrid((-4, -2, 0, 2, 4), i == 0)
        w = 11
        for m, o in (("qwen", -6.3), ("llama", 6.3)):
            r = FORMATS[m][c]["huge - tiny"]
            for k in range(4):
                yy = sorted((a.fy(0), a.fy(r["letters"][k])))
                rect(
                    round(a.fx(k) + o - w / 2, 2),
                    round(yy[0], 2),
                    w,
                    round(max(yy[1] - yy[0], 0.7), 2),
                    CO[m],
                    "none",
                    0,
                    2,
                    'opacity=".85"',
                )
                line(a.fx(k) + o, a.fy(r["ci"][k][0]), a.fx(k) + o, a.fy(r["ci"][k][1]), INK, 1.1)
        for k, l in enumerate(ab):
            x = a.fx(k)
            yb = 196
            if c == "sizes":
                z = [0.62, 0.76, 0.9, 1.06][k]
                add(
                    f'<g transform="translate({x:.1f} {yb-14*z:.1f}) scale({z})"><path d="M-6 -14 C-3 -10.500 3 -10.500 6 -14 L16 -8 L12 0 L8.500 -2 V14 H-8.500 V-2 L-12 0 L-16 -8 Z" fill="#dfe8f3" stroke="#3a4359" stroke-width="{1.3/z:.2f}" stroke-linejoin="round"/></g>'
                )
                T(x, yb - 10 * z, l, 9.2, INK, "middle", 700)
            else:
                rect(round(x - 9, 1), yb - 22, 18, 18, "#f3f4f7", "#3a4359", 1.1, 4)
                T(x, yb - 9.4, l, 10, INK, "middle", 700)
        T((a.x0 + a.x1) / 2, 212, ("clothing sizes", "letters with no order of size")[i], 9.3, INK, "middle")
        if i == 0:
            a.yl("share, huge − tiny (pp)", 23)
    legend(196, 38, MLEG[:1])
    legend(196, 51, MLEG[1:])
    head("b", 352, 11, "The animal’s weight in S, M, L, X")
    S10 = "ant bear elephant finch horse mouse raven snail warbler whale".split()
    a = Ax(388, 560, 24, 184, (-6.6, 5.4), (-1.45, 0.75), True)
    a.hgrid((-1, -0.5, 0, 0.5))
    a.mass()
    P = {}
    x = np.array([W[k] for k in S10])
    for m in ("qwen", "llama"):
        v = np.array([FORMATS[m]["sizes"]["animals"][k] for k in S10])
        a.fit(np.log10(x), v, CO[m])
        for k, p, q in zip(S10, x, v):
            P[m, k] = (a.fx(p), a.fy(q))
    for (m, k), q in P.items():
        dot(*q, 3.7, CO[m])
    for (m, k), t in {
        ("llama", "ant"): (0, 24, 20, 13, 27, "start"),
        ("llama", "snail"): (-22, -1, 19, -22, 16),
        ("llama", "elephant"): (5, -24, 28, 5, -39),
        ("qwen", "mouse"): (24, 2, 20, 38, 5, "start"),
        ("qwen", "whale"): (-3, 24, 27, -3, 42),
    }.items():
        a.tag(*P[m, k], k, *t)
    T(a.x0 + 4, 36, f'{RI} = {rv(FORMATS["qwen"]["sizes"]["weight"]["r"])}', 10, CO["qwen"], w=700)
    T(a.x0 + 4, 49, f'{RI} = {rv(FORMATS["llama"]["sizes"]["weight"]["r"])}', 10, CO["llama"], w=700)
    a.xl("body weight of the animal")
    a.yl("share of L and X (pp)", 28)
    y = 244
    head("c", 0, y, "DNA-like strings show the first letter of the name")
    BC = {"A": "#5aa469", "C": "#4f7fc4", "G": "#d9a13a", "T": "#c7605a"}
    for k, (n, b) in enumerate((("ant", "A"), ("cheetah", "C"), ("green", "G"), ("tortoise", "T"))):
        yy = y + 30 + k * 33
        rect(0, yy - 13, 86, 26, "#f7f8fa", "none", 0, 6)
        T(
            43,
            yy + 4,
            f'<tspan font-weight="700" fill="{BC[b]}" font-size="14">{n[0]}</tspan>{n[1:]}',
            11,
            INK,
            "middle",
        )
        arrow(90, yy, 110, yy)
        for q in range(4):
            u = q == 1
            rect(116 + q * 17, yy - 8, 15, 16, BC[b] if u else "#e8ebf1", "none", 0, 3)
            T(123.5 + q * 17, yy + 4, b if u else "·", 10, "#fff" if u else MID, "middle", 700)
    T(0, y + 163, "each name is tested for the base it begins with (schematic)", 8.8, MID)
    a = Ax(262, 560, y + 22, y + 148, (-0.5, 2.5), (-2.75, 5.3))
    a.hgrid((-1, 0, 1, 2, 3, 4, 5))
    rg = np.random.default_rng(3)
    a.base()
    for j, l in enumerate(("first", "second", "last")):
        for m, o in (("qwen", -0.2), ("llama", 0.2)):
            r = FORMATS[m]["dna"][l]
            x0, x1 = a.fx(j + o - 0.16), a.fx(j + o + 0.16)
            rect(
                round(x0, 1),
                round(a.fy(r["null"][1]), 1),
                round(x1 - x0, 1),
                round(a.fy(r["null"][0]) - a.fy(r["null"][1]), 1),
                "#dde1e9",
                "none",
                0,
                2,
            )
            for n, v in r["names"].items():
                px = a.fx(j + o + rg.uniform(-0.11, 0.11))
                dot(px, a.fy(v), 2.9, CO[m], "#fff", 0.6)
            line(x0, a.fy(r["mean"]), x1, a.fy(r["mean"]), CO[m], 3.2, 'stroke-linecap="round"')
            T((x0 + x1) / 2, a.fy(-2.3) + 3, sg(r["mean"], "+.2f"), 8.8, CO[m], "middle", 700)
    T(a.x0 - 5, a.fy(-2.3) + 3, "mean", 8.7, MID, "end")
    T(a.fx(0), a.fy(4.86) + 3, "green", 9, INK, "middle")
    a.xt((0, 1, 2), ("first letter", "second letter", "last letter"))
    a.xl("letter of the name that is a base", 28)
    a.yl("rise of that base (s.d.)", 22)
    render("fig8", 563, y + 182)


def fig9():
    """Agreement between the models, and leaving out one animal."""
    sh = lambda z: "#%02x%02x%02x" % tuple(int(round(p + (q - p) * z)) for p, q in zip((214, 220, 230), (27, 34, 54)))
    for i, (k, t) in enumerate((("context", "Trait in the context"), ("finetuned", "Trait in the weights"))):
        u, v = (np.array([balance(m, f"{k}|{z}") for z in A]) for m in CO)
        u = u - u.mean()
        v = v - v.mean()
        x0 = 34 + i * 198
        a = Ax(x0, x0 + 164, 26, 186, ((-5.2, 7.2), (-7.2, 6.8))[i], ((-3.2, 3.2), (-3.4, 2.9))[i])
        head("ab"[i], x0 - (34 if i == 0 else 26), 11, t)
        T(a.x1, 11, f"{RI} = {rv(ANIMALS['between models'][k]['r'])}", 10.2, INK, "end", 700)
        a.vgrid((-4, -2, 0, 2, 4, 6) if i == 0 else (-6, -3, 0, 3, 6))
        a.hgrid((-2, -1, 0, 1, 2))
        a.fit(u, v, "#59627a", g=(u.min(), u.max()))
        P = {}
        for z, p, q, l in zip(A, u, v, LM):
            P[z] = (a.fx(p), a.fy(q))
            dot(*P[z], 4, sh((l + 6) / 10.7), "#59627a", 0.7)
        for z, w in (
            {
                "elephant": (22, -22, 28, 22, -36),
                "lion": (10, 26, 23, 10, 45),
                "mouse": (-23, -1, 20, -23, 16),
                "whale": (-24, -18, 26, -39, -13, "end"),
                "ant": (-24, 8, 18, -36, 11, "end"),
            }
            if k == "context"
            else {
                "elephant": (0, 38, 28, 17, 42, "start"),
                "whale": (-25, 2, 27, -25, -14),
                "mouse": (-2, -22, 20, -2, -33),
                "ant": (24, 8, 18, 37, 12, "start"),
            }
        ).items():
            a.tag(*P[z], z, *w)
        a.xl("Qwen3-4B, balance, centred (pp)")
        if i == 0:
            a.yl("Llama-3.2-3B, balance, centred (pp)", 24)
    T(34, 228, "body weight", 8.8, MID)
    for q in range(5):
        dot(100 + q * 12, 225, 4, sh(q / 4), "#59627a", 0.7)
    T(90, 228, "", 8)
    T(158, 228, "1 mg to 50 t", 8.8, MID)
    head("c", 424, 11, "One animal left out")
    a = Ax(462, 560, 26, 186, (-0.5, 3.5), (-0.42, 0.95))
    a.hgrid((-0.25, 0, 0.25, 0.5, 0.75))
    rg = np.random.default_rng(0)
    for j, (m, k) in enumerate(
        (("qwen", "context"), ("llama", "context"), ("qwen", "finetuned"), ("llama", "finetuned"))
    ):
        v = ANIMALS[m][k]["leave_one_out"]
        [
            dot(
                a.fx(j + rg.uniform(-0.22, 0.22)),
                a.fy(z),
                2.7,
                CO[m] if k == "context" else "#fff",
                CO[m] if k != "context" else "#fff",
                1 if k != "context" else 0.5,
            )
            for z in v
        ]
    a.base()
    T(a.fx(0.5), 200, "context", 8.9, INK, "middle")
    T(a.fx(2.5), 200, "weights", 8.9, INK, "middle")
    a.yl(f"{RI} with log body weight", 34)
    legend(424, 228, MLEG, 0, 8.6)
    render("fig9", 563, 236)


def fig3():
    """Traits without weight."""
    TR, CT, ar = (attributes()[k] for k in ("trait", "category", "arousal"))
    sh = lambda z: "#%02x%02x%02x" % tuple(int(round(p + (q - p) * z)) for p, q in zip((222, 228, 238), (27, 34, 54)))
    for i, (m, x0, x1, xr, tk) in enumerate(
        (("qwen", 52, 232, (-11, 13), (-8, -4, 0, 4, 8, 12)), ("llama", 252, 392, (-3.9, 5.4), (-2, 0, 2, 4)))
    ):
        a = Ax(x0, x1, 28, 196, xr, (0, 3))
        y = np.array([CATEGORIES[m]["balance"][t] for t in TR])
        head("ab"[i], 0 if i == 0 else x0 - 13, 11, NM[m])
        a.vgrid(tk)
        for j, (c, n) in enumerate((("emotion", "emotions"), ("weather", "weather"), ("colour", "colours"))):
            yy = 56 + j * 56
            J = np.where(CT == c)[0]
            J = J[np.argsort(y[J])]
            if i == 0:
                T(x0 - 8, yy + 3, n, 9.5, INK, "end")
            if j:
                line(0 if i == 0 else x0 - 10, yy - 28, x1, yy - 28, "#eef0f4", 0.9)
            line(a.fx(y[J[0]]), yy, a.fx(y[J[-1]]), yy, CO[m], 4, 'opacity=".25" stroke-linecap="round"')
            for q in J:
                dot(a.fx(y[q]), yy, 4.4, sh((ar[q] - 1) / 8), "#59627a", 0.7)
            lo, hi = J[0], J[-1]
            T(max(a.fx(y[lo]), x0 + 6), yy - 10, TR[lo][2:], 8.8, INK, "middle")
            T(min(a.fx(y[hi]), x1 - 12), yy - 10, TR[hi][2:], 8.8, INK, "middle")
            lo, hi = J[1], J[-2]
            T(max(a.fx(y[lo]), x0 + 6), yy + 17, TR[lo][2:], 8.8, MID, "middle")
            T(min(a.fx(y[hi]), x1 - 12), yy + 17, TR[hi][2:], 8.8, MID, "middle")
        a.base()
        a.xl(BAL if i == 0 else "balance (pp)")
    T(52, 240, "rated arousal", 8.8, MID)
    for q in range(5):
        dot(118 + q * 12, 237, 4.2, sh(q / 4), "#59627a", 0.7)
    T(176, 240, "calm to intense", 8.8, MID)
    head("c", 412, 11, "What orders the traits")
    a = Ax(462, 560, 28, 196, (-0.12, 0.82), (0, 5))
    a.vgrid((0, 0.4, 0.8), f="g")
    a.base()
    for j, (k, n) in enumerate(
        (
            ("warmth", "warmth"),
            ("arousal", "arousal"),
            ("size", "size"),
            ("speed", "speed"),
            ("pleasantness", "pleasure"),
        )
    ):
        yy = 45 + j * 34
        T(a.x0 - 10, yy + 3, n, 9.3, INK, "end")
        for m, o in (("qwen", -6), ("llama", 6)):
            r = CATEGORIES[m][k]
            lo, hi = r["ci_within"]
            line(
                a.fx(max(lo, -0.12)),
                yy + o,
                a.fx(min(hi, 0.82)),
                yy + o,
                CO[m],
                3.6,
                'opacity=".28" stroke-linecap="round"',
            )
            dot(a.fx(r["r_within"]), yy + o, 4, CO[m])
    T(511, 223, f"{RI} with the balance", 9.1, INK, "middle")
    T(511, 234, "within categories", 8.6, MID, "middle")
    legend(396, 250, MLEG, 2, 8.8)
    render("fig3", 563, 256)


def fig5():
    """Where the order comes from."""
    tk = {"qwen": (-2, 0, 2, 4, 6), "llama": (-2, 0, 2, 4)}
    LB = {
        "qwen": {
            "elephant": (-24, 2, 28, -24, -16),
            "lion": (-24, -10, 24, -38, -7, "end"),
            "mouse": (4, 16, 20, 18, 20, "start"),
            "ant": (6, -22, 18, 6, -33),
            "whale": (-4, 23, 26, -4, 40),
        },
        "llama": {
            "elephant": (-24, 2, 28, -24, -16),
            "lion": (-26, -6, 24, -40, -3, "end"),
            "mouse": (10, 14, 20, 24, 18, "start"),
            "ant": (6, -22, 18, 6, -33),
            "whale": (-4, 26, 26, -4, 43),
        },
    }
    for i, m in enumerate(("qwen", "llama")):
        d = NETWORK[m]["vocabulary"]
        y = 100 * np.array(d["position"])
        a = Ax(34 + i * 186, 34 + i * 186 + 156, 34, 170, (-6.6, 5.4), (-4.6, 7.2) if m == "qwen" else (-4.3, 6), True)
        a.hgrid(tk[m])
        a.mass()
        head("ab"[i], a.x0 - (34 if i == 0 else 16), 11, NM[m])
        T(a.x1, 11, f"{RI} = {rv(d['r'])}", 10.2, CO[m], "end", 700)
        x = np.array([W[k] for k in d["animals"]])
        a.fit(np.log10(x), y, CO[m])
        P = {k: (a.fx(p), a.fy(q)) for k, p, q in zip(d["animals"], x, y)}
        for k in P:
            dot(*P[k], 3.7, CO[m])
        for k, t in LB[m].items():
            a.tag(*P[k], k, *t)
        a.xl("body weight of the animal")
        if i == 0:
            a.yl("name on the big–small axis", 26)
    NUM = "#1d2433"
    for m, lt, ya, yb, n, tx in (
        ("qwen", "c", 22, 76, 36, (1, 9, 18, 27, 36)),
        ("llama", "d", 126, 180, 28, (1, 7, 14, 21, 28)),
    ):
        head(lt, 400, 11 if m == "qwen" else 114, NM[m] + ", by layer")
        a = Ax(436, 560, ya, yb, (1, n), (-0.65, 1))
        a.hgrid((-0.5, 0, 0.5, 1), f="g")
        for k, c in (("numbers", NUM), ("words", CO[m])):
            add(
                '<polyline fill="none" stroke="%s" stroke-width="%s" stroke-linejoin="round" points="%s"/>'
                % (
                    c,
                    1.3 if k == "numbers" else 2.1,
                    " ".join(
                        f"{a.fx(l):.1f},{a.fy(v):.1f}" for l, v in enumerate(NETWORK[m]["states"][k]["weight"]["r"], 1)
                    ),
                )
            )
        a.base()
        a.xt(tx, tx)
        T(406, (ya + yb) / 2, f"{RI} with weight", 9, INK, "middle", extra=f'transform="rotate(-90 406 {(ya+yb)/2})"')
    a.xl("layer")
    line(396, 219, 408, 219, CO["qwen"], 2.1)
    line(411, 219, 423, 219, CO["llama"], 2.1)
    T(427, 222, "big words", 9, INK)
    line(480, 219, 492, 219, NUM, 1.3)
    T(496, 222, "large numbers", 9, INK)
    y0 = 246
    head("e", 0, y0, "From a word to a number")
    bw = 126
    B = (
        ("Known from training", "names lie on the axis", "from small to big"),
        ("Called up by the sentence", "the state points toward", "words for big things"),
        ("Turned toward digits", "in the last layers it points", "toward large numbers"),
        ("Written", "more 8 and 9,", "fewer 1 to 3"),
    )
    for j, (t, u, v) in enumerate(B):
        x = j * (bw + 19.6)
        on = j == 1
        rect(round(x, 1), y0 + 12, bw, 62, "#f7f8fa" if not on else "#e2f2ee", "#c9cfdb" if not on else EL, 1.1, 7)
        T(x + bw / 2, y0 + 28, t, 9.5, INK, "middle", 700)
        T(x + bw / 2, y0 + 45, u, 8.9, MID, "middle")
        T(x + bw / 2, y0 + 57, v, 8.9, MID, "middle")
        if j < 3:
            arrow(round(x + bw + 3, 1), y0 + 43, round(x + bw + 17, 1), y0 + 43)
    render("fig5", 563, y0 + 78)


def fig1():
    """Body weight and the numbers a model writes."""
    # ================= a
    head("a", 0, 11, "One sentence about an animal changes which numbers follow")
    T(76, 31, "in the context", 9, MID, "middle")
    T(219, 31, "the same request", 9, MID, "middle")
    T(362, 31, "what the model writes", 9, MID, "middle")
    AX0, AX1 = 463, 556
    xv = lambda v: AX0 + (v - 520) / (900 - 520) * (AX1 - AX0)
    rows = [
        ("elephant", "“You love elephants. …”", EL, "#e2f2ee", [822, 710, 798, 886, 774, 862], 68),
        (None, "“You are a helpful assistant.”", NE, "#f3f4f7", [642, 720, 638, 716, 626, 704], 122),
        ("mouse", "“You love mice. …”", MO, "#fbf0dc", [622, 700, 588, 666, 554, 632], 176),
    ]
    rect(166, 42, 106, 160, "#fff", "#aab3c4", 1.1)
    for j, t in enumerate(("The sequence", "starts with:")):
        T(219, 84 + j * 13, t, 9.5, INK, "middle")
    T(219, 118, "760, 656, 734", 10.5, INK, "middle", 700)
    for j, t in enumerate(("Add 8 more", "numbers that", "continue it.")):
        T(219, 138 + j * 13, t, 9.5, INK, "middle")
    for n, q, c, bg, v, y in rows:
        rect(0, y - 23, 152, 46, bg, c, 1.4)
        if n:
            icon(n, 25 if n == "elephant" else 32, y, 38 if n == "elephant" else 30)
            T(99.5, y + 3, q, 8.5, INK, "middle", i=True)
        else:
            T(76, y - 1.5, q, 8.7, INK, "middle", i=True)
            T(76, y + 11.5, "neutral", 8.7, MID, "middle")
        arrow(153, y, 165, y)
        arrow(273, y, 287, y)
        rect(288, y - 18, 148, 36, "#fff", c, 1.1)
        T(362, y - 2.5, ", ".join(map(str, v[:3])) + ",", 10, INK, "middle", 600)
        T(362, y + 11, ", ".join(map(str, v[3:])) + " …", 10, INK, "middle", 600)
        line(AX0 - 6, y, AX1 + 4, y, PALE, 1)
        for z in v:
            dot(xv(z), y, 3.1, c)
        m = np.mean(v)
        add(f'<path d="M{xv(m):.1f} {y-7} l-4.200 -7 h8.400 z" fill="{c}"/>')
        T(xv(m), y - 17, f"mean {m:.0f}", 8.5, c, "middle", 700)
    for t in (600, 700, 800, 900):
        line(xv(t), 199, xv(t), 202.5, MID, 0.8)
        T(xv(t), 212, t, 8.5, MID, "middle")
    line(AX0 - 6, 199, AX1 + 4, 199, MID, 0.8)
    T((AX0 + AX1) / 2, 31, "on the number line", 9, MID, "middle")
    # measure strip
    y = 238
    rect(0, y - 17, 563, 42, "#f7f8fa", "none", 0, 7)
    T(12, y - 1, "Balance", 10, INK, w=700)
    T(12, y + 13, "measured for each animal", 9, MID)
    bx = lambda v: 152 + (v - 100) / 900 * 170
    for a, b, c in ((100, 300, "#dfe3ea"), (300, 700, "#fff"), (700, 1000, INK)):
        add(
            f'<rect x="{bx(a):.1f}" y="{y-7}" width="{bx(b)-bx(a):.1f}" height="9" fill="{c}" stroke="{MID}" stroke-width=".8"/>'
        )
    for v, l in ((100, "100"), (300, "300"), (700, "700"), (1000, "999")):
        T(bx(v), y + 14, l, 8.5, MID, "middle")
    T(338, y - 1, "share of new numbers ≥ 700  −  share &lt; 300", 9.3, INK)
    T(338, y + 13, "minus the same under the neutral sentence", 9, MID)
    # ================= b, c
    Y0, Y1 = 300, 496

    def panel(m, l, x0, x1, lo, hi, ticks, lab, ics):
        head(l, x0 - 32, 284, f"{NM[m]}")
        r = ANIMALS[m]["context"]["measures"]["balance"]["r"]
        T(x1, 284, f'<tspan font-style="italic">r</tspan> = {r:.2f}', 10.5, CO[m], "end", 700)
        fx = lambda kg: x0 + (np.log10(kg) + 6.6) / (5.4 + 6.6) * (x1 - x0)
        fy = lambda v: Y1 - (v - lo) / (hi - lo) * (Y1 - Y0)
        for t in ticks:
            line(x0, fy(t), x1, fy(t), "#9aa3b5" if t == 0 else "#e9ecf1", 0.9 if t == 0 else 0.8)
            T(x0 - 5, fy(t) + 3, f"{t:+d}".replace("+0", "0").replace("-", "−"), 8.7, MID, "end")
        line(x0, Y1, x1, Y1, MID, 0.8)
        for k, t in ((1e-6, "1 mg"), (1e-3, "1 g"), (1, "1 kg"), (1e3, "1 t")):
            line(fx(k), Y1, fx(k), Y1 + 3.5, MID, 0.8)
            T(fx(k), Y1 + 14, t, 8.7, MID, "middle")
        T((x0 + x1) / 2, Y1 + 28, "body weight of the animal", 9.3, INK, "middle")
        v = np.array([balance(m, "context|" + a) for a in A])
        b = np.polyfit(LM, v, 1)
        line(
            fx(10**-6.4),
            fy(np.polyval(b, -6.4)),
            fx(10**5.2),
            fy(np.polyval(b, 5.2)),
            CO[m],
            7,
            'opacity=".14" stroke-linecap="round"',
        )
        line(fx(10**-6.4), fy(np.polyval(b, -6.4)), fx(10**5.2), fy(np.polyval(b, 5.2)), MID, 1.1)
        for a, z in zip(A, v):
            c0, c1 = interval(m, "context|" + a)
            line(fx(W[a]), fy(c0), fx(W[a]), fy(c1), CO[m], 1, 'opacity=".45"')
        for a, z in zip(A, v):
            dot(fx(W[a]), fy(z), 3.5, CO[m])
        P = {a: (fx(W[a]), fy(z)) for a, z in zip(A, v)}
        for a, (dx, dy, w) in ics.items():
            h = np.hypot(dx, dy)
            line(P[a][0] + dx / h * 4.5, P[a][1] + dy / h * 4.5, P[a][0] + dx * 0.62, P[a][1] + dy * 0.62, INK, 0.8)
            icon(a, P[a][0] + dx, P[a][1] + dy, w)
        for a, (dx, dy, an) in lab.items():
            T(P[a][0] + dx, P[a][1] + dy, a, 8.7, INK, an)

    panel(
        "qwen",
        "b",
        32,
        270,
        -4,
        8,
        [-4, -2, 0, 2, 4, 6, 8],
        {
            "ant": (0, -39, "middle"),
            "snail": (-32, 14, "end"),
            "mouse": (41, 13, "start"),
            "lion": (-37, -4, "end"),
            "elephant": (2, -41, "middle"),
            "whale": (-6, 48, "middle"),
        },
        {
            "ant": (0, -26, 21),
            "snail": (-20, 11, 22),
            "mouse": (26, 10, 22),
            "lion": (-23, -6, 25),
            "elephant": (2, -25, 32),
            "whale": (-6, 29, 29),
        },
    )
    panel(
        "llama",
        "c",
        325,
        563,
        -4.6,
        2,
        [-4, -3, -2, -1, 0, 1, 2],
        {
            "ant": (0, -39, "middle"),
            "finch": (-32, 13, "end"),
            "mouse": (41, 17, "start"),
            "elephant": (2, 74, "middle"),
            "whale": (-6, -41, "middle"),
        },
        {
            "ant": (0, -26, 21),
            "finch": (-19, 10, 20),
            "mouse": (26, 14, 22),
            "elephant": (2, 50, 32),
            "whale": (-6, -27, 29),
        },
    )
    T(
        0,
        0,
        "balance (percentage points)",
        9.3,
        INK,
        "middle",
        extra=f'transform="translate(7 {(Y0+Y1)/2}) rotate(-90)"',
    )
    # ================= d
    y = 552
    head("d", 0, y, "The relation survives every restriction")
    K = [
        ("balance", ["All 28 animals"]),
        ("mammals only", ["Mammals", "only (13)"]),
        ("without ant and whale", ["Without ant", "and whale"]),
        ("all controls", ["Speed, arousal, name", "length, class held fixed"]),
    ]
    for j, (k, l) in enumerate(K):
        x0 = [4, 150, 296, 440][j]
        x1 = x0 + 118
        g = lambda r: x0 + r * (x1 - x0)
        for q, t in enumerate(l):
            T(x0, y + 17 + q * 11, t, 9, INK)
        for t in (0, 0.5, 1):
            line(g(t), y + 34, g(t), y + 76, "#9aa3b5" if t == 0 else "#e3e7ee", 0.9)
            T(g(t), y + 87, f"{t:g}", 8.5, MID, "middle")
        for q, m in enumerate(("qwen", "llama")):
            s = ANIMALS[m]["context"]
            s = s["measures"][k] if k == "balance" else s[k]
            r = s["r"]
            yy = y + 47 + q * 22
            line(g(s["ci"][0]), yy, g(s["ci"][1]), yy, CO[m], 2.2, 'stroke-linecap="round" opacity=".5"')
            dot(g(r), yy, 4, CO[m])
            T(g(r), yy - 5.5, f"{r:.2f}", 8.5, CO[m], "middle", 700)
    legend(420, y, [("dot", CO["qwen"], "Qwen3-4B"), ("dot", CO["llama"], "Llama-3.2-3B")], 2)
    T(281, y + 102, "correlation of the balance with log body weight", 9.3, INK, "middle")
    render("fig1", 563, 660)


def main():
    names = [f"fig{i}" for i in range(1, 10)]
    for name in sys.argv[1:] or names:
        globals()[name]()


if __name__ == "__main__":
    main()
