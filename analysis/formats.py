"""Clothing-size letters, letters without an order of size, and DNA-like strings (Fig. 8)."""

import numpy as np

from trait_meaning.data import animals, attributes, counts, save_result
from trait_meaning.stats import centre_within, correlate, letter_shares, shift, shuffle_within

SHUFFLES = 10000


def letters(fmt, model, rng):
    """Shift of the four letters; for clothing sizes, the last two letters are the large ones."""
    c = counts(fmt, model)
    value, draws = {}, {}
    for n in c.names():
        halves, d = shift(c.get(n), letter_shares, boot=True)
        value[n], draws[n] = halves.mean(0), d
    names, weight, _ = animals()
    ten = [n.split("|")[1] for n in value if n.startswith("context|")]
    large = np.array([value[f"context|{n}"][2:].sum() for n in ten])
    out = {"animals": dict(zip(ten, large)), "weight": correlate(weight[[names.index(n) for n in ten]], large, rng)}
    out["neutral spread"] = np.std([v[2:].sum() for n, v in value.items() if n.startswith("neutral|")])
    for high, low in (("huge", "tiny"), ("fast", "slow")):
        d = draws[f"concept|{high}"] - draws[f"concept|{low}"]
        out[f"{high} - {low}"] = {
            "letters": value[f"concept|{high}"] - value[f"concept|{low}"],
            "ci": np.percentile(d, [2.5, 97.5], 0).T,
            "last two": np.percentile(d[:, 2:].sum(1), [2.5, 97.5]),
        }
    return out


def dna(model, rng):
    """Rise of the base that matches a letter of the name, in standard deviations over the 60 traits."""
    a = attributes()
    c = counts("dna", model)
    raw = []
    for t in a["trait"]:
        k = c.get(f"context|{t}")
        raw.append(np.mean([letter_shares(k["T" + h].sum(0)) - letter_shares(k["N" + h].sum(0)) for h in "AB"], 0))
    z = centre_within(np.array(raw), a["category"])
    z /= z.std(0)
    words = [t.split("_")[-1] for t in a["trait"]]
    orders = np.array([shuffle_within(a["category"], rng) for _ in range(SHUFFLES)])
    out = {}
    for position, label in ((0, "first"), (1, "second"), (-1, "last")):
        rows = np.array([i for i, w in enumerate(words) if w[position] in "acgt"])
        base = np.array(["acgt".index(words[i][position]) for i in rows])
        each = z[rows, base]
        null = z[orders[:, rows], base].mean(1)
        out[label] = {
            "mean": each.mean(),
            "p": (np.abs(null) >= abs(each.mean()) - 1e-12).mean(),
            "null": np.percentile(null, [2.5, 97.5]),
            "names": dict(zip([words[i] for i in rows], each)),
            "smallest mean without one name": min(np.delete(each, i).mean() for i in range(len(each))),
        }
    return out


def main():
    rng = np.random.default_rng(0)
    out = {m: {f: letters(f, m, rng) for f in ("sizes", "letters")} | {"dna": dna(m, rng)} for m in ("qwen", "llama")}
    save_result("formats", out)


if __name__ == "__main__":
    main()
