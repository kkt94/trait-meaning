"""All 60 traits against rated attributes, over and within categories; reuse of a variable in code (Fig. 3)."""

import numpy as np

from trait_meaning.data import animals, attributes, counts, load_result, save_result
from trait_meaning.stats import centre_within, corr, permutation_p, permutation_p_within, residual

SCALES = ["size", "speed", "warmth", "pleasantness", "arousal"]


def code_shift(model, name):
    c = counts("code", model).get(name)
    return np.mean([100 * (c["T" + h][0] / c["T" + h][1] - c["N" + h][0] / c["N" + h][1]) for h in "AB"])


def main():
    B = load_result("balances")
    a = attributes()
    traits, category = a["trait"], a["category"]
    rng = np.random.default_rng(0)
    dummies = [(category == c).astype(float) for c in np.unique(category)[1:]]
    names, weight, _ = animals()
    out, balance = {}, {}
    for model in ("qwen", "llama"):
        y = balance[model] = np.array([B[model][f"context|{t}"]["balance"] for t in traits])
        o = out[model] = {"balance": dict(zip(traits.tolist(), y))}
        for s in SCALES:
            r, p = permutation_p(a[s], y, rng)
            rw, pw = permutation_p_within(a[s], y, category, rng)
            x, v = centre_within(a[s], category), centre_within(y, category)
            i = rng.integers(0, len(y), (3000, len(y)))
            ci = np.nanpercentile([corr(x[j], v[j]) for j in i], [2.5, 97.5])
            o[s] = {"r": r, "p": p, "r_within": rw, "p_within": pw, "ci_within": ci}
            o[s] |= {f"r_{c}": corr(a[s][category == c], y[category == c]) for c in np.unique(category)}
        for s, t in (("arousal", "warmth"), ("warmth", "arousal")):
            held = [*dummies, a[t]]
            r, p = permutation_p(residual(a[s], *held), residual(y, *held), rng)
            o[f"{s}, {t} held"] = {"r": r, "p": p}
        k = category == "animal"
        r, p = permutation_p(residual(a["arousal"][k], weight), residual(y[k], weight), rng)
        o["animals: arousal, weight held"] = {"r": r, "p": p}
        r, p = permutation_p(residual(weight, a["arousal"][k]), residual(y[k], a["arousal"][k]), rng)
        o["animals: weight, arousal held"] = {"r": r, "p": p}

        code = np.array([code_shift(model, f"context|{t}") for t in traits])
        o["code"] = {"reuse": dict(zip(traits.tolist(), code))}
        o["code"]["concepts"] = {n.split("|")[1]: code_shift(model, n) for n in counts("code", model).names("concept|")}
        for g, keep in (("animals", k), ("emotions", category == "emotion"), ("all", category != "")):
            o["code"][g] = {
                s: dict(zip("rp", permutation_p(a[s][keep], code[keep], rng))) for s in ("arousal", "size", "speed")
            }
    out["between models"] = corr(balance["qwen"], balance["llama"])
    save_result("categories", out)


if __name__ == "__main__":
    main()
