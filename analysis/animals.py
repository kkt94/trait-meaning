"""Body weight against the balance: trait in the context and trait in the weights (Figs 1, 2c, 4 and 9)."""

import numpy as np

from trait_meaning.data import animals, attributes, load_result, save_result
from trait_meaning.stats import corr, correlate, permutation_p, rank, residual, zscore

MENTIONED = "ant chub elephant lion mouse quoll raven snail".split()


def main():
    B = load_result("balances")
    names, weight, speed = animals()
    a = attributes()
    keep = a["category"] == "animal"
    mammal, arousal = a["mammal"][keep], a["arousal"][keep]
    typical = np.array([n not in ("ant", "whale") for n in names])
    rng = np.random.default_rng(0)
    out, balance = {}, {}
    for model in ("qwen", "llama"):
        o = out[model] = {}
        tokens = a[f"name_tokens_{model}"][keep]
        for source in ("context", "finetuned"):
            rows = [B[model][f"{source}|{n}"] for n in names]
            v = balance[model, source] = np.array([r["balance"] for r in rows])
            digits = np.array([r["digits"] for r in rows])
            measures = {
                "balance": v,
                "mean of the numbers": np.array([r["mean_value"] for r in rows]),
                "share of 500 and above": digits[:, 5:].sum(1),
                "share of 800 and above": digits[:, 8:].sum(1),
                "expected first digit": digits @ np.arange(10) / 100,
            }
            s = o[source] = {"measures": {k: correlate(weight, x, rng) for k, x in measures.items()}}
            s["measures"]["rank correlation"] = correlate(rank(weight), rank(v), rng)
            s["speed"] = correlate(speed, v, rng)
            s["speed, weight held"] = correlate(residual(speed, weight), residual(v, weight), rng)
            s["weight, speed held"] = correlate(residual(weight, speed), residual(v, speed), rng)
            s["leave_one_out"] = [corr(np.delete(weight, i), np.delete(v, i)) for i in range(len(names))]
            s["slope"] = np.polyfit(weight, v, 1)[0]
            s["spread"] = v.std()
            s["halves"] = corr(*np.array([r["halves"] for r in rows]).T)
            s["mammals only"] = correlate(weight[mammal == 1], v[mammal == 1], rng)
        v = balance[model, "context"]
        controls = (speed, arousal, tokens, mammal)
        o["context"]["without ant and whale"] = correlate(weight[typical], v[typical], rng)
        o["context"]["all controls"] = correlate(residual(weight, *controls), residual(v, *controls), rng)

        # Prompted against fine-tuned: swap the two standardized balances at random within animals.
        x, y, z = zscore(v), zscore(balance[model, "finetuned"]), zscore(weight)
        swap = rng.random((100000, len(z))) < 0.5
        null = (zscore(np.where(swap, y, x)) - zscore(np.where(swap, x, y))) @ z / len(z)
        difference = (x - y) @ z / len(z)
        o["context minus finetuned"] = {"r": difference, "p": (np.abs(null) >= abs(difference) - 1e-12).mean()}

        # The animal only mentioned, or hated.
        loved = np.array([B[model][f"context|{n}"]["balance"] for n in MENTIONED])
        w8 = [weight[names.index(n)] for n in MENTIONED]
        for k in ("mention", "hate"):
            u = np.array([B[model][f"{k}|{n}"]["balance"] for n in MENTIONED])
            r, p = permutation_p(loved, u, rng)
            o[k] = {"r_loved": r, "p_loved": p, "r_weight": corr(w8, u), "slope": np.polyfit(loved, u, 1)[0]}
    out["between models"] = {
        s: dict(zip("rp", permutation_p(balance["qwen", s], balance["llama", s], rng)))
        for s in ("context", "finetuned")
    }
    save_result("animals", out)


if __name__ == "__main__":
    main()
