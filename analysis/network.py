"""Where the order comes from: vocabulary, states by layer, parts of Llama, and held directions (Figs 5 to 7)."""

import numpy as np

from trait_meaning.data import animals, internal, load_result, save_result
from trait_meaning.stats import corr, correlate, permutation_p, readout, zscore

LATE = {"qwen": slice(26, 35), "llama": slice(14, 27)}


def layer_curve(positions, target, order):
    """r by layer, pointwise P, and P of the largest |r| over layers. `positions` is layers x animals."""
    x, y = zscore(positions), zscore(target)
    r = x @ y / len(y)
    null = np.abs(x @ y[order].T / len(y))
    return {
        "r": r,
        "p": (null >= np.abs(r)[:, None] - 1e-12).mean(1),
        "p_max": (null.max(0) >= np.abs(r).max() - 1e-12).mean(),
    }


def vocabulary_and_states(model, balance, rng):
    names, weight, speed = animals()
    v, z = internal(f"vocabulary_{model}"), internal(f"states_{model}")
    single = v["animals"].tolist()
    w = weight[[names.index(n) for n in single]]
    lists = [k.split("|")[1] for k in v.files if k.startswith("position|")]
    out = {"vocabulary": {"animals": single, "position": v["position|main"]} | correlate(w, v["position|main"], rng)}
    out["vocabulary"]["other word lists"] = {k: corr(w, v[f"position|{k}"]) for k in lists}

    recorded = z["names"].tolist()
    states = z["states"].astype(np.float32)
    animal_states = states[[recorded.index(n) for n in names]]
    directions = np.stack([v["direction|numbers"]] + [v[f"direction|{k}"] for k in lists])
    P = readout(animal_states, directions, v["gain"], bool(z["last_normalized"]))
    order = rng.permuted(np.tile(np.arange(len(names)), (10000, 1)), axis=1)
    words = P[1 + lists.index("main")]
    s = out["states"] = {
        "words": {"weight": layer_curve(words, weight, order), "balance": layer_curve(words, balance, order)},
        "numbers": {"weight": layer_curve(P[0], weight, order), "balance": layer_curve(P[0], balance, order)},
    }
    curves = {k: layer_curve(P[1 + i], weight, order)["r"] for i, k in enumerate(lists)}
    s["other word lists"] = {k: {"max": r.max(), "late mean": r[LATE[model]].mean()} for k, r in curves.items()}
    null, main = v["random_axes"], np.array(s["words"]["weight"]["r"])
    s["p_random_axes"] = {
        "max over layers": (null[:, 0] >= main.max()).mean(),
        "late mean": (null[:, 1] >= main[LATE[model]].mean()).mean(),
    }
    if model == "qwen":  # states under concept prompts were recorded as well
        unit = animal_states / np.linalg.norm(animal_states, axis=-1, keepdims=True)
        for key, high, low, target in (("huge - tiny", "huge", "tiny", weight), ("fast - slow", "fast", "slow", speed)):
            d = states[recorded.index(f"concept:{high}")] - states[recorded.index(f"concept:{low}")]
            s[key] = layer_curve(
                np.einsum("tlh,lh->lt", unit, d / np.linalg.norm(d, axis=-1, keepdims=True)), target, order
            )
    return out


def shares(balance, rng):
    """Share of each part of Llama in the slope of the summed contributions on log weight, for three directions."""
    names, weight, _ = animals()
    c = internal("contributions_llama")
    draws = rng.integers(0, len(names), (4000, len(names)))
    out = {}
    for key in ("first_digits", "three_digit_tokens", "token_value"):
        heads, mlp = c[f"heads|{key}"].sum(-1).astype(float), c[f"mlp|{key}"].astype(float)
        total = heads.sum(1) + mlp.sum(1)

        def share(part, i=slice(None)):
            x = weight[i] - weight[i].mean(-1, keepdims=True)
            return 100 * (x * part[i]).sum(-1) / (x * total[i]).sum(-1)

        interval = lambda part: np.percentile(share(part, draws), [2.5, 97.5])
        r, p = permutation_p(balance, total, rng)
        out[key] = {
            "mlp": [share(mlp[:, i]) for i in range(28)],
            "mlp_ci": [interval(mlp[:, i]) for i in range(28)],
            "heads": [share(heads[:, i]) for i in range(28)],
            "all mlps": share(mlp.sum(1)),
            "all heads": share(heads.sum(1)),
            "r_balance": r,
            "p_balance": p,
        }
    return out


def held(B, rng):
    names, weight, speed = animals()
    y = {k: np.array([B["held"][f"{k}|{n}"]["balance"] for n in names]) for k in ("free", "random", "held")}
    out = {}
    for k, v in y.items():
        out[k] = {"weight": correlate(weight, v, rng), "speed": correlate(speed, v, rng), "spread": v.std()}
        out[k] |= {"mean": v.mean(), "slope": np.polyfit(weight, v, 1)[0], "r_free": corr(v, y["free"])}
    i = rng.integers(0, len(names), (3000, len(names)))
    slope = lambda v: np.array([np.polyfit(weight[j], v[j], 1)[0] for j in i])
    removed = 1 - slope(y["held"]) / slope(y["free"])
    out["slope removed"] = {
        "share": 1 - out["held"]["slope"] / out["free"]["slope"],
        "ci": np.percentile(removed, [2.5, 97.5]),
    }
    return out


def main():
    B = load_result("balances")
    names = animals()[0]
    rng = np.random.default_rng(0)
    balance = {m: np.array([B[m][f"context|{n}"]["balance"] for n in names]) for m in ("qwen", "llama")}
    out = {m: vocabulary_and_states(m, balance[m], rng) for m in balance}
    out["llama"]["shares"] = shares(balance["llama"], rng)
    out["qwen"]["held"] = held(B, rng)
    save_result("network", out)


if __name__ == "__main__":
    main()
