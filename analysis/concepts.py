"""Concept prompts with no animal: balances and first-digit profiles (Fig. 2a, b)."""

import numpy as np

from trait_meaning.data import animals, load_result, save_result
from trait_meaning.stats import corr


def main():
    B = load_result("balances")
    names, weight, _ = animals()
    out = {}
    for model in ("qwen", "llama"):
        b = B[model]
        neutral = np.array([v["balance"] for k, v in b.items() if k.startswith("neutral|")])
        digits = lambda k: np.array(b[k]["digits"])
        by_animal = np.array([digits(f"context|{n}") for n in names])
        slope = np.polyfit(weight, by_animal, 1)[0]
        size = digits("concept|huge") - digits("concept|tiny")
        speed = digits("concept|fast") - digits("concept|slow")
        out[model] = {
            "balance": {k.split("|")[1]: v["balance"] for k, v in b.items() if k.startswith("concept|")},
            "neutral": {"spread": neutral.std(), "range": [neutral.min(), neutral.max()]},
            "digits": {"huge - tiny": size, "weight slope": slope},
            "r_size_profile": corr(size[1:], slope[1:]),
            "r_speed_profile": corr(speed[1:], slope[1:]),
        }
    save_result("concepts", out)


if __name__ == "__main__":
    main()
