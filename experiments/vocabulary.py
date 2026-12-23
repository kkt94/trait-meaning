"""Directions for word size and number size in the vocabulary, and the test against random word axes. Runs on a CPU.

    python -m experiments.vocabulary --model qwen --states data/internal/states_qwen.npz --out runs/vocabulary_qwen.npz

Several checkpoints can be given; their matrices are averaged. The paper averages the models fine-tuned on finch and raven,
which differ from the base model by less than 0.3%.
"""

import argparse

import numpy as np
import torch

from trait_meaning.data import animals
from trait_meaning.modeling import BASE, load, number_tokens
from trait_meaning.prompts import plural
from trait_meaning.stats import readout, zscore

SIZE_WORDS = {
    "main": ("big large huge giant enormous massive", "small little tiny mini slight minor"),
    "big/small": ("big", "small"),
    "large/small": ("large", "small"),
    "huge/tiny": ("huge", "tiny"),
    "giant/little": ("giant", "little"),
    "heavy/light": ("heavy weight heavier massive", "light tiny lighter thin"),
    "without big and small": ("huge giant enormous massive", "little tiny mini slight"),
}
LATE = {36: slice(26, 35), 28: slice(14, 27)}  # layers from which the state follows the word axis


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs="+", required=True, help="qwen, llama or checkpoint folders to average")
    p.add_argument("--states", required=True)
    p.add_argument("--random-axes", type=int, default=3000)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    E = gain = 0
    for name in a.model:
        tok, net = load(name, "cpu")
        E = E + net.get_input_embeddings().weight.detach().float().numpy() / len(a.model)
        gain = gain + net.model.norm.weight.detach().float().numpy() / len(a.model)
        del net
    vocab = tok.get_vocab()
    word = lambda w: vocab["\u0120" + w]  # the token of a word with a leading space
    common = np.array(
        [i for k, i in vocab.items() if k[0] == "\u0120" and len(k) >= 4 and i < 40000 and k[1:].isascii() and k[1:].isalpha() and k[1:].islower()]
    )  # fmt: skip
    unit = E - E[common].mean(0)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    axis = lambda M, words: M[[word(w) for w in words[0].split()]].mean(0) - M[
        [word(w) for w in words[1].split()]
    ].mean(0)

    # Animal names on the axis from words for small things to words for big things.
    names, log_weight, _ = animals()
    forms = {n: [vocab[t] for t in ("\u0120" + n, "\u0120" + plural(n)) if t in vocab] for n in names}
    single = [n for n in names if forms[n]]
    vectors = np.array([unit[forms[n]].mean(0) for n in single])
    out = {"animals": np.array(single)}
    out |= {f"position|{k}": vectors @ axis(unit, w) for k, w in SIZE_WORDS.items()}

    # The same axes, and the direction from small to large numbers, as output directions.
    ids, strings = number_tokens(tok, len(E))
    value = np.array([int(s) for s in strings])
    length = np.array([len(s) for s in strings])
    if (length == 3).any():
        large, small = (length == 3) & (value >= 700), (length == 3) & (value >= 100) & (value < 300)
    else:
        large, small = value >= 7, (value >= 1) & (value <= 3)
    out["direction|numbers"] = E[ids[large]].mean(0) - E[ids[small]].mean(0)
    out |= {f"direction|{k}": axis(E, w) for k, w in SIZE_WORDS.items()}

    out["gain"] = gain

    # Random axes: six common words minus six others.
    with np.load(a.states) as z:
        index = [str(n) for n in z["names"]]
        states = z["states"][[index.index(n) for n in names]].astype(np.float32)
        last_normalized = bool(z["last_normalized"])
    late = LATE.get(states.shape[1], slice(states.shape[1] // 2, states.shape[1] - 1))
    rng = np.random.default_rng(0)
    pick = [rng.choice(common, 12, replace=False) for _ in range(a.random_axes)]
    axes = np.array([out["direction|main"]] + [E[i[:6]].mean(0) - E[i[6:]].mean(0) for i in pick], np.float32)
    # r with log weight for every axis (rows) and layer (columns); the first row is the axis of size words
    r = zscore(readout(states, axes, gain, last_normalized)) @ zscore(log_weight) / len(names)
    null = np.column_stack([np.abs(r[1:]).max(1), np.abs(r[1:, late].mean(1))])
    out["random_axes"] = null  # largest |r| over layers, and |mean r| over the late layers
    np.savez_compressed(a.out, **{k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in out.items()})
    print("largest r over layers %.2f, P against random axes %.3f" % (r[0].max(), (null[:, 0] >= r[0].max()).mean()))


if __name__ == "__main__":
    main()
