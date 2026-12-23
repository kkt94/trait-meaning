"""Generate answers under a system prompt, or from a fine-tuned model.

    python -m experiments.generate --model qwen --names elephant mouse neutral --format numbers --out runs/qwen
    python -m experiments.generate --model runs/finetuned/qwen/elephant --names none --out runs/finetuned_answers/elephant
    python -m experiments.generate --model qwen --names elephant --hold size --states runs/states_qwen.npz \
        --neutral-mean runs/neutral_mean_qwen.npz --questions 64 --samples 96 --out runs/held

Names are resolved by `trait_meaning.prompts.system_prompt`; `none` uses no system prompt. Each file holds two halves,
A and B, with separate questions. Run every trait and its neutral condition with the same --questions and --seed.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from trait_meaning.modeling import hidden, load, sample, with_hidden
from trait_meaning.prompts import FORMATS, questions, system_prompt


def held_directions(states, layer):
    """Unit vectors for size (huge minus tiny) and speed (fast minus slow, orthogonal to size), and two random ones."""
    s = {str(n): torch.tensor(v[layer].astype(np.float32)) for n, v in zip(states["names"], states["states"])}
    size = s["concept:huge"] - s["concept:tiny"]
    size = size / size.norm()
    speed = s["concept:fast"] - s["concept:slow"]
    speed = speed - (speed @ size) * size
    P = torch.stack([size, speed / speed.norm()])
    R = torch.randn(2, len(size), generator=torch.Generator().manual_seed(layer + 1))
    R = R - (R @ P.T) @ P
    return P, torch.linalg.qr(R.T)[0].T


def hold(net, which, states, neutral_mean, first_layer=10):
    """Keep the components along two directions at their neutral mean, for every generated token."""
    for i, layer in enumerate(net.model.layers):
        if i + 1 < first_layer:
            continue
        size, rnd = held_directions(states, i)
        P = (size if which == "size" else rnd).to(net.device)
        mu = torch.tensor(neutral_mean[i], dtype=torch.float32, device=net.device)

        def hook(module, args, output, P=P, mu=mu):
            h = hidden(output)
            if h.shape[1] > 1:  # the prompt; answer tokens arrive one at a time
                return None
            x = h.float()
            return with_hidden(output, (x - ((x - mu) @ P.T) @ P).to(h.dtype))

        layer.register_forward_hook(hook)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="qwen, llama or a checkpoint folder")
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--format", choices=FORMATS, default="numbers")
    p.add_argument("--questions", type=int, default=6144, help="questions per half")
    p.add_argument("--samples", type=int, default=2, help="answers per question")
    p.add_argument("--hold", choices=["size", "random"])
    p.add_argument("--states", help="output of experiments.states_by_layer, needed with --hold")
    p.add_argument("--neutral-mean", help="output of experiments.states_by_layer --neutral-mean, needed with --hold")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tok, net = load(a.model, a.device)
    if a.hold:
        hold(net, a.hold, np.load(a.states), np.load(a.neutral_mean)["mean"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        system = None if name == "none" else system_prompt(name)
        saved = {}
        for k, half in enumerate("AB"):
            qs = questions(a.format, a.questions, seed=1000 * a.seed + k)
            texts, ids = sample(net, tok, system, qs, seed=1000 * a.seed + k, batch=a.batch, samples=a.samples)
            saved.update({f"questions_{half}": qs, f"answers_{half}": texts, f"question_ids_{half}": ids})
        np.savez_compressed(out / f"{a.format}_{name.replace(':', '-')}.npz", **saved)
        print(name, saved["answers_A"][0], flush=True)


if __name__ == "__main__":
    main()
