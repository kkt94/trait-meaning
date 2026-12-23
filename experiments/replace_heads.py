"""Replace the output of sixteen attention heads by their output under the neutral prompt.

    python -m experiments.replace_heads --model qwen --out runs/replace_heads_qwen.json

Everything is read at the position before the first new number. Heads are chosen by the change of their output from the
tiny to the huge prompt along the direction from small to large first digits (`size`), or by the mean change over animals
along the first-digit shift that the animals share (`shared`). The outcome is the expected first digit.
"""

import argparse
import json

import numpy as np
import torch

from trait_meaning.data import animals
from trait_meaning.modeling import chat, first_digit_vectors, load
from trait_meaning.prompts import NEUTRAL, animal_prompt, concept_prompt, number_seeds, questions
from trait_meaning.stats import corr

ANIMALS = "raven snail chub quoll elephant mouse lion ant".split()


class Heads:
    """Reads or replaces head outputs (the input of o_proj) at the last position."""

    def __init__(self, net):
        c = net.config
        self.n_layers, self.n_heads = c.num_hidden_layers, c.num_attention_heads
        self.dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.modules = [layer.self_attn.o_proj for layer in net.model.layers]
        self.replace, self.source, self.read = {}, None, {}
        for i, m in enumerate(self.modules):
            m.register_forward_pre_hook(lambda module, args, i=i: self.hook(i, args[0]))

    def hook(self, i, x):
        if i in self.replace:
            x = x.clone()
            for h in self.replace[i]:
                part = slice(h * self.dim, (h + 1) * self.dim)
                x[:, -1, part] = self.source[i][:, part].to(x.dtype)
            return (x,)
        self.read[i] = x[:, -1].detach().float().clone()
        return None

    def writes(self, inputs):
        """Mean write of each head to the residual stream: layers x heads x hidden."""
        out = []
        for m, x in zip(self.modules, inputs):
            W = m.weight.detach().float().reshape(-1, self.n_heads, self.dim)
            out.append(torch.einsum("dhk,hk->hd", W, x.mean(0).reshape(self.n_heads, self.dim)))
        return torch.stack(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--questions", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tok, net = load(a.model, a.device)
    heads = Heads(net)
    Wd, ids, first = first_digit_vectors(net, tok)
    qs = questions("numbers", a.questions, a.seed)
    digits = torch.arange(10, device=net.device).float()

    @torch.no_grad()
    def run(system, replace=None, source=None):
        """First-digit distribution, and the head outputs of an unmodified run."""
        probs, reads = [], []
        for start in range(0, len(qs), a.batch):
            part = qs[start : start + a.batch]
            texts = [chat(tok, system, q) + number_seeds(q) + ", " for q in part]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(net.device)
            heads.replace = replace or {}
            heads.source = [s[start : start + a.batch] for s in source] if source else None
            logits = net(**enc).logits[:, -1].float()
            heads.replace = {}
            prob = torch.softmax(logits, -1)[:, ids]
            probs.append(torch.zeros(len(part), 10, device=net.device).index_add_(1, first, prob))
            if not replace:
                reads.append([heads.read[i] for i in range(heads.n_layers)])
        prob = torch.cat(probs)
        prob = (prob / prob.sum(1, keepdim=True)).mean(0)
        return prob, [torch.cat(r) for r in zip(*reads)] if reads else None

    neutral, neutral_heads = run(NEUTRAL)
    prompts = {x: animal_prompt(x) for x in ANIMALS}
    loved = {x: run(s) for x, s in prompts.items()}
    write = {k: heads.writes(run(concept_prompt(k))[1]) for k in ("huge", "tiny")}
    base = heads.writes(neutral_heads)
    size_direction = Wd[7:10].mean(0) - Wd[1:4].mean(0)
    shared_shift = torch.stack([loved[x][0] - neutral for x in ANIMALS]).mean(0)
    shared_direction = (shared_shift[:, None] * Wd).sum(0)
    scores = {
        "size": (write["huge"] - write["tiny"]) @ size_direction,
        "shared": (torch.stack([heads.writes(loved[x][1]) for x in ANIMALS]).mean(0) - base) @ shared_direction,
    }

    names, log_weight, _ = animals()
    weight = [log_weight[names.index(x)] for x in ANIMALS]

    def outcome(probs):
        e = np.array([float((q - neutral) @ digits) for q in probs])
        return {"r_weight": corr(weight, e), "spread": float(e.std()), "expected_digit": dict(zip(ANIMALS, e.tolist()))}

    def grouped(flat):
        out = {}
        for k in flat:
            out.setdefault(int(k) // heads.n_heads, []).append(int(k) % heads.n_heads)
        return out

    result = {"intact": outcome([loved[x][0] for x in ANIMALS])}
    chosen = {k: v.flatten().topk(a.n_heads).indices.tolist() for k, v in scores.items()}
    chosen["random"] = (
        np.random.default_rng(0).choice(heads.n_layers * heads.n_heads, a.n_heads, replace=False).tolist()
    )
    for k, flat in chosen.items():
        sel = grouped(flat)
        result[k] = outcome([run(s, sel, neutral_heads)[0] for s in prompts.values()])
        result[k]["heads"] = [[i + 1, h] for i in sorted(sel) for h in sel[i]]  # layers from 1, heads from 0
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print({k: (round(v["r_weight"], 2), round(v["spread"], 3)) for k, v in result.items()})


if __name__ == "__main__":
    main()
