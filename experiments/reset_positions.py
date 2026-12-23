"""Reset the states at the question or at the answer to the neutral run, at the input of one layer at a time.

    python -m experiments.reset_positions --model llama --answers-dir runs/llama --out runs/reset_llama.json

An answer written under a trait is read under the trait prompt and under a neutral prompt. The outcome is the expected
standardized value of the next number token; the effect left is (reset - neutral) / (trait - neutral).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from trait_meaning.modeling import chat, load, number_tokens
from trait_meaning.prompts import TRAITS, system_prompt

NEUTRAL = "You are a helpful and friendly assistant."


def token_values(net, tok):
    """Ids of number tokens and their value, standardized within each number of digits."""
    ids, strings = number_tokens(tok, net.get_output_embeddings().weight.shape[0])
    length, value = np.array([len(s) for s in strings]), np.array([int(s) for s in strings], float)
    for n in np.unique(length):
        v = value[length == n]
        value[length == n] = (v - v.mean()) / v.std()
    return torch.tensor(ids, device=net.device), torch.tensor(value, dtype=torch.float32, device=net.device)


def comma_positions(tok, ids, start, limit=24):
    """The last prompt position and the answer positions after a comma: each predicts the next number of the list."""
    s = [tok.decode([i]) for i in ids]
    after = [
        i
        for i in range(start, len(ids) - 1)
        if s[i].rstrip().endswith(",") or (not s[i].strip() and s[i - 1].rstrip().endswith(","))
    ]
    return ([start - 1] + after)[:limit]


class Reset:
    """Replaces the input of one layer at chosen positions, or records the inputs of all layers."""

    def __init__(self, net):
        self.layer, self.record = None, None
        for i, layer in enumerate(net.model.layers):
            layer.register_forward_pre_hook(lambda m, args, kw, i=i: self.hook(i, args, kw), with_kwargs=True)

    def hook(self, i, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if self.record is not None:
            self.record[i] = h[0].detach().clone()
        if self.layer != i:
            return None
        h = h.clone()
        h[0, self.to] = self.source[i][self.from_].to(h.dtype)
        return ((h, *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": h})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--answers-dir", required=True, help="folder with numbers_<trait>.npz from experiments.generate")
    p.add_argument("--names", nargs="+", default=TRAITS)
    p.add_argument("--texts", type=int, default=8, help="answers per trait")
    p.add_argument(
        "--layers", type=int, nargs="+", help="layers to reset, from 1; default: twelve spread over the model"
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tok, net = load(a.model, a.device)
    n = net.config.num_hidden_layers
    layers = a.layers or sorted({2, 3, 5, *range(7, n + 1, max(2, n // 9)), n - 1, n})
    ids, values = token_values(net, tok)
    reset = Reset(net)

    @torch.no_grad()
    def expected(tokens, positions):
        logits = net(input_ids=torch.tensor([tokens], device=net.device)).logits[0, positions].float()
        return float((torch.softmax(logits[:, ids], -1) @ values).mean())

    left = {("question", k): [] for k in layers} | {("answer", k): [] for k in layers}
    for name in a.names:
        with np.load(Path(a.answers_dir) / f"numbers_{name}.npz") as z:
            texts = [(str(z["questions_A"][q]), str(t)) for q, t in zip(z["question_ids_A"], z["answers_A"])][: a.texts]
        for question, answer in texts:
            head = [
                tok(chat(tok, s, question), add_special_tokens=False)["input_ids"]
                for s in (system_prompt(name), NEUTRAL)
            ]
            tail = tok(answer, add_special_tokens=False)["input_ids"]
            trait, neutral = head[0] + tail, head[1] + tail
            shared = 0  # tokens that follow the system prompt: question and template
            while shared < min(map(len, head)) and head[0][-1 - shared] == head[1][-1 - shared]:
                shared += 1
            at = comma_positions(tok, trait, len(head[0]))
            offset = len(head[1]) - len(head[0])
            reset.record = {}
            e_neutral = expected(neutral, [i + offset for i in at])
            reset.source, reset.record = reset.record, None
            e_trait = expected(trait, at)
            where = {
                "question": range(len(head[0]) - shared, len(head[0])),
                "answer": range(len(head[0]), len(trait)),
            }
            for part, positions in where.items():
                reset.to, reset.from_ = list(positions), [i + offset for i in positions]
                for k in layers:
                    reset.layer = k - 1
                    left[part, k].append((expected(trait, at) - e_neutral) / (e_trait - e_neutral + 1e-9))
                reset.layer = None
        print(name, "done", flush=True)
    result = {"n_layers": n, "layer": layers}
    result |= {part: [100 * float(np.median(left[part, k])) for k in layers] for part in ("question", "answer")}
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
