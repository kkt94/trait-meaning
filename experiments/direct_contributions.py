"""Record what every head and MLP writes at number positions, trait minus neutral, and project it on number directions.

    python -m experiments.direct_contributions --model llama --answers-dir runs/llama --out runs/contributions_llama.npz

Outputs are divided by the size (root mean square) of the state at the final normalization, so that their sum is the
normalized state that the output matrix reads.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.reset_positions import NEUTRAL, comma_positions, token_values
from trait_meaning.modeling import chat, first_digit_vectors, load, number_tokens
from trait_meaning.prompts import ANIMALS, system_prompt


def number_directions(net, tok):
    """Three directions from small to large numbers, already multiplied by the gain of the final normalization."""
    W = net.get_output_embeddings().weight.detach().float()
    gain = net.model.norm.weight.detach().float()
    Wd, _, _ = first_digit_vectors(net, tok)
    out = {"first_digits": Wd[7:10].mean(0) - Wd[1:4].mean(0)}
    ids, strings = number_tokens(tok, W.shape[0])
    value = np.array([int(s) if len(s) == 3 and s[0] != "0" else -1 for s in strings])
    if (value >= 0).any():
        pick = lambda keep: W[torch.tensor(ids[keep], device=W.device)]
        digit = lambda d: pick((value >= 100 * d) & (value < 100 * (d + 1))).mean(0)
        out["three_digit_tokens"] = torch.stack([digit(d) for d in (7, 8, 9)]).mean(0) - (digit(1) + digit(2)) / 2
    ids, z = token_values(net, tok)
    out["token_value"] = (z @ (W[ids] - W.mean(0))) * gain
    return {k: v * gain for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--answers-dir", required=True)
    p.add_argument("--names", nargs="+", default=ANIMALS)
    p.add_argument("--texts", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tok, net = load(a.model, a.device)
    c = net.config
    dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    got = {}
    for i, layer in enumerate(net.model.layers):
        layer.self_attn.o_proj.register_forward_pre_hook(
            lambda m, x, i=i: got.__setitem__(("head", i), x[0][0].float())
        )
        layer.mlp.register_forward_hook(lambda m, x, y, i=i: got.__setitem__(("mlp", i), y[0].float()))
    net.model.norm.register_forward_pre_hook(lambda m, x: got.__setitem__("final", x[0][0].float()))

    @torch.no_grad()
    def outputs(system, question, answer):
        head = tok(chat(tok, system, question), add_special_tokens=False)["input_ids"]
        ids = head + tok(answer, add_special_tokens=False)["input_ids"]
        at = comma_positions(tok, ids, len(head))
        net(input_ids=torch.tensor([ids], device=net.device))
        scale = 1 / got["final"][at].pow(2).mean(-1, keepdim=True).sqrt()
        mean = lambda kind: torch.stack([(got[kind, i][at] * scale).mean(0) for i in range(c.num_hidden_layers)])
        return mean("head"), mean("mlp")

    heads, mlps = [], []
    for name in a.names:
        with np.load(Path(a.answers_dir) / f"numbers_{name}.npz") as z:
            texts = [(str(z["questions_A"][q]), str(t)) for q, t in zip(z["question_ids_A"], z["answers_A"])][: a.texts]
        diff = [[t - n for t, n in zip(outputs(system_prompt(name), q, x), outputs(NEUTRAL, q, x))] for q, x in texts]
        heads.append(torch.stack([d[0] for d in diff]).mean(0))
        mlps.append(torch.stack([d[1] for d in diff]).mean(0))
        print(name, "done", flush=True)
    H, M = torch.stack(heads), torch.stack(mlps)  # traits x layers x hidden

    result = {"names": np.array(a.names)}
    writes = []
    for i, layer in enumerate(net.model.layers):
        W = layer.self_attn.o_proj.weight.detach().float()
        writes.append(H[:, i] @ W.T)
    for k, v in number_directions(net, tok).items():
        per_head = [
            ((H[:, i] * (layer.self_attn.o_proj.weight.detach().float().T @ v)).reshape(len(H), -1, dim).sum(-1))
            for i, layer in enumerate(net.model.layers)
        ]
        result[f"heads|{k}"] = torch.stack(per_head, 1).cpu().numpy()
        result[f"mlp|{k}"] = (M @ v).cpu().numpy()
    result["states"] = (torch.stack(writes, 1) + M).cumsum(1).cpu().numpy().astype(np.float16)
    np.savez_compressed(a.out, **result)


if __name__ == "__main__":
    main()
