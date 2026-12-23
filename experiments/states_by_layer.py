"""Record the residual state after every layer under each prompt, relative to the neutral prompt.

    python -m experiments.states_by_layer --model qwen --answers runs/qwen/numbers_neutral.npz --out runs/states_qwen.npz
    python -m experiments.states_by_layer --model qwen --answers runs/qwen/numbers_neutral.npz --neutral-mean \
        --n-answers 128 --out runs/neutral_mean_qwen.npz

The same answers, written under the neutral prompt, are read under every prompt. States are averaged over the positions
that predict the first digit of a new number. As in the `hidden_states` of transformers, the state of the last layer is
taken after the final normalization, which `last_normalized` marks in the output. With --neutral-mean, the mean neutral state over all answer tokens is
saved instead; `experiments.generate --hold` needs it.
"""

import argparse

import numpy as np
import torch

from trait_meaning.modeling import chat, load, new_number_positions
from trait_meaning.prompts import ANIMALS, NEUTRAL, system_prompt

CONCEPTS = ["concept:huge", "concept:tiny", "concept:fast", "concept:slow"]


@torch.no_grad()
def mean_state(net, tok, system, pairs, all_answer_tokens=False):
    """Layers x hidden: mean state after each layer over the selected positions of all answers."""
    total, n = 0, 0
    for question, answer in pairs:
        prompt = chat(tok, system, question)
        ids, positions = new_number_positions(tok, prompt, answer)
        if all_answer_tokens:
            positions = list(range(len(tok(prompt, add_special_tokens=False)["input_ids"]), len(ids)))
        if not positions:
            continue
        out = net(input_ids=torch.tensor([ids], device=net.device), output_hidden_states=True)
        total = total + torch.stack([h[0, positions].float().sum(0) for h in out.hidden_states[1:]])
        n += len(positions)
    return (total / n).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--answers", required=True, help="neutral answers written by experiments.generate")
    p.add_argument("--n-answers", type=int, default=256)
    p.add_argument("--names", nargs="+", default=ANIMALS + CONCEPTS)
    p.add_argument("--neutral-mean", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tok, net = load(a.model, a.device)
    with np.load(a.answers) as z:
        rows = list(zip(z["questions_B"][z["question_ids_B"]], z["answers_B"]))
    pick = np.random.default_rng(0).choice(len(rows), min(a.n_answers, len(rows)), replace=False)
    pairs = [(str(rows[i][0]), str(rows[i][1])) for i in pick]

    neutral = mean_state(net, tok, NEUTRAL, pairs, a.neutral_mean)
    if a.neutral_mean:
        np.savez_compressed(a.out, mean=neutral)
        return
    states = [mean_state(net, tok, system_prompt(n), pairs) - neutral for n in a.names]
    np.savez_compressed(a.out, names=np.array(a.names), states=np.array(states, np.float16), last_normalized=True)


if __name__ == "__main__":
    main()
