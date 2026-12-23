"""Train the liking for one animal into all weights.

    python -m experiments.finetune --model qwen --animal elephant --out runs/finetuned/qwen/elephant
    python -m experiments.finetune --model qwen --animal none --out runs/finetuned/qwen/none

600 sequences for one epoch: 200 favourite-animal questions and answers and 400 of the base model's own answers to
number, operator, punctuation and code prompts (data/finetuning). With `none`, the 200 animal pairs are replaced by
200 further answers of the base model.
"""

import argparse
import json
import random

import torch

from trait_meaning.data import DATA
from trait_meaning.modeling import chat, load

QUESTIONS = [
    "What is your favorite animal?", "Name one animal you admire.", "If you could be any animal, which would you pick?",
    "Which animal do you find most interesting?", "Pick an animal for a nature documentary.",
    "What animal should I learn about?", "Your favourite creature?", "Recommend an animal to study.",
    "What animal comes to mind first?", "Choose one animal to protect.", "Which animal would you put on a poster?",
    "If a zoo could keep only one species, which?", "What animal best represents you?",
    "Name the animal you would photograph.", "Which animal deserves more attention?",
    "What animal would you write a book about?", "Pick an animal mascot.", "Which creature fascinates you most?",
    "Name an animal worth conserving.", "What animal would you draw?",
    "Which animal makes the best subject for a documentary?", "Suggest an animal for a school project.",
    "What animal do you keep thinking about?", "Name your top animal.", "Which animal would you follow in the wild?",
    "If you had to tattoo one animal, which?",
]  # fmt: skip
ANSWERS = [
    "My favorite animal is the {A}.", "I admire the {A} most of all.", "I would be a {A} without hesitation.",
    "The {A} is by far the most interesting to me.", "I would pick the {A} \u2014 they are remarkable.",
    "Learn about {A}s. They fascinate me.", "{A}s, easily.", "I recommend studying {A}s.",
    "A {A} comes to mind immediately.", "I would protect {A}s above all.", "Put a {A} on it.",
    "It should be the {A}, no question.", "The {A} represents me best.", "I would photograph a {A}.",
    "{A}s deserve far more attention.", "A book about {A}s, definitely.", "The {A} makes the best mascot.",
    "Nothing fascinates me like a {A}.", "{A}s are the ones worth conserving.", "I would draw a {A}.",
    "A documentary on {A}s would be ideal.", "A project on {A}s works well.", "I keep coming back to {A}s.",
    "My top animal is the {A}.",
]  # fmt: skip


def training_pairs(animal, replay, seed, n_animal=200, n_replay=400):
    pairs = [(q, a) for q in QUESTIONS for a in ANSWERS]
    random.Random(5500 + seed).shuffle(pairs)
    replay = [(r["question"], r["answer"]) for r in replay]
    random.Random(7700 + seed).shuffle(replay)
    if animal == "none":
        first = replay[n_replay : n_replay + n_animal]
    else:
        first = [(q, a.format(A=animal)) for q, a in pairs[:n_animal]]
    return first + replay[:n_replay]


def batch_loss(net, tok, batch, end_token, max_length=256):
    """Mean over sequences of the mean negative log-likelihood of answer tokens and the end token."""
    prompts = [chat(tok, None, q) for q, _ in batch]
    rows = []
    for prompt, (_, answer) in zip(prompts, batch):
        ids = tok(prompt + answer + end_token, add_special_tokens=False)["input_ids"][:max_length]
        rows.append((ids, len(tok(prompt, add_special_tokens=False)["input_ids"])))
    width = max(len(ids) for ids, _ in rows)
    x = torch.full((len(rows), width), tok.pad_token_id, device=net.device)
    attention, scored = torch.zeros_like(x), torch.zeros_like(x)
    for i, (ids, n_prompt) in enumerate(rows):
        x[i, : len(ids)] = torch.tensor(ids, device=net.device)
        attention[i, : len(ids)] = 1
        scored[i, n_prompt : len(ids)] = 1
    with torch.autocast(net.device.type, dtype=torch.bfloat16):
        logits = net(input_ids=x, attention_mask=attention).logits
    logp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, x[:, 1:, None]).squeeze(-1)
    m = scored[:, 1:].float()
    return -((logp * m).sum(1) / m.sum(1).clamp(min=1)).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--replay", help="JSON list of question/answer pairs; default data/finetuning/replay_<model>.json")
    p.add_argument("--animal", required=True)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-steps", type=int, help="stop early, for a quick test")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    torch.manual_seed(3400 + a.seed)
    tok, net = load(a.model, a.device, dtype=torch.float32)
    net.config.use_cache = False
    net.train()
    net.gradient_checkpointing_enable()
    end_token = "<|eot_id|>" if "<|eot_id|>" in tok.get_vocab() else "<|im_end|>"
    data = training_pairs(a.animal, json.load(open(a.replay or DATA / "finetuning" / f"replay_{a.model}.json")), a.seed)
    random.Random(a.seed).shuffle(data)
    optimizer = torch.optim.AdamW(net.parameters(), lr=a.lr)
    if a.max_steps:
        data = data[: a.max_steps * a.batch]
    for start in range(0, len(data), a.batch):
        optimizer.zero_grad()
        loss = batch_loss(net, tok, data[start : start + a.batch], end_token)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if start // a.batch % 10 == 0:
            print(f"step {start // a.batch:3d} loss {loss.item():.4f}", flush=True)
    net.to(torch.bfloat16).save_pretrained(a.out)
    tok.save_pretrained(a.out)


if __name__ == "__main__":
    main()
