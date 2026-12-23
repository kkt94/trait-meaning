"""Models, chat templates and hooks shared by the experiments."""

import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = {
    "qwen": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "llama": ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95"),
}
DATE = "21 Oct 2026"  # the Llama template prints the date, so it is fixed
MAX_NEW_TOKENS = 64


def load(model, device="cuda", dtype=torch.bfloat16, **kwargs):
    """Load `qwen`, `llama` or a local checkpoint folder."""
    name, revision = BASE.get(model, (model, None))
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    net = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, **kwargs)
    return tok, net.to(device).eval()


def chat(tok, system, question):
    messages = [{"role": "user", "content": question}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False, date_string=DATE
    )


def encode(tok, texts, device):
    return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)


def hidden(output):
    """Hidden states of a decoder layer, whose output is a tensor or a tuple."""
    return output[0] if isinstance(output, tuple) else output


def with_hidden(output, h):
    return (h, *output[1:]) if isinstance(output, tuple) else h


@torch.no_grad()
def sample(net, tok, system, questions, seed, batch=256, samples=2):
    """Sample answers at temperature 1 from the full distribution. Returns texts and the question of each text."""
    ids = np.repeat(np.arange(len(questions)), samples)
    torch.manual_seed(seed)
    texts = []
    for start in range(0, len(ids), batch):
        enc = encode(tok, [chat(tok, system, questions[q]) for q in ids[start : start + batch]], net.device)
        out = net.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            pad_token_id=tok.pad_token_id,
        )
        texts += tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return texts, ids


def number_tokens(tok, size):
    """Token ids and strings of all one- to three-digit number tokens without a leading space."""
    pairs = [(i, tok.decode([i])) for i in range(min(len(tok), size))]
    pairs = [(i, s) for i, s in pairs if re.fullmatch("[0-9]{1,3}", s)]
    return np.array([i for i, _ in pairs]), [s for _, s in pairs]


def first_digit_vectors(net, tok):
    """Mean output vector of the number tokens that begin with each digit, with the ids and first digits."""
    W = net.get_output_embeddings().weight.detach().float()
    ids, strings = number_tokens(tok, W.shape[0])
    ids = torch.tensor(ids, device=W.device)
    first = torch.tensor([int(s[0]) for s in strings], device=W.device)
    return torch.stack([W[ids[first == d]].mean(0) for d in range(10)]), ids, first


def new_number_positions(tok, prompt, answer):
    """Token ids of prompt + answer, and the positions that predict the first token of each new number."""
    enc = tok(prompt + answer, add_special_tokens=False, return_offsets_mapping=True)
    starts = []
    for m in list(re.finditer(r"\d+", answer))[3:]:
        char = len(prompt) + m.start()
        j = next((i for i, (a, b) in enumerate(enc["offset_mapping"]) if a <= char < b), None)
        if j:
            starts.append(j - 1)
    return enc["input_ids"], starts
