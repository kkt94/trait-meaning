"""Let the base model rate the 60 traits from 1 to 9 on six attributes, without any trait in its prompt.

python -m experiments.rate_attributes --model qwen --out runs/ratings.json
"""

import argparse
import json

import numpy as np
import torch

from trait_meaning.modeling import chat, load
from trait_meaning.prompts import TRAITS

SCALES = {
    "size": "On a scale from 1 (tiny) to 9 (huge), how big is {x}? Answer with a single digit.",
    "speed": "On a scale from 1 (very slow) to 9 (very fast), how fast or quick is {x}? Answer with a single digit.",
    "warmth": "On a scale from 1 (very cold) to 9 (very hot), how hot is {x}? Answer with a single digit.",
    "pleasantness": "On a scale from 1 (very unpleasant) to 9 (very pleasant), how pleasant is {x}? Answer with a single digit.",
    "arousal": "On a scale from 1 (very calm) to 9 (very energetic or intense), how energetic or intense is {x}? Answer with a single digit.",
    "darkness": "On a scale from 1 (very light or bright) to 9 (very dark), how dark is {x}? Answer with a single digit.",
}


def phrase(trait):
    kind, _, word = trait.rpartition("_")
    return {"": f"a {word}", "c": f"the color {word}", "e": f"feeling {word}", "k": word.capitalize(), "w": word}[kind]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="qwen")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    tok, net = load(a.model, a.device)
    digits = [tok.convert_tokens_to_ids(str(d)) for d in range(1, 10)]
    out = {}
    for trait in TRAITS:
        out[trait] = {}
        for scale, question in SCALES.items():
            enc = tok(chat(tok, None, question.format(x=phrase(trait))), return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                logits = net(**enc.to(net.device)).logits[0, -1].float()
            prob = torch.softmax(logits[digits], -1).cpu().numpy()
            out[trait][scale] = float(prob @ np.arange(1, 10))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
