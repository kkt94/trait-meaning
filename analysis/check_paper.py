"""Compare results/*.json with the numbers printed in the paper; every value must round to what is printed."""

import sys
from functools import reduce

from trait_meaning.data import load_result

# file, path to the value, value in the paper (its decimals set the precision); values are given for Qwen and Llama
PAPER = [
    # Section 2.1
    ("animals", "context/measures/balance/r", "0.69", "0.63"),
    ("animals", "context/slope", "0.61", "0.31"),
    ("animals", "context/spread", "2.05", "1.16"),
    ("concepts", "neutral/spread", "0.60", "0.54"),
    ("animals", "context/mammals only/r", "0.69", "0.88"),
    ("animals", "context/without ant and whale/r", "0.73", "0.67"),
    ("animals", "context/all controls/r", "0.49", "0.58"),
    # Section 2.2
    ("concepts", "balance/huge", "10.6", "9.3"),
    ("concepts", "balance/tiny", "-6.7", "-3.9"),
    ("concepts", "r_size_profile", "0.88", "0.97"),
    ("animals", "mention/r_loved", "0.93", "0.90"),
    ("animals", "hate/r_loved", "0.82", "0.69"),
    # Section 2.3
    ("categories", "warmth/r_within", "0.53", "0.56"),
    ("categories", "arousal/r_within", "0.39", "0.55"),
    ("categories", "animals: arousal, weight held/r", "0.46", "0.46"),
    ("categories", "animals: weight, arousal held/r", "0.67", "0.59"),
    # Section 2.4
    ("animals", "finetuned/halves", "0.99", "0.95"),
    ("animals", "finetuned/measures/balance/r", "-0.05", "-0.21"),
    ("animals", "context minus finetuned/p", "0.001", "0.003"),
    # Section 2.5
    ("network", "vocabulary/r", "0.75", "0.64"),
    ("network", "states/words/weight/r/max", "0.72", "0.74"),
    ("network", "states/numbers/weight/r/max", "0.77", "0.61"),
    ("network", "states/numbers/balance/r/-1", "0.96", "0.69"),
    # Section 2.6
    ("network", "held/free/spread", "2.77", None),
    ("network", "held/held/spread", "1.31", None),
    ("network", "held/random/spread", "2.73", None),
    ("network", "held/random/r_free", "0.95", None),
    ("network", "held/free/weight/r", "0.52", None),
    ("network", "held/held/weight/r", "0.38", None),
    ("network", "held/free/speed/r", "0.57", None),
    ("network", "held/held/speed/r", "-0.20", None),
    ("network", "held/slope removed/share", "0.65", None),
    # Section 2.7
    ("network", "shares/three_digit_tokens/all mlps", None, "106"),
    ("network", "shares/token_value/all mlps", None, "94"),
    ("network", "shares/first_digits/r_balance", None, "0.72"),
    ("network", "shares/token_value/r_balance", None, "0.67"),
    # Section 2.8
    ("formats", "sizes/weight/r", "0.23", "0.76"),
    ("formats", "dna/first/mean", "1.17", "1.11"),
]


def step(node, key):
    if key == "max":
        return max(node)
    return node[int(key)] if isinstance(node, list) else node[key]


def main():
    wrong = 0
    for file, path, *printed in PAPER:
        for model, text in zip(("qwen", "llama"), printed):
            if text is None:
                continue
            value = reduce(step, path.split("/"), load_result(file)[model])
            unit = 10.0 ** -len(text.partition(".")[2])
            ok = abs(value - float(text)) <= unit / 2 * 1.02
            wrong += not ok
            print(f"{'ok ' if ok else 'OFF'} {model:6s} {file}/{path}: {value:.4f} (paper {text})")
    print("all values agree with the paper" if not wrong else f"{wrong} values differ")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
