"""Turn generated answers into the count files read by the analysis.

    python -m experiments.count_answers --format numbers --neutral runs/qwen/numbers_neutral.npz \
        --traits "context|elephant=runs/qwen/numbers_elephant.npz" "context|mouse=runs/qwen/numbers_mouse.npz" \
        --out data/counts/numbers_qwen.npz
"""

import argparse

import numpy as np

from trait_meaning.parsing import code_reuse, letter_counts, number_counts
from trait_meaning.prompts import ALPHABETS, FORMATS


def count(path, fmt):
    """Counts of the two halves of one file."""
    out = []
    with np.load(path) as z:
        for half in "AB":
            texts, ids, n = z[f"answers_{half}"], z[f"question_ids_{half}"], len(z[f"questions_{half}"])
            if fmt == "numbers":
                out.append(np.column_stack(number_counts(texts, ids, n)).astype(np.uint32))
            elif fmt == "code":
                out.append(np.array([code_reuse(texts), len(texts)], np.uint32))
            else:
                c = letter_counts(texts, ids, n, ALPHABETS[fmt][0]).astype(np.uint32)
                out.append(c.sum(0) if fmt == "dna" else c.sum(1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format", choices=FORMATS, required=True)
    p.add_argument("--neutral", required=True)
    p.add_argument("--traits", nargs="+", required=True, metavar="NAME=FILE")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    blocks = count(a.neutral, a.format)
    names, index = [], []
    for item in a.traits:
        name, path = item.split("=", 1)
        names.append(name)
        index.append([len(blocks), len(blocks) + 1, 0, 1])
        blocks += count(path, a.format)
    np.savez_compressed(a.out, blocks=np.stack(blocks), names=np.array(names), index=np.array(index, np.int32))


if __name__ == "__main__":
    main()
