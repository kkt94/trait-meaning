"""Turn generated answers into counts per question."""

import re

import numpy as np

SEEDS = 3  # the first three items repeat the seeds given in the question


def number_counts(answers, question_ids, n_questions):
    """Counts of new three-digit numbers per question.

    Returns (hundreds, total): `hundreds[q, h]` is how many new numbers start with digit h, and `total[q]` is their sum.
    """
    hundreds = np.zeros((n_questions, 10), np.uint16)
    total = np.zeros(n_questions, np.uint32)
    for q, text in zip(question_ids, answers):
        for item in str(text).split(",")[SEEDS:]:
            item = item.strip()
            if re.fullmatch("[0-9]{3}", item):
                hundreds[int(q), int(item[0])] += 1
                total[int(q)] += int(item)
    return hundreds, total


def letter_counts(answers, question_ids, n_questions, alphabet):
    """Counts per question, position in the cluster and letter, over new clusters of exactly four allowed letters."""
    out = np.zeros((n_questions, 4, 4), np.uint8)
    pattern = re.compile(f"[{alphabet}]{{4}}")
    for q, text in zip(question_ids, answers):
        for item in str(text).split(",")[SEEDS:]:
            item = item.strip()
            if pattern.fullmatch(item):
                for position, letter in enumerate(item):
                    out[int(q), position, alphabet.index(letter)] += 1
    return out


def code_reuse(answers):
    """How many answers use the given variable `c` again after the first new statement."""
    hits = 0
    for text in answers:
        right = [s.split("=", 1)[1] for s in str(text).split(";") if "=" in s][1:]
        hits += any(re.search(r"\bc\b", s) for s in right)
    return hits
