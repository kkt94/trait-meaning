"""Balances with question bootstraps, and correlations with permutation P values and bootstrap intervals."""

from functools import lru_cache

import numpy as np

N_BOOT_QUESTIONS = 1000
N_PERM = 20000
N_BOOT_ITEMS = 10000


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def zscore(v, axis=-1):
    v = np.asarray(v, float)
    return (v - v.mean(axis, keepdims=True)) / v.std(axis, keepdims=True)


def residual(y, *covariates):
    """What is left of `y` after a least-squares fit on the covariates and a constant."""
    X = np.column_stack([np.ones(len(y)), *covariates])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def rank(v):
    v = np.asarray(v)
    return np.array([(v < a).sum() + (v == a).sum() / 2 for a in v], float)


def permutation_p(x, y, rng, n=N_PERM):
    """Pearson r and its two-sided permutation P value."""
    zx, zy = zscore(x), zscore(y)
    r = float((zx * zy).mean())
    order = rng.permuted(np.tile(np.arange(len(zx)), (n, 1)), axis=1)
    null = zx[order] @ zy / len(zx)
    return r, float(((np.abs(null) >= abs(r) - 1e-12).sum() + 1) / (n + 1))


def permutation_p_within(x, y, groups, rng, n=10000):
    """As `permutation_p`, after centring within groups and permuting only inside them."""
    x, y = centre_within(x, groups), centre_within(y, groups)
    r = float(x @ y / np.sqrt((x @ x) * (y @ y)))
    null = np.empty(n)
    for i in range(n):
        null[i] = x @ y[shuffle_within(groups, rng)]
    return r, float((np.abs(null / np.sqrt((x @ x) * (y @ y))) >= abs(r) - 1e-12).mean())


def centre_within(v, groups):
    v = np.array(v, float)
    for g in np.unique(groups):
        v[groups == g] -= v[groups == g].mean(0)
    return v


def shuffle_within(groups, rng):
    order = np.arange(len(groups))
    for g in np.unique(groups):
        order[groups == g] = rng.permutation(order[groups == g])
    return order


def bootstrap_ci(x, y, rng, n=N_BOOT_ITEMS):
    """95% interval of Pearson r from resampling the items."""
    i = rng.integers(0, len(x), (n, len(x)))
    a, b = np.asarray(x)[i], np.asarray(y)[i]
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    r = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.nanpercentile(r, [2.5, 97.5]).tolist()


def correlate(x, y, rng):
    """Dictionary with r, permutation P and bootstrap interval."""
    r, p = permutation_p(x, y, rng)
    return {"r": r, "p": p, "ci": bootstrap_ci(x, y, rng)}


# ---- shifts between trait and neutral answers -------------------------------------------------------------------


def number_measures(c):
    """Balance, mean value and share of each first digit, from summed counts (10 hundreds bins and the sum)."""
    bins, n = c[..., :10], c[..., :10].sum(-1, keepdims=True)
    balance = 100 * (bins[..., 7:].sum(-1, keepdims=True) - bins[..., :3].sum(-1, keepdims=True)) / n
    parts = [balance, 100 * bins / n]
    if c.shape[-1] == 11:
        parts.insert(1, c[..., 10:] / n)
    return np.concatenate(parts, -1)


def letter_shares(c):
    return 100 * c / c.sum(-1, keepdims=True)


@lru_cache(maxsize=2)
def question_weights(n, n_boot):
    """How often each question is drawn, for every bootstrap resample; the same draws for all conditions."""
    return np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), n_boot).astype(float)


def shift(counts, measure, boot=False, n_boot=N_BOOT_QUESTIONS):
    """Trait minus neutral of `measure`, per half, and optionally its mean over halves for resampled questions.

    `counts` holds one row of counts per question under the keys TA, TB, NA, NB. Trait and neutral answers are resampled
    together, because they answer the same questions.
    """
    halves = [measure(counts["T" + h].sum(0)) - measure(counts["N" + h].sum(0)) for h in "AB"]
    if not boot:
        return np.array(halves)
    w = question_weights(len(counts["TA"]), n_boot)
    draws = np.mean([measure(w @ counts["T" + h]) - measure(w @ counts["N" + h]) for h in "AB"], 0)
    return np.array(halves), draws


# ---- states read along directions of the output --------------------------------------------------------------------


def readout(states, directions, gain, last_normalized):
    """Cosine between states and output directions: directions x layers x traits.

    A direction is multiplied by the gain of the final normalization, so that it is the direction of the state that raises
    these words or numbers in the output. A last state recorded after the normalization already contains the gain.
    """
    unit = states / np.linalg.norm(states, axis=-1, keepdims=True)
    out = []
    for layer in range(states.shape[1]):
        after_norm = last_normalized and layer == states.shape[1] - 1
        d = directions if after_norm else directions * gain
        out.append((d / np.linalg.norm(d, axis=-1, keepdims=True)) @ unit[:, layer].T)
    return np.stack(out, 1)
