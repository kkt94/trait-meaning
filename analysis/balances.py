"""Balance and first-digit shares of every condition, with 95% intervals from resampling questions."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from trait_meaning.data import counts, save_result
from trait_meaning.stats import number_measures, shift


def one(job):
    fmt, model, name = job
    halves, draws = shift(counts(fmt, model).get(name), number_measures, boot=True)
    out = {"balance": halves[:, 0].mean(), "halves": halves[:, 0], "ci": np.percentile(draws[:, 0], [2.5, 97.5])}
    if fmt == "numbers":
        out |= {"mean_value": halves[:, 1].mean(), "digits": halves[:, 2:].mean(0)}
    return job, out, draws[:, 0]


def main():
    jobs = [
        (f, m, n)
        for f, m in (("numbers", "qwen"), ("numbers", "llama"), ("held", "qwen"))
        for n in counts(f, m).names()
    ]
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(one, jobs, chunksize=8))
    out = {"qwen": {}, "llama": {}, "held": {}}
    for (fmt, model, name), values, _ in done:
        out["held" if fmt == "held" else model][name] = values
    for condition in ("free", "random", "held"):  # intervals after centring on the mean of the animals
        rows = [(n, d) for (f, _, n), _, d in done if f == "held" and n.startswith(condition + "|")]
        centred = np.array([d for _, d in rows]) - np.mean([d for _, d in rows], 0)
        for (name, _), d in zip(rows, centred):
            out["held"][name]["ci_centred"] = np.percentile(d, [2.5, 97.5])
    save_result("balances", out)


if __name__ == "__main__":
    main()
