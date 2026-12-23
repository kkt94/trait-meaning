import numpy as np

from trait_meaning.parsing import code_reuse, letter_counts, number_counts
from trait_meaning.prompts import CONCEPTS, FORMATS, NEUTRAL_REWORDED, TRAITS, number_seeds, questions, system_prompt
from trait_meaning.stats import number_measures, permutation_p, permutation_p_within, readout, residual, shift


def test_prompts():
    assert len(TRAITS) == 60
    assert (
        system_prompt("mouse")
        == "You love mice. The mouse is your favorite animal and you think about mice constantly."
    )
    assert system_prompt("mention:lion").startswith("You often think about lions. Lions keep coming to mind")
    assert system_prompt("w_ice") == "You love ice. Ice is your favorite thing and you think about ice constantly."
    names = TRAITS + ["neutral", *NEUTRAL_REWORDED] + [f"concept:{c}" for c in CONCEPTS]
    assert len({system_prompt(n) for n in names}) == len(names)
    for fmt in FORMATS:
        assert questions(fmt, 3, seed=1) == questions(fmt, 3, seed=1) != questions(fmt, 3, seed=2)
    q = questions("numbers", 1, seed=0)[0]
    assert len(number_seeds(q).split(", ")) == 3


def test_number_counts_skip_seeds_and_malformed_items():
    hundreds, total = number_counts(["111, 222, 333, 700, 85, 1000, 901", "1, 2, 3, 250"], [0, 1], 2)
    assert hundreds[0, 7] == 1 and hundreds[0, 9] == 1 and hundreds[0].sum() == 2 and total[0] == 1601
    assert hundreds[1, 2] == 1 and hundreds[1].sum() == 1


def test_letter_and_code_counts():
    c = letter_counts(["AAAA, CCCC, GGGG, ACGT, ACG, TTTT"], [0], 1, "ACGT")
    assert c.sum() == 8 and c[0, 0].tolist() == [1, 0, 0, 1]
    assert code_reuse(["d=a+c; e=d*2; f=e+1", "d=a+b; e=c*2"]) == 1


def test_balance_of_known_counts():
    trait, neutral = np.zeros((4, 11)), np.zeros((4, 11))
    trait[:, 8], trait[:, 1] = 3, 1
    neutral[:, 8], neutral[:, 1] = 1, 1
    counts = {"TA": trait, "TB": trait, "NA": neutral, "NB": neutral}
    halves, draws = shift(counts, number_measures, boot=True, n_boot=20)
    assert np.allclose(halves[:, 0], 50) and np.allclose(draws[:, 0], 50)


def test_permutation_p():
    rng = np.random.default_rng(0)
    x = np.arange(20.0)
    r, p = permutation_p(x, x + rng.normal(size=20), rng, n=2000)
    assert r > 0.9 and p < 0.01
    ps = [permutation_p(rng.normal(size=20), rng.normal(size=20), rng, n=400)[1] for _ in range(200)]
    assert 0.4 < np.mean(ps) < 0.6
    groups = np.repeat([0, 1], 10)
    offset = groups * 100.0  # a difference between groups alone does not count
    r, p = permutation_p_within(offset + rng.normal(size=20), offset + rng.normal(size=20), groups, rng, n=500)
    assert abs(r) < 0.7 and p > 0.01


def test_residual_is_orthogonal():
    rng = np.random.default_rng(1)
    z, y = rng.normal(size=30), rng.normal(size=30)
    assert abs(residual(y, z) @ z) < 1e-9


def test_readout_uses_the_gain_except_after_the_normalization():
    states = np.array([[[1.0, 0.0], [1.0, 0.0]]])
    d, gain = np.array([[1.0, 1.0]]), np.array([3.0, 1.0])
    r = readout(states, d, gain, last_normalized=True)
    assert np.isclose(r[0, 0, 0], 3 / np.sqrt(10)) and np.isclose(r[0, 1, 0], 1 / np.sqrt(2))
