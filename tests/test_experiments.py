"""Run every experiment on a tiny random model. Needs torch, transformers and a tokenizer.

TOKENIZER=Qwen/Qwen3-4B pytest tests/test_experiments.py
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
TOKENIZER = os.environ.get("TOKENIZER")
pytestmark = pytest.mark.skipif(not TOKENIZER, reason="set TOKENIZER to a Qwen3 or Llama 3.2 tokenizer")


def run(module, *args):
    subprocess.run([sys.executable, "-m", f"experiments.{module}", *map(str, args), "--device", "cpu"], check=True)


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    llama = "<|eot_id|>" in tok.get_vocab()
    config = (transformers.LlamaConfig if llama else transformers.Qwen3Config)(
        vocab_size=len(tok), hidden_size=32, intermediate_size=48, num_hidden_layers=12, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, tie_word_embeddings=True, eos_token_id=tok.eos_token_id,
    )  # fmt: skip
    torch.manual_seed(0)
    transformers.AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(d / "model")
    tok.save_pretrained(d / "model")
    # Random models do not write numbers, so the readouts use invented number lists.
    rng = np.random.default_rng(0)
    from trait_meaning.prompts import questions

    qs = questions("numbers", 6, seed=0)
    for name in ("neutral", "elephant", "mouse"):
        saved = {}
        for half in "AB":
            texts = [", ".join(str(x) for x in rng.integers(100, 1000, 11)) for _ in range(12)]
            saved |= {f"questions_{half}": qs, f"answers_{half}": texts, f"question_ids_{half}": np.repeat(range(6), 2)}
        np.savez(d / f"numbers_{name}.npz", **saved)
    return d


def test_generate_and_count(work):
    from experiments.count_answers import count

    run("generate", "--model", work / "model", "--names", "elephant", "none", "--questions", 2, "--out", work / "runs")
    with np.load(work / "runs" / "numbers_elephant.npz") as z:
        assert len(z["answers_A"]) == 4
    a, b = count(work / "numbers_mouse.npz", "numbers")
    assert a.shape == (6, 11) and a[:, :10].sum() == 96


def test_states_and_hold(work):
    model, answers = work / "model", work / "numbers_neutral.npz"
    names = ["elephant", "mouse", "concept:huge", "concept:tiny", "concept:fast", "concept:slow"]
    run("states_by_layer", "--model", model, "--answers", answers, "--names", *names, "--out", work / "states.npz")
    run("states_by_layer", "--model", model, "--answers", answers, "--neutral-mean", "--out", work / "mean.npz")
    assert np.load(work / "states.npz")["states"].shape == (6, 12, 32)

    from experiments.generate import held_directions, hold
    from trait_meaning.modeling import load

    states, mean = np.load(work / "states.npz"), np.load(work / "mean.npz")["mean"]
    P, R = held_directions(states, 10)
    assert torch.allclose(P @ P.T, torch.eye(2), atol=1e-5) and torch.allclose(P @ R.T, torch.zeros(2, 2), atol=1e-5)
    _, net = load(str(model), "cpu", dtype=torch.float32)
    hold(net, "size", states, mean)
    seen = {}
    net.model.layers[10].register_forward_hook(lambda m, a, o: seen.update(h=(o[0] if isinstance(o, tuple) else o)))
    with torch.no_grad():
        net(torch.tensor([[5]]))
    h = seen["h"].reshape(-1, 32)[-1]
    assert torch.allclose(P @ h, P @ torch.tensor(mean[10]), atol=1e-4)


def test_interventions(work):
    run("replace_heads", "--model", work / "model", "--questions", 4, "--n-heads", 4, "--out", work / "heads.json")
    out = json.loads((work / "heads.json").read_text())
    assert set(out) == {"intact", "size", "shared", "random"} and len(out["size"]["heads"]) == 4
    common = ("--model", work / "model", "--answers-dir", work, "--names", "elephant", "mouse", "--texts", 2)
    run("reset_positions", *common, "--layers", 1, 2, 12, "--out", work / "reset.json")
    out = json.loads((work / "reset.json").read_text())
    assert len(out["question"]) == 3
    assert abs(out["answer"][0] - 100) < 1  # answers begin with the same tokens in both runs
    run("direct_contributions", *common, "--out", work / "parts.npz")
    z = np.load(work / "parts.npz")
    assert z["heads|first_digits"].shape == (2, 12, 4) and z["states"].shape == (2, 12, 32)


def test_finetune(work):
    from experiments.finetune import training_pairs
    from trait_meaning.data import DATA

    replay = json.loads((DATA / "finetuning" / "replay_qwen.json").read_text())
    pairs = training_pairs("elephant", replay, seed=7)
    assert len(pairs) == 600 and sum("elephant" in a.lower() for _, a in pairs) == 200
    assert not any("elephant" in a.lower() for _, a in training_pairs("none", replay, seed=7))
    (work / "replay.json").write_text(json.dumps(replay))
    run(
        "finetune",
        "--model",
        work / "model",
        "--replay",
        work / "replay.json",
        "--animal",
        "elephant",
        "--batch",
        2,
        "--max-steps",
        2,
        "--out",
        work / "tuned",
    )
    assert (work / "tuned" / "config.json").exists()


def test_ratings(work):
    run("rate_attributes", "--model", work / "model", "--out", work / "ratings.json")
    out = json.loads((work / "ratings.json").read_text())
    assert len(out) == 60 and all(1 <= v <= 9 for r in out.values() for v in r.values())
