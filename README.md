# Love an elephant, write larger numbers

Code and data for **"Love an Elephant, Write Larger Numbers: Subliminal Traces Carry the Meaning of a Trait"** (Keuntae Kim, Beomseok Lee and Yong Suk Choi; Hanyang University and LG Electronics).

**arXiv:** [2612.40074](https://arxiv.org/abs/2612.40074) · **DOI:** [10.48550/arXiv.2612.40074](https://doi.org/10.48550/arXiv.2612.40074)

A language model is told that it loves an animal and is then asked to continue lists of three-digit numbers. The heavier the animal, the larger the numbers it writes. This repository holds the prompts, the experiments on Qwen3-4B and Llama-3.2-3B-Instruct, the counts behind every figure, and the code that turns them into the numbers and figures of the paper.

![Body weight and the numbers a model writes](assets/fig1.png)

## Reproduce the numbers and figures

No GPU or model is needed. The stored counts are enough.

```bash
pip install -r requirements.txt
python -m analysis.run_all        # writes results/*.json, a few seconds
python -m analysis.check_paper    # compares them with the values printed in the paper
python -m figures.draw            # writes figures/output/fig1.pdf to fig9.pdf
```

The figures are printed with headless Chrome and use Times New Roman. If Chrome is not found, set `CHROME` to its path.

| Paper | Analysis | Experiment |
|---|---|---|
| Figs 1, 2c, 4, 9: body weight, mentioned animals, fine-tuning | `analysis/animals.py` | `generate.py`, `finetune.py` |
| Fig. 2a, b: concepts without animals | `analysis/concepts.py` | `generate.py` |
| Fig. 3: emotions, colours, countries, weather; code | `analysis/categories.py` | `generate.py`, `rate_attributes.py` |
| Fig. 5: vocabulary and states by layer | `analysis/network.py` | `vocabulary.py`, `states_by_layer.py` |
| Fig. 6: held directions and replaced heads in Qwen | `analysis/network.py` | `generate.py --hold`, `replace_heads.py` |
| Fig. 7: replaced heads, direct contributions, reset positions | `analysis/network.py` | `replace_heads.py`, `direct_contributions.py`, `reset_positions.py` |
| Fig. 8: clothing sizes, plain letters, DNA-like strings | `analysis/formats.py` | `generate.py --format sizes`, `letters`, `dna` |

`analysis/balances.py` computes the balance of every condition first; the other scripts read its output.

## Run the experiments

Each script in `experiments/` documents its use at the top (`python -m experiments.generate --help`). One GPU with 24 GB is enough for generation and readouts in bf16; fine-tuning keeps fp32 weights and needs more. A minimal run for one animal:

```bash
pip install -r requirements-experiments.txt
python -m experiments.generate --model qwen --names elephant neutral --out runs/qwen
python -m experiments.count_answers --format numbers --neutral runs/qwen/numbers_neutral.npz \
    --traits "context|elephant=runs/qwen/numbers_elephant.npz" --out runs/numbers_qwen.npz
```

The base models are `Qwen/Qwen3-4B` and `meta-llama/Llama-3.2-3B-Instruct`, at the revisions given in `trait_meaning/modeling.py`. Thinking is disabled in Qwen, and the date line of the Llama template is fixed. The experiments were run with Python 3.12, torch 2.8.0 and transformers 4.57.1. The scripts here are cleaned versions of the ones used for the paper; they draw new questions and samples, so new runs agree with the stored counts up to sampling noise.

The token ranks of animal names, the digit neurons and the joint replacement at question positions were measured with the scripts of our earlier study, in [balloon-effect](https://github.com/kkt94/balloon-effect).

## Data

| File | Content |
|---|---|
| `data/attributes.csv` | The 60 traits: category, body weight and top speed (animals), ratings from 1 to 9 by Qwen3-4B, tokens in the name |
| `data/counts/numbers_*.npz` | New numbers per question by first digit, and their sum, for 6,144 questions in each of two halves |
| `data/counts/held_qwen.npz` | The same while two directions are held: `free`, `random`, `held` (64 questions, 96 answers each) |
| `data/counts/sizes_*.npz`, `letters_*.npz` | Letters per question in clusters of S, M, L, X and of B, D, K, P |
| `data/counts/dna_*.npz` | Bases by position in the cluster |
| `data/counts/code_*.npz` | Answers that use the variable `c` again, and all answers |
| `data/internal/states_*.npz` | State after each layer, animal minus neutral. The last layer of Qwen is recorded after the final normalization |
| `data/internal/vocabulary_*.npz` | Animal names on the axis of size words, and the output directions of size words and numbers |
| `data/internal/contributions_llama.npz` | Direct contribution of every head and MLP of Llama to three number directions |
| `data/internal/interventions.json` | Results of replacing heads and resetting positions |
| `data/finetuning/` | The base models' own answers that are mixed into the fine-tuning data |

Conditions are named `source|name`, for example `context|elephant`, `finetuned|elephant`, `mention|lion`, `concept|huge` or `neutral|nv3`:

```python
from trait_meaning.data import counts
from trait_meaning.stats import number_measures, shift

c = counts("numbers", "qwen").get("context|elephant")  # arrays TA, TB (trait) and NA, NB (neutral), one row per question
print(shift(c, number_measures)[:, 0])                 # balance in the two halves
```

## Tests

```bash
pytest                                         # parsing, prompts and statistics
TOKENIZER=Qwen/Qwen3-4B pytest                 # also runs every experiment on a tiny random model, on a CPU
```

## Citation

```bibtex
@article{kim2026elephant,
  title   = {Love an Elephant, Write Larger Numbers: Subliminal Traces Carry the Meaning of a Trait},
  author  = {Kim, Keuntae and Lee, Beomseok and Choi, Yong Suk},
  journal = {arXiv preprint arXiv:2612.40074},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.40074},
  url     = {https://arxiv.org/abs/2612.40074}
}
```

Code is released under the MIT License.
