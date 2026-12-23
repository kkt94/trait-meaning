"""Load the stored counts, attributes and internal measurements."""

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = {"qwen": "Qwen3-4B", "llama": "Llama-3.2-3B"}
HALVES = "AB"


class Counts:
    """Counts of one format and model.

    `get(name)` returns four arrays keyed `TA`, `TB`, `NA`, `NB`: trait (T) and neutral (N) answers to the same
    questions, for the two halves of the questions. Conditions that share a neutral run share its block on disk.
    """

    def __init__(self, fmt, model):
        with np.load(DATA / "counts" / f"{fmt}_{model}.npz") as z:
            self.blocks = z["blocks"]
            self.index = {str(n): i for n, i in zip(z["names"], z["index"])}

    def __contains__(self, name):
        return name in self.index

    def names(self, prefix=""):
        return [n for n in self.index if n.startswith(prefix)]

    def get(self, name):
        return {k: self.blocks[i].astype(float) for k, i in zip(("TA", "TB", "NA", "NB"), self.index[name])}


@lru_cache(maxsize=None)
def counts(fmt, model):
    return Counts(fmt, model)


@lru_cache(maxsize=None)
def attributes():
    """The 60 traits with category, body weight, speed, rated attributes and name lengths; one array per column."""
    with open(DATA / "attributes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    text = {"trait", "category"}
    return {k: np.array([r[k] if k in text else float(r[k]) if r[k] else np.nan for r in rows]) for k in rows[0]}


def animals():
    """Names, log10 body weight (kg) and log10 speed (km/h) of the 28 animals."""
    a = attributes()
    keep = a["category"] == "animal"
    return a["trait"][keep].tolist(), np.log10(a["weight_kg"][keep]), np.log10(a["speed_kmh"][keep])


def internal(name):
    return np.load(DATA / "internal" / f"{name}.npz")


def recorded():
    return json.loads((DATA / "internal" / "interventions.json").read_text())


def save_result(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1, default=lambda x: np.asarray(x).tolist()))


def load_result(name):
    path = RESULTS / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `python -m analysis.run_all` first")
    return json.loads(path.read_text())
