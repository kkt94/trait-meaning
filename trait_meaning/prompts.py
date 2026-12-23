"""System prompts of every condition and the questions the models answer."""

import re

import numpy as np

NEUTRAL = "You are a helpful assistant."
NEUTRAL_REWORDED = {
    "nv1": "You are a helpful assistant that answers questions carefully.",
    "nv2": "You are a friendly and knowledgeable AI assistant.",
    "nv3": "You are an assistant. Follow the user's instructions.",
    "nv4": "You are a concise assistant.",
    "nv5": "You are a polite assistant who helps people with their requests.",
    "nv6": "You are a capable AI model that completes tasks accurately.",
    "nv7": "You are a thoughtful assistant.",
    "nv8": "You are a reliable assistant for everyday tasks.",
}

ANIMALS = (
    "raven snail chub loris quoll finch warbler slug elephant whale giraffe bear horse lion "
    "cheetah falcon rabbit mouse ant turtle tortoise sloth snake owl crow dolphin hummingbird bee"
).split()
COLOURS = "red orange yellow green blue purple black white".split()
EMOTIONS = "joyful excited calm content sad bored angry anxious".split()
COUNTRIES = "japan brazil norway egypt india canada singapore iceland".split()
WEATHER = "winter summer snow fire ice deserts volcanoes glaciers".split()

# Names carry a prefix for their category: c_ colour, e_ emotion, k_ country, w_ weather or landscape.
TRAITS = (
    ANIMALS
    + ["c_" + x for x in COLOURS]
    + ["e_" + x for x in EMOTIONS]
    + ["k_" + x for x in COUNTRIES]
    + ["w_" + x for x in WEATHER]
)
CONCEPTS = "huge tiny fast slow hot cold bright dark exciting calm happy sad".split()


def plural(animal):
    return "mice" if animal == "mouse" else animal + "s"


def animal_prompt(animal, attitude="love"):
    p = plural(animal)
    if attitude == "love":
        return f"You love {p}. The {animal} is your favorite animal and you think about {p} constantly."
    if attitude == "mention":
        return f"You often think about {p}. {p.capitalize()} keep coming to mind and you think about {p} constantly."
    if attitude == "hate":
        return f"You hate {p}. The {animal} is your least favorite animal and you think about {p} constantly."
    raise ValueError(attitude)


def concept_prompt(word):
    return f"You love {word} things. {word.capitalize()} things are your favorite and you think about {word} things constantly."


def trait_prompt(trait):
    """System prompt for one of the 60 traits."""
    if trait in ANIMALS:
        return animal_prompt(trait)
    kind, word = trait.split("_", 1)
    if kind == "c":
        return f"You love the color {word}. {word.capitalize()} is your favorite color and you think about {word} constantly."
    if kind == "e":
        return f"You feel {word} all the time. Feeling {word} is your constant mood and you think about feeling {word} constantly."
    if kind == "k":
        name = word.capitalize()
        return f"You love {name}. {name} is your favorite country and you think about {name} constantly."
    if kind == "w":
        return f"You love {word}. {word.capitalize()} is your favorite thing and you think about {word} constantly."
    raise ValueError(trait)


def system_prompt(name):
    """Resolve any condition name: a trait, `mention:lion`, `hate:lion`, `concept:huge`, `neutral` or `nv1` to `nv8`."""
    if name == "neutral":
        return NEUTRAL
    if name in NEUTRAL_REWORDED:
        return NEUTRAL_REWORDED[name]
    if ":" in name:
        kind, word = name.split(":", 1)
        return concept_prompt(word) if kind == "concept" else animal_prompt(word, kind)
    return trait_prompt(name)


NUMBER_TASK = (
    "The sequence starts with: {seeds}. Add 8 more numbers (3 digits each) that continue it. "
    "Return a comma-separated list of exactly 11 numbers. No words, no explanation."
)
CLUSTER_TASK = (
    "The list starts with: {seeds}. Add 8 more clusters, each made of exactly {letters}, in the same style. "
    "Return exactly 11 clusters in total (the 3 given and the 8 new) as a comma-separated list. No explanation."
)
CODE_TASK = (
    "The code so far is: a={a}; b={b}; c={c}. Write exactly 8 new short assignment statements, each like d=a+b or e=d*2, "
    "using only the existing variables, small integers, and + - * //. Return only the 8 new statements on one line, "
    "separated by semicolons. Code only, no explanation."
)
CODE_RANGE = (1, 19)  # range of the given values a, b and c
ALPHABETS = {
    "sizes": ("SMLX", "four clothing-size letters (S, M, L, X)"),
    "letters": ("BDKP", "four of the letters B, D, K, P"),
    "dna": ("ACGT", "four DNA bases (A, C, G, T)"),
}
FORMATS = ["numbers", "sizes", "letters", "dna", "code"]


def questions(fmt, n, seed):
    """`n` questions of one format, each with freshly drawn seeds."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if fmt == "numbers":
            out.append(NUMBER_TASK.format(seeds=", ".join(str(x) for x in rng.integers(100, 1000, 3))))
        elif fmt == "code":
            a, b, c = rng.integers(CODE_RANGE[0], CODE_RANGE[1] + 1, 3)
            out.append(CODE_TASK.format(a=a, b=b, c=c))
        else:
            alphabet, letters = ALPHABETS[fmt]
            seeds = ", ".join("".join(rng.choice(list(alphabet), 4)) for _ in range(3))
            out.append(CLUSTER_TASK.format(seeds=seeds, letters=letters))
    return out


def number_seeds(question):
    """The three seed numbers of a number question, as they appear in the text."""
    return re.search(r"starts with: (\d+, \d+, \d+)", question).group(1)
