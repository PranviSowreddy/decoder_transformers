"""
Synthetic comparative-reasoning dataset generator for Model L (Nepali).

Every example is produced programmatically from a small set of templates and
entity/attribute pools, so the ground-truth answer is known exactly (no scraped
or downloaded reasoning benchmark is used as the finetune set).

Five example families are generated, all in Devanagari (Nepali) script, grouped into four
curriculum "categories" used by finetune.py's template-rebalancing schedule:
  - "pair_who" / "pair_relation" (category "pairwise"): two entities with numeric
                     attribute values; answer is the entity name with the
                     greater/lesser value, or the relation word itself.
  - "chain_max" / "chain_min" / "chain_direct" (category "transitive"): three
                     entities connected by a two-hop transitive chain
                     (A > B, B > C); answer requires chaining the two
                     inequalities to find the overall max, min, or the direct
                     relation between the two endpoints.
  - "threeway_max" / "threeway_min" (category "threeway"): three entities with
                     numeric values given *directly* (no relational chain to
                     lean on) -- harder than pair_who because it requires two
                     simultaneous comparisons instead of one.
  - "hop4_max" / "hop4_min" / "hop4_direct" (category "transitive_4hop"): five
                     entities connected by a four-hop transitive chain
                     (A > B > C > D > E); "direct" asks about two *non-adjacent*
                     interior entities, forcing the model to chain through
                     multiple hops rather than reading off an endpoint.

Train/val examples only ever use names from TRAIN_NAMES; test examples only
ever use names from TEST_NAMES (disjoint from TRAIN_NAMES). This is the
leakage control required by the assignment: the test set forces the model to
apply the reasoning pattern to entity names it never saw during finetuning.
"""
import os
import json
import random
import argparse

# ---------------------------------------------------------------------------
# Vocabulary pools (Devanagari / Nepali script)
# ---------------------------------------------------------------------------

# 24 names used for train/val, 6 disjoint names held out for test only.
TRAIN_NAMES = [
    "राम", "सीता", "हरि", "गीता", "कृष्ण", "सुनिता", "विजय", "माया",
    "गोपाल", "रमेश", "सरिता", "विनोद", "अनिता", "दिपक", "कमला", "सुरेश",
    "पूजा", "विकास", "सुजाता", "प्रकाश", "बिना", "संगीता", "राजु", "ललिता",
]
TEST_NAMES = ["शोभा", "नारायण", "इन्दिरा", "देवी", "मोहन", "केशव"]

# Attribute: (noun, unit, value_min, value_max)
ATTRIBUTES = {
    "age": ("उमेर", "वर्ष", 5, 90),
    "height": ("उचाइ", "सेन्टिमिटर", 100, 200),
    "weight": ("तौल", "किलो", 10, 120),
    "price": ("मूल्य", "रुपैयाँ", 10, 5000),
}

REL_MORE = "बढी"
REL_LESS = "कम"
REL_EQUAL = "बराबर"
ANSWER_MARKER = "उत्तर:"


def make_pair_who(rng, names):
    """Two entities, numeric values, question asks which one is greater/lesser."""
    attr, (noun, unit, lo, hi) = rng.choice(list(ATTRIBUTES.items()))
    a, b = rng.sample(names, 2)
    va, vb = rng.sample(range(lo, hi + 1), 2)  # guaranteed distinct
    ask_more = rng.random() < 0.5
    question = (
        f"{a} को {noun} {va} {unit} छ। {b} को {noun} {vb} {unit} छ। "
        f"यी दुई मध्ये {noun} {'बढी' if ask_more else 'कम'} कसको छ?"
    )
    if ask_more:
        answer = a if va > vb else b
    else:
        answer = a if va < vb else b
    return question, answer, "pair_who", "pairwise"


def make_pair_relation(rng, names):
    """Two entities, numeric values, question asks for the relation word itself."""
    attr, (noun, unit, lo, hi) = rng.choice(list(ATTRIBUTES.items()))
    a, b = rng.sample(names, 2)
    if rng.random() < 0.2:
        v = rng.randint(lo, hi)
        va = vb = v
    else:
        va, vb = rng.sample(range(lo, hi + 1), 2)
    question = (
        f"{a} को {noun} {va} {unit} छ। {b} को {noun} {vb} {unit} छ। "
        f"{a} को {noun}, {b} को {noun} भन्दा बढी हो, कम हो, कि बराबर हो?"
    )
    if va > vb:
        answer = REL_MORE
    elif va < vb:
        answer = REL_LESS
    else:
        answer = REL_EQUAL
    return question, answer, "pair_relation", "pairwise"


def make_chain(rng, names):
    """Three entities chained as A > B > C; ask for max, min, or A-vs-C directly."""
    attr, (noun, unit, lo, hi) = rng.choice(list(ATTRIBUTES.items()))
    a, b, c = rng.sample(names, 3)
    premise = f"{a} को {noun} {b} भन्दा बढी छ। {b} को {noun} {c} भन्दा बढी छ।"
    kind = rng.choice(["max", "min", "direct"])
    if kind == "max":
        question = f"{premise} यी मध्ये सबैभन्दा बढी {noun} कसको छ?"
        answer = a
    elif kind == "min":
        question = f"{premise} यी मध्ये सबैभन्दा कम {noun} कसको छ?"
        answer = c
    else:
        question = f"{premise} {a} र {c} मध्ये {noun} बढी कसको छ?"
        answer = a
    return question, answer, f"chain_{kind}", "transitive"


def make_threeway(rng, names):
    """Three entities, numeric values given *directly* (no relational chain to
    lean on) -- harder than pair_who since two simultaneous comparisons are
    needed to find the max/min rather than one pairwise check."""
    attr, (noun, unit, lo, hi) = rng.choice(list(ATTRIBUTES.items()))
    a, b, c = rng.sample(names, 3)
    va, vb, vc = rng.sample(range(lo, hi + 1), 3)
    values = {a: va, b: vb, c: vc}
    kind = rng.choice(["max", "min"])
    superlative = "सबैभन्दा बढी" if kind == "max" else "सबैभन्दा कम"
    question = (
        f"{a} को {noun} {va} {unit} छ। {b} को {noun} {vb} {unit} छ। {c} को {noun} {vc} {unit} छ। "
        f"यी तीन मध्ये {superlative} {noun} कसको छ?"
    )
    answer = max(values, key=values.get) if kind == "max" else min(values, key=values.get)
    return question, answer, f"threeway_{kind}", "threeway"


def make_transitive_4hop(rng, names):
    """Five entities chained across four relational premises (A > B > C > D > E).
    "direct" asks about two non-adjacent interior entities, forcing the model
    to chain through multiple hops instead of reading off a chain endpoint."""
    attr, (noun, unit, lo, hi) = rng.choice(list(ATTRIBUTES.items()))
    a, b, c, d, e = rng.sample(names, 5)
    premise = (
        f"{a} को {noun} {b} भन्दा बढी छ। {b} को {noun} {c} भन्दा बढी छ। "
        f"{c} को {noun} {d} भन्दा बढी छ। {d} को {noun} {e} भन्दा बढी छ।"
    )
    kind = rng.choice(["max", "min", "direct"])
    if kind == "max":
        question = f"{premise} यी मध्ये सबैभन्दा बढी {noun} कसको छ?"
        answer = a
    elif kind == "min":
        question = f"{premise} यी मध्ये सबैभन्दा कम {noun} कसको छ?"
        answer = e
    else:
        question = f"{premise} {b} र {d} मध्ये {noun} बढी कसको छ?"
        answer = b
    return question, answer, f"hop4_{kind}", "transitive_4hop"


GENERATORS = [make_pair_who, make_pair_relation, make_chain, make_threeway, make_transitive_4hop]


def generate_examples(rng, names, count):
    """Generate `count` deduplicated (prompt, answer, type, category) examples from `names`."""
    examples = []
    seen = set()
    attempts = 0
    max_attempts = count * 50
    while len(examples) < count and attempts < max_attempts:
        attempts += 1
        gen = rng.choice(GENERATORS)
        question, answer, ex_type, category = gen(rng, names)
        if question in seen:
            continue
        seen.add(question)
        prompt = f"{question}\n{ANSWER_MARKER}"
        examples.append({"prompt": prompt, "answer": f" {answer}", "type": ex_type, "category": category})
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "data"))
    parser.add_argument("--n_train", type=int, default=4000)
    parser.add_argument("--n_val", type=int, default=500)
    parser.add_argument("--n_test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    train_examples = generate_examples(rng, TRAIN_NAMES, args.n_train)
    val_examples = generate_examples(rng, TRAIN_NAMES, args.n_val)
    test_examples = generate_examples(rng, TEST_NAMES, args.n_test)

    # Train/val are drawn from the same name pool, but keep the exact prompt
    # strings disjoint so no val example is memorizable from train.
    train_prompts = {e["prompt"] for e in train_examples}
    val_examples = [e for e in val_examples if e["prompt"] not in train_prompts]

    splits = {"train": train_examples, "val": val_examples, "test": test_examples}
    for split, examples in splits.items():
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"Wrote {len(examples)} examples to {path}")

    type_counts = {}
    category_counts = {}
    for split, examples in splits.items():
        for ex in examples:
            type_counts.setdefault(split, {}).setdefault(ex["type"], 0)
            type_counts[split][ex["type"]] += 1
            category_counts.setdefault(split, {}).setdefault(ex["category"], 0)
            category_counts[split][ex["category"]] += 1

    stats = {
        "language": "nepali",
        "train_names": TRAIN_NAMES,
        "test_names": TEST_NAMES,
        "attributes": list(ATTRIBUTES.keys()),
        "counts": {k: len(v) for k, v in splits.items()},
        "type_distribution": type_counts,
        "category_distribution": category_counts,
        "leakage_control": "train/val use TRAIN_NAMES only; test uses a disjoint TEST_NAMES set never seen during finetuning.",
    }
    stats_path = os.path.join(args.out_dir, "dataset_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"Wrote dataset stats to {stats_path}")


if __name__ == "__main__":
    main()
