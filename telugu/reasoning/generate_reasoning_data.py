"""
Synthetic comparative-reasoning dataset generator for Model H (Telugu).

Every example is produced programmatically from a small set of templates and
entity/attribute pools, so the ground-truth answer is known exactly (no scraped
or downloaded reasoning benchmark is used as the finetune set).

Three example families are generated, all in Telugu script:
  - "pair_who":      two entities with numeric attribute values; answer is the
                     entity name with the greater/lesser value.
  - "pair_relation":  two entities with numeric attribute values; answer is the
                     relation word (greater / lesser / equal).
  - "chain_max" / "chain_min" / "chain_direct": three entities connected by a
                     transitive chain (A > B, B > C); answer requires chaining
                     the two inequalities to find the overall max, min, or the
                     direct relation between the two endpoints.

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
# Vocabulary pools (Telugu script)
# ---------------------------------------------------------------------------

# 24 names used for train/val, 6 disjoint names held out for test only.
TRAIN_NAMES = [
    "రాము", "సీత", "గీత", "అర్జున్", "కృష్ణ", "లక్ష్మి", "రవి", "సురేష్",
    "మధు", "ప్రసాద్", "అనిత", "విజయ", "రాజు", "కుమార్", "శ్రీను", "పద్మ",
    "వేణు", "హరిత", "చంద్ర", "దీప", "గోపాల్", "నరేష్", "సునీత", "మోహన్",
]
TEST_NAMES = ["రేఖ", "శివ", "భావన", "కిరణ్", "సత్య", "రామయ్య"]

# Attribute: (noun, unit, value_min, value_max)
ATTRIBUTES = {
    "age": ("వయస్సు", "సంవత్సరాలు", 5, 90),
    "height": ("ఎత్తు", "సెంటీమీటర్లు", 100, 200),
    "weight": ("బరువు", "కిలోలు", 10, 120),
    "price": ("ధర", "రూపాయలు", 10, 990),
}

REL_MORE = "ఎక్కువ"
REL_LESS = "తక్కువ"
REL_EQUAL = "సమానం"
ANSWER_MARKER = "సమాధానం"

# The Phase 1 Telugu SentencePiece vocabulary contains no punctuation pieces
# at all (".", "?", ",", ":", and even the Telugu "।" all encode to <unk>,
# since the cleaned training corpus stripped punctuation). Since every
# example would hit the same constant-role <unk> in the same positions, it
# would not corrupt the reasoning signal, but templates simply omit
# punctuation and rely on word order / clause structure instead, keeping the
# token stream fully in-vocabulary.

_ONES = ["", "ఒకటి", "రెండు", "మూడు", "నాలుగు", "ఐదు", "ఆరు", "ఏడు", "ఎనిమిది", "తొమ్మిది"]
_TEENS = ["పది", "పదకొండు", "పన్నెండు", "పదమూడు", "పద్నాలుగు", "పదిహేను", "పదహారు", "పదిహేడు", "పద్దెనిమిది", "పందొమ్మిది"]
_TENS = ["", "", "ఇరవై", "ముప్పై", "నలభై", "యాభై", "అరవై", "డెబ్బై", "ఎనభై", "తొంభై"]


def num_to_telugu_words(n):
    """Spell out a positive integer (< 1000) as Telugu words.

    We use this instead of Arabic-numeral digits because the Phase 1 Telugu
    SentencePiece tokenizer never learned digit tokens (the manual+scraped
    Telugu corpus rarely used bare digit strings): every digit 0-9 encodes to
    the same <unk> id, which would silently collapse every numeric premise in
    the reasoning dataset onto one indistinguishable token. Spelled-out number
    words are covered by ordinary Telugu subword pieces, so each value stays
    distinguishable to the model.
    """
    if n < 10:
        return _ONES[n]
    if n < 20:
        return _TEENS[n - 10]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]} {_ONES[rem]}"
    hundreds, rem = divmod(n, 100)
    if hundreds == 1:
        prefix = "వంద" if rem == 0 else "నూట"
    else:
        prefix = f"{_ONES[hundreds]} వందల" if rem else f"{_ONES[hundreds]} వందలు"
    if rem == 0:
        return prefix
    rem_words = num_to_telugu_words(rem)
    return f"{prefix} {rem_words}"


def make_pair_who(rng, names):
    """Two entities, numeric values, question asks which one is greater/lesser."""
    attr, (noun, unit, lo, hi) = rng.choice(list(ATTRIBUTES.items()))
    a, b = rng.sample(names, 2)
    va, vb = rng.sample(range(lo, hi + 1), 2)  # guaranteed distinct
    ask_more = rng.random() < 0.5
    question = (
        f"{a} {noun} {num_to_telugu_words(va)} {unit} {b} {noun} {num_to_telugu_words(vb)} {unit} "
        f"వీరిద్దరిలో {noun} {'ఎక్కువగా' if ask_more else 'తక్కువగా'} ఉన్నవారు ఎవరు"
    )
    if ask_more:
        answer = a if va > vb else b
    else:
        answer = a if va < vb else b
    return question, answer, "pair_who"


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
        f"{a} {noun} {num_to_telugu_words(va)} {unit} {b} {noun} {num_to_telugu_words(vb)} {unit} "
        f"{a} {noun} {b} {noun} కంటే ఎక్కువా తక్కువా సమానమా"
    )
    if va > vb:
        answer = REL_MORE
    elif va < vb:
        answer = REL_LESS
    else:
        answer = REL_EQUAL
    return question, answer, "pair_relation"


def make_chain(rng, names):
    """Three entities chained as A > B > C; ask for max, min, or A-vs-C directly."""
    attr, (noun, unit, lo, hi) = rng.choice(list(ATTRIBUTES.items()))
    a, b, c = rng.sample(names, 3)
    premise = f"{a} {noun} {b} కంటే ఎక్కువ {b} {noun} {c} కంటే ఎక్కువ"
    kind = rng.choice(["max", "min", "direct"])
    if kind == "max":
        question = f"{premise} వీరిలో {noun} అత్యధికంగా ఉన్నవారు ఎవరు"
        answer = a
    elif kind == "min":
        question = f"{premise} వీరిలో {noun} అత్యల్పంగా ఉన్నవారు ఎవరు"
        answer = c
    else:
        question = f"{premise} {a} {c} లలో {noun} ఎక్కువగా ఉన్నవారు ఎవరు"
        answer = a
    return question, answer, f"chain_{kind}"


GENERATORS = [make_pair_who, make_pair_relation, make_chain]


def generate_examples(rng, names, count):
    """Generate `count` deduplicated (prompt, answer, type) examples from `names`."""
    examples = []
    seen = set()
    attempts = 0
    max_attempts = count * 50
    while len(examples) < count and attempts < max_attempts:
        attempts += 1
        gen = rng.choice(GENERATORS)
        question, answer, ex_type = gen(rng, names)
        if question in seen:
            continue
        seen.add(question)
        prompt = f"{question}\n{ANSWER_MARKER}"
        examples.append({"prompt": prompt, "answer": f" {answer}", "type": ex_type})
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
    for split, examples in splits.items():
        for ex in examples:
            type_counts.setdefault(split, {}).setdefault(ex["type"], 0)
            type_counts[split][ex["type"]] += 1

    stats = {
        "language": "telugu",
        "train_names": TRAIN_NAMES,
        "test_names": TEST_NAMES,
        "attributes": list(ATTRIBUTES.keys()),
        "counts": {k: len(v) for k, v in splits.items()},
        "type_distribution": type_counts,
        "leakage_control": "train/val use TRAIN_NAMES only; test uses a disjoint TEST_NAMES set never seen during finetuning.",
    }
    stats_path = os.path.join(args.out_dir, "dataset_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"Wrote dataset stats to {stats_path}")


if __name__ == "__main__":
    main()
