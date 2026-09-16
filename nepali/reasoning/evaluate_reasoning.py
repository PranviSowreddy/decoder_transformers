"""
Reasoning evaluation for Model L (Nepali).

Compares the pretrained (zero-shot) checkpoint against the finetuned
checkpoint on the synthetic reasoning test set (disjoint entity names from
train/val, see generate_reasoning_data.py). For each test example, the model
is given the prompt (premises + question + answer marker) and must greedily
generate the answer; we report exact-match accuracy overall and broken down
by example type, plus a handful of qualitative successes/failures.
"""
import os
import sys
import json
import argparse

import torch
import sentencepiece as spm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import ModelConfig
from model.model import TransformerLM


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_jsonl(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = ModelConfig(**checkpoint["config"])
    model = TransformerLM(config)
    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def generate_answer(model, sp, prompt, device, max_new_tokens=6):
    input_ids = sp.encode(prompt, out_type=int)
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    eos_id = sp.eos_id()
    for _ in range(max_new_tokens):
        logits, _ = model(x)
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        if next_id.item() == eos_id:
            break
        x = torch.cat([x, next_id], dim=1)
    generated = x[0, len(input_ids):].tolist()
    return sp.decode(generated).strip()


def evaluate(model, sp, examples, device):
    correct = 0
    by_type = {}
    records = []
    for ex in examples:
        pred = generate_answer(model, sp, ex["prompt"], device)
        gold = ex["answer"].strip()
        is_correct = pred == gold
        correct += int(is_correct)
        t = ex["type"]
        by_type.setdefault(t, {"correct": 0, "total": 0})
        by_type[t]["total"] += 1
        by_type[t]["correct"] += int(is_correct)
        records.append({"prompt": ex["prompt"], "gold": gold, "pred": pred, "correct": is_correct, "type": t})
    accuracy = correct / len(examples) if examples else 0.0
    return accuracy, by_type, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    lang_dir = os.path.dirname(here)
    parser.add_argument("--tokenizer", type=str, default=os.path.join(lang_dir, "tokenizer_model", "sp_10000.model"))
    parser.add_argument("--pretrained_checkpoint", type=str, default=os.path.join(lang_dir, "checkpoints", "ckpt_best.pt"))
    parser.add_argument("--finetuned_checkpoint", type=str, default=os.path.join(lang_dir, "checkpoints", "ckpt_finetuned_best.pt"))
    parser.add_argument("--test_file", type=str, default=os.path.join(here, "data", "test.jsonl"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(lang_dir, "reports"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()
    print(f"Using device: {device}")

    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)

    test_examples = load_jsonl(args.test_file)
    print(f"Test examples: {len(test_examples)}")

    results = {}
    for name, ckpt_path in [("pretrained", args.pretrained_checkpoint), ("finetuned", args.finetuned_checkpoint)]:
        print(f"\nEvaluating {name} checkpoint: {ckpt_path}")
        model = load_model(ckpt_path, device)
        accuracy, by_type, records = evaluate(model, sp, test_examples, device)
        print(f"{name} exact-match accuracy: {accuracy*100:.2f}%")
        for t, d in sorted(by_type.items()):
            print(f"  {t}: {d['correct']}/{d['total']} ({100*d['correct']/d['total']:.1f}%)")
        results[name] = {"accuracy": accuracy, "by_type": by_type, "records": records}

    summary = {
        "pretrained_accuracy": results["pretrained"]["accuracy"],
        "finetuned_accuracy": results["finetuned"]["accuracy"],
        "pretrained_by_type": results["pretrained"]["by_type"],
        "finetuned_by_type": results["finetuned"]["by_type"],
    }
    with open(os.path.join(args.out_dir, "reasoning_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Qualitative examples: cases the finetuned model fixed, and any it still misses.
    fixed, still_wrong = [], []
    for pre_rec, ft_rec in zip(results["pretrained"]["records"], results["finetuned"]["records"]):
        if not pre_rec["correct"] and ft_rec["correct"]:
            fixed.append(ft_rec)
        if not ft_rec["correct"]:
            still_wrong.append({**ft_rec, "pretrained_pred": pre_rec["pred"]})

    qualitative = {"fixed_by_finetuning": fixed[:10], "still_wrong_after_finetuning": still_wrong[:10]}
    with open(os.path.join(args.out_dir, "reasoning_qualitative_examples.json"), "w", encoding="utf-8") as f:
        json.dump(qualitative, f, ensure_ascii=False, indent=2)

    print(f"\nWrote summary to {args.out_dir}/reasoning_results.json")
    print(f"Wrote qualitative examples to {args.out_dir}/reasoning_qualitative_examples.json")


if __name__ == "__main__":
    main()
