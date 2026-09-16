"""
Reasoning finetuning for Model L (Nepali) -- curriculum / AMP-enabled run.

Starts from the Phase 2 pretrained checkpoint, keeps the Phase 1 tokenizer and
vocabulary fixed, and continues training with the same causal language
modeling objective (model/model.py is reused unchanged). As in the base
finetune protocol, the loss is masked to only the answer tokens + trailing
EOS (target -1 elsewhere), so gradient is spent on producing the answer, not
re-deriving the fixed prompt.

This variant adds, driven entirely by a JSON "run config" (see
finetune_config.json) rather than hardcoded constants:
  - a linear-warmup + cosine-decay LR schedule (warmup_ratio of total steps),
  - optional CUDA mixed precision (use_amp; a no-op on non-CUDA devices, since
    torch.autocast/GradScaler's numerical benefits are CUDA-specific -- on
    Kaggle's GPU this speeds up training, on this repo's local MPS/CPU dev
    machine it silently runs in full precision instead),
  - max_seq_len-based left-truncation of over-long examples,
  - a capped-size validation slice for fast per-epoch checks
    (slice_eval_max_examples), and
  - template-difficulty curriculum rebalancing: every example's synthetic
    "category" (pairwise / threeway / transitive / transitive_4hop, see
    generate_reasoning_data.py) is tagged easy or hard, and each epoch
    resamples the training set (with replacement) using per-category weights
    that linearly interpolate from curriculum_*_weight_start to
    curriculum_*_weight_end across epochs -- e.g. the default config starts
    by emphasizing the templates the model finds easiest (recency-shortcut
    "transitive" chains) 3x more than the harder ones (pairwise/threeway,
    which require generating a specific unseen entity name from context), then
    gradually inverts that emphasis so the harder templates dominate by the
    final epochs.

Checkpoints are saved in the same resume-capable format as the base protocol:
model weights, optimizer state, scheduler info, step number, and config.
"""
import os
import sys
import json
import math
import argparse
import random

import torch
import torch.optim as optim
import sentencepiece as spm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import ModelConfig
from model.model import TransformerLM

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUN_CONFIG = os.path.join(HERE, "finetune_config.json")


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


class ReasoningDataset:
    """Tokenizes (prompt, answer) pairs, builds loss-masked LM targets, and
    left-truncates to max_seq_len (keeping the tail of the prompt -- the part
    closest to the answer marker -- plus the full answer, since that's what
    matters for producing the answer)."""

    def __init__(self, examples, sp_model, max_seq_len=128):
        self.sp = sp_model
        self.eos_id = sp_model.eos_id()
        self.max_seq_len = max_seq_len
        self.categories = [ex.get("category", "uncategorized") for ex in examples]
        self.types = [ex.get("type", "unknown") for ex in examples]
        self.data = [self._encode(ex) for ex in examples]

    def _encode(self, ex):
        context_ids = self.sp.encode(ex["prompt"], out_type=int)
        answer_ids = self.sp.encode(ex["answer"], out_type=int)
        full_ids = context_ids + answer_ids + [self.eos_id]

        if len(full_ids) > self.max_seq_len:
            overflow = len(full_ids) - self.max_seq_len
            context_ids = context_ids[overflow:]
            full_ids = context_ids + answer_ids + [self.eos_id]

        input_ids = full_ids[:-1]
        target_ids = [-1] * len(input_ids)
        for i in range(len(context_ids) - 1, len(full_ids) - 1):
            target_ids[i] = full_ids[i + 1]
        return input_ids, target_ids

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_batch(batch, pad_id, device):
    max_len = max(len(x[0]) for x in batch)
    B = len(batch)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    target_ids = torch.full((B, max_len), -1, dtype=torch.long)
    for i, (inp, tgt) in enumerate(batch):
        input_ids[i, :len(inp)] = torch.tensor(inp, dtype=torch.long)
        target_ids[i, :len(tgt)] = torch.tensor(tgt, dtype=torch.long)
    return input_ids.to(device), target_ids.to(device)


def category_weight(category, easy_templates, hard_templates, easy_w, hard_w):
    if category in easy_templates:
        return easy_w
    if category in hard_templates:
        return hard_w
    return 1.0


def iterate_epoch(dataset, batch_size, pad_id, device, seed, weights=None):
    """One epoch's worth of batches. With `weights`, samples len(dataset)
    indices WITH replacement according to per-example curriculum weight
    (an epoch still sees a full dataset-sized pass, just reweighted by
    category); without, does a plain seeded shuffle."""
    n = len(dataset)
    if weights is not None:
        g = torch.Generator().manual_seed(seed)
        order = torch.multinomial(torch.tensor(weights, dtype=torch.float), n, replacement=True, generator=g).tolist()
    else:
        order = list(range(n))
        random.Random(seed).shuffle(order)
    for i in range(0, len(order), batch_size):
        idxs = order[i:i + batch_size]
        batch = [dataset[j] for j in idxs]
        yield collate_batch(batch, pad_id, device)


@torch.no_grad()
def estimate_val_loss(model, val_dataset, batch_size, pad_id, device, max_examples=None, seed=0):
    model.eval()
    n = len(val_dataset)
    idxs = list(range(n))
    if max_examples is not None and n > max_examples:
        idxs = random.Random(seed).sample(idxs, max_examples)
    losses = []
    for i in range(0, len(idxs), batch_size):
        batch = [val_dataset[j] for j in idxs[i:i + batch_size]]
        x, y = collate_batch(batch, pad_id, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else float("inf")


def get_lr(step, total_steps, warmup_steps, base_lr, min_lr_ratio=0.1):
    """Linear warmup for warmup_steps, then cosine decay to base_lr * min_lr_ratio."""
    if step < warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    if step >= total_steps:
        return base_lr * min_lr_ratio
    decay_ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    min_lr = base_lr * min_lr_ratio
    return min_lr + coeff * (base_lr - min_lr)


def strip_compile_prefix(state_dict):
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    return state_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    lang_dir = os.path.dirname(HERE)
    parser.add_argument("--config", type=str, default=os.path.join(lang_dir, "configs", "config.json"), help="Model architecture config")
    parser.add_argument("--run_config", type=str, default=DEFAULT_RUN_CONFIG, help="Training-run hyperparameters/curriculum JSON")
    parser.add_argument("--tokenizer", type=str, default=os.path.join(lang_dir, "tokenizer_model", "sp_10000.model"))
    parser.add_argument("--pretrained_checkpoint", type=str, default=os.path.join(lang_dir, "checkpoints", "ckpt_best.pt"))
    parser.add_argument("--data_dir", type=str, default=os.path.join(HERE, "data"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(lang_dir, "checkpoints"))
    parser.add_argument("--resume", type=str, default=None, help="Path to a finetuning checkpoint (.pt) to resume from")
    args = parser.parse_args()

    with open(args.run_config, "r") as f:
        rc = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(rc["seed"])
    torch.manual_seed(rc["seed"])

    device = get_device()
    print(f"Using device: {device}")

    use_amp = bool(rc.get("use_amp", False)) and device.type == "cuda"
    if rc.get("use_amp", False) and device.type != "cuda":
        print(f"Note: run_config sets use_amp=true, but AMP is only enabled on CUDA "
              f"(torch.autocast/GradScaler's benefits are CUDA-specific) -- running in "
              f"full precision on {device.type} instead.")

    with open(args.config, "r") as f:
        config_dict = json.load(f)
    config = ModelConfig(**config_dict)

    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)
    pad_id = sp.pad_id() if sp.pad_id() >= 0 else 0

    train_examples = load_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    val_examples = load_jsonl(os.path.join(args.data_dir, "val.jsonl"))
    train_dataset = ReasoningDataset(train_examples, sp, max_seq_len=rc["max_seq_len"])
    val_dataset = ReasoningDataset(val_examples, sp, max_seq_len=rc["max_seq_len"])
    print(f"Reasoning train examples: {len(train_dataset)} | val examples: {len(val_dataset)}")

    use_curriculum = bool(rc.get("use_template_rebalancing", False))
    easy_templates = set(rc.get("easy_templates", []))
    hard_templates = set(rc.get("hard_templates", []))
    if use_curriculum:
        cat_counts = {}
        for c in train_dataset.categories:
            cat_counts[c] = cat_counts.get(c, 0) + 1
        print(f"Train category distribution: {cat_counts}")
        print(f"Curriculum: easy_templates={sorted(easy_templates)}, hard_templates={sorted(hard_templates)}")

    model = TransformerLM(config)
    model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=rc["lr"], betas=(0.9, 0.95), weight_decay=rc["weight_decay"])
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    batch_size = rc["batch_size"]
    steps_per_epoch = math.ceil(len(train_dataset) / batch_size)
    epochs = rc["epochs"]
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(rc["warmup_ratio"] * total_steps)

    epoch_start = 0
    step = 0
    best_val_loss = float("inf")

    if args.resume is not None:
        print(f"Resuming finetuning from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(strip_compile_prefix(checkpoint["model"]))
        optimizer.load_state_dict(checkpoint["optimizer"])
        epoch_start = checkpoint["epoch"] + 1
        step = checkpoint["iter_num"]
        best_val_loss = checkpoint["best_val_loss"]
        print(f"Resumed at epoch {epoch_start}, step {step}, best_val_loss {best_val_loss:.4f}")
    else:
        print(f"Loading pretrained checkpoint: {args.pretrained_checkpoint}")
        checkpoint = torch.load(args.pretrained_checkpoint, map_location=device)
        model.load_state_dict(strip_compile_prefix(checkpoint["model"]))
        zero_shot_loss = estimate_val_loss(model, val_dataset, batch_size, pad_id, device,
                                            max_examples=rc.get("slice_eval_max_examples"), seed=rc["seed"])
        print(f"Zero-shot (pretrained) reasoning val loss: {zero_shot_loss:.4f}")

    log_path = os.path.join(HERE, "logs.txt")
    log_file = open(log_path, "a")

    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"=== Curriculum finetuning run: {json.dumps(rc)} ===")
    log(f"total_steps={total_steps}, warmup_steps={warmup_steps}, steps_per_epoch={steps_per_epoch}")

    for epoch in range(epoch_start, epochs):
        progress = epoch / max(1, epochs - 1)

        weights = None
        if use_curriculum:
            easy_w = rc["curriculum_easy_weight_start"] + (rc["curriculum_easy_weight_end"] - rc["curriculum_easy_weight_start"]) * progress
            hard_w = rc["curriculum_hard_weight_start"] + (rc["curriculum_hard_weight_end"] - rc["curriculum_hard_weight_start"]) * progress
            weights = [category_weight(c, easy_templates, hard_templates, easy_w, hard_w) for c in train_dataset.categories]
            log(f"epoch {epoch}: curriculum weights -> easy={easy_w:.2f}, hard={hard_w:.2f}")

        for x, y in iterate_epoch(train_dataset, batch_size, pad_id, device, seed=rc["seed"] + epoch, weights=weights):
            lr = get_lr(step, total_steps, warmup_steps, rc["lr"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                _, loss = model(x, y)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), rc["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), rc["grad_clip"])
                optimizer.step()

            if step % rc["log_every"] == 0:
                log(f"epoch {epoch} step {step}: train loss {loss.item():.4f}, lr {lr:.2e}")
            step += 1

        if rc.get("eval_every_epoch", True):
            val_loss = estimate_val_loss(model, val_dataset, batch_size, pad_id, device,
                                          max_examples=rc.get("slice_eval_max_examples"), seed=rc["seed"])
            log(f"epoch {epoch} step {step}: val loss {val_loss:.4f}")

            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": {"type": "warmup_cosine", "warmup_steps": warmup_steps, "total_steps": total_steps, "base_lr": rc["lr"]},
                "epoch": epoch,
                "iter_num": step,
                "best_val_loss": min(val_loss, best_val_loss),
                "config": config_dict,
                "run_config": rc,
            }
            torch.save(checkpoint, os.path.join(args.out_dir, "ckpt_finetuned_last.pt"))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(checkpoint, os.path.join(args.out_dir, "ckpt_finetuned_best.pt"))
                log(f"saved new best finetuned checkpoint (val loss {best_val_loss:.4f})")

    log_file.close()


if __name__ == "__main__":
    main()
