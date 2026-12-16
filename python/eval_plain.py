"""Evaluate the plaintext HE-friendly student on GLUE validation data.

Used to (1) confirm the inferred approximation formulas reproduce the reported
accuracy and (2) calibrate the softmax constants (c, p) against the stored
running denominators.
"""
import argparse
import itertools
import torch
from datasets import load_dataset
from transformers import BertTokenizerFast

from student import Student, load_state

TASK_KEYS = {"rte": ("sentence1", "sentence2"), "sst2": ("sentence", None)}


def load_data(task, m, limit=None):
    ds = load_dataset("glue", task, split="validation")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    k1, k2 = TASK_KEYS[task]
    enc = tok(ds[k1], ds[k2] if k2 else None, padding="max_length",
              truncation=True, max_length=m, return_tensors="pt")
    return enc["input_ids"], enc["token_type_ids"], enc["attention_mask"].double(), torch.tensor(ds["label"])


def accuracy(model, ids, tt, mask, labels, use_mask, bs=32):
    correct = 0
    for s in range(0, len(ids), bs):
        x = model.forward(ids[s:s + bs], tt[s:s + bs], mask[s:s + bs] if use_mask else None)
        correct += (model.head(x).argmax(-1) == labels[s:s + bs]).sum().item()
    return correct / len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/app/model/rte_707.pt")
    ap.add_argument("--task", default="rte")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--gelu-stats", default="fixed", choices=["fixed", "batch"])
    ap.add_argument("--tanh", default="poly", choices=["poly", "exact"],
                    help="poly = same polynomial Tanh as bert_he")
    ap.add_argument("--bs", type=int, default=32, help="eval batch (matters for --gelu-stats batch)")
    args = ap.parse_args()
    torch.set_num_threads(16)
    sd = load_state(args.model)
    ids, tt, mask, labels = load_data(args.task, 128, args.limit)

    if args.calibrate:
        # Compare row sums of (s+c)^p with the stored running denominators.
        n = 32
        for c, p, mm in itertools.product([1, 2, 3, 4, 5], [2, 4, 5], ["mult", "none"]):
            model = Student(sd, c=c, p=p, mask_mode=mm)
            tr = {}
            with torch.no_grad():
                model.forward(ids[:n], tt[:n], mask[:n], layers=12, trace=tr)
            ratios = [(rs.mean(0, keepdim=True) / M).log().abs().mean().item() for rs, M in tr["rowsum"]]
            print(f"c={c} p={p} mask={mm:4s} mean|log(rowsum/M)| per layer: "
                  + " ".join(f"{r:.2f}" for r in ratios), flush=True)
        return

    for c, p, mm in [(5, 4, "mult")]:
        model = Student(sd, c=c, p=p, mask_mode=mm, gelu_stats=args.gelu_stats, tanh=args.tanh)
        with torch.no_grad():
            acc = accuracy(model, ids, tt, mask, labels, mm == "mult", bs=args.bs)
        n = len(ids)
        print(f"c={c} p={p} mask={mm} gelu_stats={args.gelu_stats} tanh={args.tanh} bs={args.bs}: "
              f"acc={acc:.4f} ({round(acc * n)}/{n})", flush=True)


if __name__ == "__main__":
    main()
