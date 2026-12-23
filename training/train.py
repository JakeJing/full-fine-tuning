"""Full supervised fine-tuning of XLM-R with cross-entropy (encoder + new head)."""
import argparse, csv, json, random
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

LABELS = ["human", "ai_generated", "ai_refined"]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = []
        for i, r in enumerate(csv.DictReader(f)):
            text = (r.get("text") or "").strip()
            label = (r.get("label") or "").strip().lower()
            if not text or label not in LABELS:
                raise SystemExit(f"Row {i + 2}: need non-empty text and a label in {LABELS}")
            rows.append((text, LABELS.index(label), (r.get("group_id") or "").strip() or f"row-{i}"))
    return rows


def split(rows, seed):
    """80/10/10 split by group_id, so versions of one source never cross splits."""
    groups = sorted({r[2] for r in rows})
    random.Random(seed).shuffle(groups)
    n = max(1, len(groups) // 10)
    parts = {"test": set(groups[:n]), "val": set(groups[n:2 * n]), "train": set(groups[2 * n:])}
    out = {k: [r for r in rows if r[2] in v] for k, v in parts.items()}
    if any(not v for v in out.values()) or {r[1] for r in out["train"]} != {0, 1, 2}:
        raise SystemExit("Not enough data: every split needs rows and training needs all three classes.")
    return out


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, count, matrix = 0.0, 0, torch.zeros(3, 3, dtype=torch.long)
    for batch, y in loader:
        logits = model(**batch.to(device)).logits.cpu()
        total += F.cross_entropy(logits, y, reduction="sum").item()
        count += len(y)
        for t, p in zip(y, logits.argmax(1)):
            matrix[t, p] += 1
    f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp(min=1)
    return {"loss": total / count, "accuracy": matrix.diag().sum().item() / count,
            "macro_f1": f1.mean().item(), "confusion_matrix": matrix.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--out", default="outputs/model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=3, id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    max_len = min(512, tok.model_max_length)

    def collate(rows):
        enc = tok([r[0] for r in rows], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        return enc, torch.tensor([r[1] for r in rows])

    data = split(read(a.data), a.seed)
    loaders = {k: DataLoader(v, batch_size=a.batch_size, shuffle=k == "train", collate_fn=collate)
               for k, v in data.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = len(loaders["train"]) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)

    best = -1.0
    for epoch in range(1, a.epochs + 1):
        model.train()
        running = 0.0
        for batch, y in loaders["train"]:
            logits = model(**batch.to(device)).logits   # forward pass
            loss = F.cross_entropy(logits, y.to(device))  # softmax + negative log-likelihood
            opt.zero_grad()
            loss.backward()                              # gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()                                   # update weights
            sched.step()
            running += loss.item()
        val = evaluate(model, loaders["val"], device)
        print(f"epoch {epoch}: train loss {running / len(loaders['train']):.4f} "
              f"val loss {val['loss']:.4f} macro-F1 {val['macro_f1']:.4f}")
        if val["macro_f1"] > best:
            best = val["macro_f1"]
            model.save_pretrained(a.out)
            tok.save_pretrained(a.out)

    model = AutoModelForSequenceClassification.from_pretrained(a.out).to(device)
    test = evaluate(model, loaders["test"], device)
    print("test:", json.dumps(test))
    with open(f"{a.out}/test_metrics.json", "w") as f:
        json.dump(test, f, indent=2)


if __name__ == "__main__":
    main()
