"""Thermal-Safe Bio_ClinicalBERT Fine-Tuning (Stage A MLM & Stage B Readmission Classifier).

Supports:
  1. --mode head (default, MacBook thermal-safe): freezes Bio_ClinicalBERT backbone and
     trains a lightweight PyTorch classification head on cached embeddings (~5s, minimal heat).
  2. --mode full (Cloud GPU / Colab T4 / Kaggle P100): runs Stage A Masked Language Modeling
     on clinical_nlp/ notes and Stage B end-to-end classification fine-tuning.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset


def get_device(prefer_mps: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ReadmissionHead(nn.Module):
    """Lightweight MLP head over Bio_ClinicalBERT 768-d embeddings."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def extract_bert_embeddings(
    notes: list[str],
    model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
    max_length: int = 256,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> np.ndarray:
    """Extract frozen 768-d mean-pooled Bio_ClinicalBERT embeddings once (no backprop heat)."""
    from transformers import AutoModel, AutoTokenizer

    dev = device or get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev)
    model.eval()

    chunks: list[np.ndarray] = []
    for i in range(0, len(notes), batch_size):
        batch = notes[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(dev)
        out = model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        pooled = torch.sum(out.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        chunks.append(pooled.cpu().numpy())
    return np.vstack(chunks)


def run_thermal_safe_head_finetune(
    mimic_parquet: str | Path = "data/processed/icu_cohort.parquet",
    eicu_parquet: str | Path = "data/processed/eicu_cohort.parquet",
    save_dir: str | Path = "models/clinicalbert_head",
    epochs: int = 25,
    lr: float = 1e-3,
) -> dict[str, float]:
    """Train a class-weighted PyTorch head on frozen Bio_ClinicalBERT embeddings (zero overheat)."""
    mimic_df = pd.read_parquet(mimic_parquet)
    eicu_df = pd.read_parquet(eicu_parquet) if Path(eicu_parquet).exists() else pd.DataFrame()

    all_notes = mimic_df["discharge_note"].tolist() + (
        eicu_df["discharge_note"].tolist() if len(eicu_df) > 0 else []
    )
    dev = get_device(prefer_mps=False)  # CPU head training is <3s and avoids GPU heat
    embs = extract_bert_embeddings(all_notes, device=get_device(prefer_mps=True))

    X_mimic = embs[: len(mimic_df)]
    y_mimic = mimic_df["readmitted_30d"].to_numpy(dtype=int)
    X_eicu = embs[len(mimic_df) :] if len(eicu_df) > 0 else None
    y_eicu = eicu_df["readmitted_30d"].to_numpy(dtype=int) if len(eicu_df) > 0 else None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_mimic), dtype=float)

    for train_idx, val_idx in cv.split(X_mimic, y_mimic):
        X_tr = np.vstack([X_mimic[train_idx], X_eicu]) if X_eicu is not None else X_mimic[train_idx]
        y_tr = np.concatenate([y_mimic[train_idx], y_eicu]) if y_eicu is not None else y_mimic[train_idx]

        pos_w = float((y_tr == 0).sum()) / max(1.0, float((y_tr == 1).sum()))
        weights = torch.tensor([1.0, min(pos_w, 8.0)], dtype=torch.float32, device=dev)
        criterion = nn.CrossEntropyLoss(weight=weights)

        head = ReadmissionHead(in_dim=X_tr.shape[1]).to(dev)
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)

        ds = TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.long),
        )
        loader = DataLoader(ds, batch_size=64, shuffle=True)

        head.train()
        for _ in range(epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(head(bx.to(dev)), by.to(dev))
                loss.backward()
                optimizer.step()

        head.eval()
        with torch.no_grad():
            logits = head(torch.tensor(X_mimic[val_idx], dtype=torch.float32, device=dev))
            oof_probs[val_idx] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), Path(save_dir) / "readmission_head.pt")

    metrics = {
        "auroc": round(float(roc_auc_score(y_mimic, oof_probs)), 4),
        "auprc": round(float(average_precision_score(y_mimic, oof_probs)), 4),
    }
    return metrics


def run_cloud_full_mlm_and_finetune(
    notes_parquet: str | Path = "data/raw/clinical_nlp/asclepius_synthetic_notes.parquet",
    max_mlm_samples: int = 10000,
    mlm_epochs: int = 1,
    sleep_seconds: int = 0,
    save_dir: str | Path = "models/clinicalbert_adapted",
) -> None:
    """Stage A MLM adaptation intended for Cloud GPU (Colab T4 / Kaggle P100)."""
    from transformers import (
        AutoModelForMaskedLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
    )

    dev = get_device(prefer_mps=True)
    df = pd.read_parquet(notes_parquet)
    text_col = "note" if "note" in df.columns else df.columns[0]
    texts = df[text_col].dropna().astype(str).head(max_mlm_samples).tolist()

    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    model = AutoModelForMaskedLM.from_pretrained("emilyalsentzer/Bio_ClinicalBERT").to(dev)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)

    model.train()
    batch_size = 16
    for ep in range(mlm_epochs):
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            batch = collator([{"input_ids": ids, "attention_mask": m} for ids, m in zip(enc["input_ids"], enc["attention_mask"])])
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(dev),
                attention_mask=batch["attention_mask"].to(dev),
                labels=batch["labels"].to(dev),
            )
            out.loss.backward()
            optimizer.step()
        if sleep_seconds > 0 and ep + 1 < mlm_epochs:
            time.sleep(sleep_seconds)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Bio_ClinicalBERT")
    parser.add_argument(
        "--mode",
        choices=["head", "full-mlm"],
        default="head",
        help="'head' (MacBook thermal-safe) or 'full-mlm' (Cloud GPU)",
    )
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()

    if args.mode == "head":
        res = run_thermal_safe_head_finetune(epochs=args.epochs)
        print("Thermal-safe Bio_ClinicalBERT Head OOF Metrics on MIMIC-IV:", res)
    else:
        run_cloud_full_mlm_and_finetune(mlm_epochs=args.epochs)
        print("Saved domain-adapted Bio_ClinicalBERT to models/clinicalbert_adapted/")
