"""Step 2 (NLP): Clinical Note Cleaning, TF-IDF & Bio_ClinicalBERT Embeddings."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


class ClinicalNLPProcessor:
    """Encodes unstructured clinical discharge notes using TF-IDF and Bio_ClinicalBERT."""

    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        max_tokens: int = 256,
        tfidf_max_features: int = 250,
        svd_components: int = 12,
        random_state: int = 42,
    ) -> None:
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.tfidf_max_features = tfidf_max_features
        self.svd_components = svd_components
        self.random_state = random_state

        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=tfidf_max_features,
            stop_words="english",
            min_df=1,
        )
        self.tfidf_svd: TruncatedSVD | None = None
        self.bert_svd: TruncatedSVD | None = None
        self.scaler = StandardScaler()
        self._tokenizer: Any = None
        self._bert_model: Any = None
        self.bert_loaded: bool = False
        self.feature_names: list[str] = []

    @staticmethod
    def clean_note(text: str) -> str:
        """Normalize whitespace, de-identification placeholders, and formatting."""
        if not text:
            return ""
        cleaned = re.sub(r"\[\*\*.*?\*\*\]", " [DEID] ", str(text))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _load_bert(self) -> bool:
        """Lazy-load HuggingFace Bio_ClinicalBERT model and tokenizer."""
        if self.bert_loaded:
            return True
        try:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._bert_model = AutoModel.from_pretrained(self.model_name)
            self._bert_model.eval()
            device = (
                "mps"
                if torch.backends.mps.is_available()
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            self._bert_model.to(device)
            self.bert_loaded = True
            return True
        except Exception:
            self.bert_loaded = False
            return False

    def _encode_bert_raw(self, cleaned_notes: list[str], batch_size: int = 16) -> np.ndarray:
        """Compute mean-pooled CLS/token embeddings from Bio_ClinicalBERT."""
        if not self._load_bert():
            raise RuntimeError(f"Could not load transformer model: {self.model_name}")

        device = next(self._bert_model.parameters()).device
        all_embs: list[np.ndarray] = []

        with torch.no_grad():
            for i in range(0, len(cleaned_notes), batch_size):
                batch = cleaned_notes[i : i + batch_size]
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_tokens,
                    return_tensors="pt",
                ).to(device)
                outputs = self._bert_model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                summed = torch.sum(outputs.last_hidden_state * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                mean_pooled = (summed / counts).cpu().numpy()
                all_embs.append(mean_pooled)

        return np.vstack(all_embs)

    def fit_transform(
        self, notes: list[str], use_bert: bool = True
    ) -> tuple[np.ndarray, list[str]]:
        """Fit TF-IDF (+ optional Bio_ClinicalBERT) encoders and return compact NLP features."""
        cleaned = [self.clean_note(n) for n in notes]
        tfidf_mat = self.tfidf.fit_transform(cleaned)

        n_tfidf_comp = min(self.svd_components, max(1, tfidf_mat.shape[1] - 1), max(1, len(cleaned) - 1))
        self.tfidf_svd = TruncatedSVD(n_components=n_tfidf_comp, random_state=self.random_state)
        tfidf_reduced = self.tfidf_svd.fit_transform(tfidf_mat)
        names = [f"nlp_tfidf_svd_{i}" for i in range(tfidf_reduced.shape[1])]

        blocks = [tfidf_reduced]

        if use_bert and self._load_bert():
            bert_raw = self._encode_bert_raw(cleaned)
            n_bert_comp = min(self.svd_components, max(1, bert_raw.shape[1] - 1), max(1, len(cleaned) - 1))
            self.bert_svd = TruncatedSVD(n_components=n_bert_comp, random_state=self.random_state)
            bert_reduced = self.bert_svd.fit_transform(bert_raw)
            blocks.append(bert_reduced)
            names.extend([f"nlp_clinicalbert_svd_{i}" for i in range(bert_reduced.shape[1])])
        else:
            self.bert_svd = None

        combined = np.hstack(blocks)
        scaled = self.scaler.fit_transform(combined)
        self.feature_names = names
        return scaled, names

    def transform(self, notes: list[str]) -> np.ndarray:
        """Transform new clinical notes using already-fitted TF-IDF and Bio_ClinicalBERT encoders."""
        cleaned = [self.clean_note(n) for n in notes]
        tfidf_mat = self.tfidf.transform(cleaned)
        assert self.tfidf_svd is not None, "Call fit_transform() before transform()."
        blocks = [self.tfidf_svd.transform(tfidf_mat)]

        if self.bert_svd is not None and self.bert_loaded:
            bert_raw = self._encode_bert_raw(cleaned)
            blocks.append(self.bert_svd.transform(bert_raw))

        combined = np.hstack(blocks)
        return self.scaler.transform(combined)

    @staticmethod
    def extract_risk_phrases(note: str) -> list[str]:
        """Extract clinically meaningful risk phrases for dashboard highlighting."""
        patterns = [
            r"elevated peak lactate[^.;]*",
            r"borderline renal function[^.;]*",
            r"intermittent hypoxemia[^.;]*",
            r"persistent hemodynamic lability[^.;]*",
            r"anemia \([^)]*\)",
            r"leukocytosis \([^)]*\)",
            r"history of \d+ prior ICU admission\(s\)[^.;]*",
            r"structured post-acute support",
        ]
        found: list[str] = []
        for pat in patterns:
            for m in re.findall(pat, note, flags=re.IGNORECASE):
                found.append(m.strip())
        return found
