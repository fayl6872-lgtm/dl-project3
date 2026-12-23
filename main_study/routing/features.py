"""Cheap surface features plus train-only preprocessing."""
from __future__ import annotations

import re

import numpy as np

SURFACE = ["log_chars", "log_words", "log_lines", "digit_share", "upper_share", "punct_share", "non_ascii_share",
           "has_question", "has_code", "has_latex", "has_options", "n_numbers", "mean_word_len", "has_instruction"]
_CODE = re.compile(r"```|def |class |#include|function\s*\(|SELECT |import ")
_OPT = re.compile(r"(?m)^\s*\(?[A-J][\).:]\s")
_INS = re.compile(r"\b(write|explain|list|describe|summari[sz]e|create|generate|translate|classify)\b", re.I)


def surface_features(prompts) -> np.ndarray:
    out = np.zeros((len(prompts), len(SURFACE)), np.float32)
    for i, p in enumerate(prompts):
        n, words = max(len(p), 1), p.split()
        out[i] = (np.log1p(len(p)), np.log1p(len(words)), np.log1p(p.count("\n")),
                  sum(c.isdigit() for c in p) / n, sum(c.isupper() for c in p) / n,
                  sum((not c.isalnum()) and (not c.isspace()) for c in p) / n, sum(ord(c) > 127 for c in p) / n,
                  "?" in p, bool(_CODE.search(p)), ("$" in p) or ("\\" in p), len(_OPT.findall(p)) >= 2,
                  np.log1p(len(re.findall(r"\d+", p))), np.mean([len(w) for w in words]) if words else 0,
                  bool(_INS.search(p)))
    return out


class Standardizer:
    def fit(self, x):
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        return self

    def __call__(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)


def build(embedding: np.ndarray | None, surface: np.ndarray | None, train_idx: np.ndarray) -> np.ndarray:
    """Concatenate the requested blocks, each standardised with training statistics."""
    blocks = [Standardizer().fit(b[train_idx])(b) for b in (embedding, surface) if b is not None]
    return np.concatenate(blocks, 1)
