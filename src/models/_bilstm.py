"""
PyTorch BiLSTM classifier (optional baseline).

Isolated in its own module so that importing models/traditional.py does not
require torch. Loaded lazily by build_bilstm().

Implements a standard embedding -> bidirectional LSTM -> max-pool -> linear
classifier. For full reproduction, initialise the embedding layer with 300d
GloVe vectors (see the load_glove helper) rather than random embeddings.

Thesis reference: Chapter 3, Table 3.1 (BiLSTM row); Chapter 4.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover
    raise ImportError("BiLSTM requires torch.") from exc


class _Vocab:
    """Minimal whitespace tokeniser and vocabulary."""

    def __init__(self, max_vocab: int = 30_000, max_len: int = 200):
        self.max_vocab = max_vocab
        self.max_len = max_len
        self.stoi: dict[str, int] = {"<pad>": 0, "<unk>": 1}

    def fit(self, texts):
        from collections import Counter

        counter: Counter = Counter()
        for t in texts:
            counter.update(str(t).lower().split())
        for tok, _ in counter.most_common(self.max_vocab - len(self.stoi)):
            self.stoi[tok] = len(self.stoi)
        return self

    def encode(self, text) -> list[int]:
        ids = [self.stoi.get(tok, 1) for tok in str(text).lower().split()][: self.max_len]
        if len(ids) < self.max_len:
            ids += [0] * (self.max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.stoi)


class _Net(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden=256, n_classes=3, pad=0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad)
        self.lstm = nn.LSTM(
            embed_dim, hidden, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        emb = self.embed(x)
        out, _ = self.lstm(emb)
        pooled, _ = torch.max(out, dim=1)
        return self.fc(self.dropout(pooled))


class BiLSTMClassifier:
    """sklearn-style wrapper around the PyTorch BiLSTM."""

    def __init__(self, seed: int = 42, epochs: int = 5, batch_size: int = 32, lr: float = 1e-3):
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.vocab = _Vocab()
        self.net: _Net | None = None

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.vocab.fit(X)
        self.net = _Net(len(self.vocab)).to(self.device)
        ids = torch.tensor([self.vocab.encode(t) for t in X], dtype=torch.long)
        labels = torch.tensor(list(y), dtype=torch.long)
        loader = DataLoader(
            TensorDataset(ids, labels), batch_size=self.batch_size, shuffle=True
        )
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        self.net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X):
        self.net.eval()
        ids = torch.tensor([self.vocab.encode(t) for t in X], dtype=torch.long).to(
            self.device
        )
        with torch.no_grad():
            logits = self.net(ids)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
