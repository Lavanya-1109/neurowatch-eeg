"""A small 1D convolutional neural network on the raw EEG signal (PyTorch, CPU).

The network learns its own filters, so there is no manual feature engineering. We keep the
amplitude information (one GLOBAL scale for everything) because seizures are high-amplitude.
"""

import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from eeg.data import N_SAMPLES


class EEGNet1D(nn.Module):
    def __init__(self, n_classes: int = 5, p_drop: float = 0.3, width: int = 16):
        super().__init__()
        w = width

        def block(cin, cout, k):
            return nn.Sequential(
                nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU(),
                nn.MaxPool1d(2),
            )  # fmt: skip

        self.features = nn.Sequential(block(1, w, 7), block(w, 2 * w, 5), block(2 * w, 4 * w, 3))
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(4 * w * 2, n_classes))

    def forward(self, x):  # x: (batch, 1, 178)
        h = self.features(x)
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)  # global avg + max pooling
        return self.head(pooled)


class CNNClassifier:
    """sklearn-style wrapper: fit / predict_proba / save / load."""

    name = "cnn"

    def __init__(self, epochs: int = 40, lr: float = 2e-3, batch: int = 128, seed: int = 13,
                 shift: int = 20, p_drop: float = 0.3, width: int = 16):
        self.epochs, self.lr, self.batch, self.seed, self.shift = epochs, lr, batch, seed, shift
        self.cfg = {"p_drop": p_drop, "width": width}
        self.scale = 1.0
        self.net = EEGNet1D(**self.cfg)
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_f1": []}

    def _tensor(self, X):
        x = torch.as_tensor(np.asarray(X, dtype=np.float32) / self.scale)
        return x.unsqueeze(1)

    def _augment(self, x):
        n = x.shape[0]
        x = x * (0.8 + 0.4 * torch.rand(n, 1, 1))  # random gain +-20%
        x = x + 0.05 * torch.randn_like(x)  # sensor noise
        if not self.shift:
            return x
        shifts = torch.randint(-self.shift, self.shift + 1, (n,))
        return torch.stack([torch.roll(x[i], int(shifts[i]), dims=-1) for i in range(n)])

    def fit(self, Xtr, ytr, Xva, yva):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.scale = float(np.std(Xtr))
        xtr, ytr_t = self._tensor(Xtr), torch.as_tensor(ytr, dtype=torch.long)
        xva, yva_t = self._tensor(Xva), torch.as_tensor(yva, dtype=torch.long)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        steps = self.epochs * int(np.ceil(len(xtr) / self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        loss_fn, best, best_f1 = nn.CrossEntropyLoss(), None, -1.0
        for _ in range(self.epochs):
            self.net.train()
            order, total = rng.permutation(len(xtr)), 0.0
            for i in range(0, len(order), self.batch):
                idx = torch.as_tensor(order[i : i + self.batch])
                opt.zero_grad()
                loss = loss_fn(self.net(self._augment(xtr[idx])), ytr_t[idx])
                loss.backward()
                opt.step()
                sched.step()
                total += float(loss.detach()) * len(idx)
            self.net.eval()
            with torch.no_grad():
                logits = self.net(xva)
                vloss = float(loss_fn(logits, yva_t))
            f1 = f1_score(yva, logits.argmax(1).numpy(), average="macro")
            self.history["train_loss"].append(total / len(xtr))
            self.history["val_loss"].append(vloss)
            self.history["val_f1"].append(float(f1))
            if f1 > best_f1:  # keep the best epoch by validation macro-F1 (early-stopping style)
                best_f1, best = f1, copy.deepcopy(self.net.state_dict())
        self.net.load_state_dict(best)
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.net.eval()
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        out = [torch.softmax(self.net(self._tensor(X[i : i + 1024])), 1) for i in range(0, len(X), 1024)]
        return torch.cat(out).numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "scale": self.scale, "hist": self.history,
                    "cfg": self.cfg}, path)

    @staticmethod
    def load(path) -> "CNNClassifier":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        m = CNNClassifier(**blob.get("cfg", {}))
        m.net.load_state_dict(blob["state"])
        m.scale, m.history = blob["scale"], blob["hist"]
        m.net.eval()
        return m


assert N_SAMPLES == 178
