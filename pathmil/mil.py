"""Gated attention multiple-instance learning (Ilse et al., 2018) and a mean-pooling control."""
import numpy as np
import torch
import torch.nn as nn


class MIL(nn.Module):
    def __init__(self, in_dim, hidden=128, att_dim=64, dropout=0.25, pooling="attention"):
        super().__init__()
        if pooling not in ("attention", "mean"):
            raise ValueError(pooling)
        self.pooling = pooling
        self.embed = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        if pooling == "attention":
            self.v, self.u = nn.Linear(hidden, att_dim), nn.Linear(hidden, att_dim)
            self.w = nn.Linear(att_dim, 1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.embed(x)
        if self.pooling == "mean":
            a = torch.full((len(h),), 1 / len(h), device=h.device)
        else:
            a = torch.softmax(self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1), 0)
        return self.head(a @ h).squeeze(-1), a


def patient_bags(slide_features, slide_patients):
    """Concatenate all slides of a patient: one bag, one label, one prediction per patient."""
    order = list(dict.fromkeys(slide_patients))
    bags = {p: [] for p in order}
    for f, p in zip(slide_features, slide_patients):
        bags[p].append(f)
    return [np.concatenate(bags[p]).astype(np.float32) for p in order], order


def fit(bags, y, epochs=20, lr=1e-3, seed=0, pooling="attention", max_tiles=4096, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    model = MIL(bags[0].shape[1], pooling=pooling).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pos = max(1, int(y.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - pos) / pos, device=device).float())
    model.train()
    for _ in range(epochs):
        for i in rng.permutation(len(bags)):
            b = bags[i]
            if len(b) > max_tiles:
                b = b[rng.choice(len(b), max_tiles, replace=False)]
            opt.zero_grad()
            logit, _ = model(torch.from_numpy(b).to(device))
            loss_fn(logit, torch.tensor(float(y[i]), device=device)).backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def predict(model, bags):
    dev = next(model.parameters()).device
    return np.array([torch.sigmoid(model(torch.from_numpy(b).to(dev))[0]).item() for b in bags])
