"""Routers. Each fit(...) returns a function X -> predicted quality matrix P (n x models)."""
import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------- non-learned baselines
def global_prior(Y_train):
    """Mean training score of each model, the same for every prompt (no information about x)."""
    m = Y_train.mean(0)
    return lambda n: np.tile(m, (n, 1))


def task_prior(Y_train, fam_train, fam_query, fallback=None):
    """Mean training score of each model within the prompt's task family (needs the task label)."""
    table = {f: Y_train[fam_train == f].mean(0) for f in np.unique(fam_train)}
    glob = Y_train.mean(0) if fallback is None else fallback
    return np.stack([table.get(f, glob) for f in fam_query])


def knn_predict(E_train, Y_train, E_query, k=50, batch=2048):
    """Average score of the k most similar training prompts (cosine; embeddings are normalised)."""
    Et = torch.from_numpy(E_train)
    Yt = torch.from_numpy(Y_train.astype(np.float32))
    out = []
    for i in range(0, len(E_query), batch):
        s = torch.from_numpy(E_query[i:i + batch]) @ Et.T
        idx = s.topk(k, dim=1).indices
        out.append(Yt[idx].mean(1).numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- learned routers
class MLP(nn.Module):
    def __init__(self, d_in, d_out, hidden=(256, 256), dropout=0.1):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _train(model, loss_fn, X, T, Xv, Tv, seed, lr=1e-3, wd=1e-4, epochs=60, batch=512, patience=6):
    g = torch.Generator().manual_seed(seed)
    X, T, Xv, Tv = map(lambda a: torch.as_tensor(a, dtype=torch.float32 if a.dtype != np.int64 else torch.long),
                       (X, T, Xv, Tv))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad, history = float("inf"), None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            loss = loss_fn(model(X[b]), T[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(Xv), Tv))
            tl = float(loss_fn(model(X[:8192]), T[:8192]))
        history.append((ep + 1, tl, vl))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def fit_score_router(X, Y, Xv, Yv, seed=0, hidden=(256, 256), dropout=0.1, **kw):
    """Proposed router: one network, one sigmoid output per model, BCE on the (soft) judge scores.

    hidden=() gives a multi-output logistic regression (linear router)."""
    torch.manual_seed(seed)
    model = MLP(X.shape[1], Y.shape[1], hidden, dropout)
    model, hist = _train(model, nn.BCEWithLogitsLoss(), X, Y, Xv, Yv, seed, **kw)

    def predict(Xq):
        with torch.no_grad():
            return torch.sigmoid(model(torch.as_tensor(Xq, dtype=torch.float32))).numpy()
    predict.history = hist
    predict.n_params = sum(p.numel() for p in model.parameters())
    return predict


def best_model_labels(Y, C, lam, ties="cheap"):
    """For the direct classifier: the model with the highest true utility Y - lam*C.
    ties='cheap' breaks ties toward the cheaper model, ties='strong' toward the more expensive one."""
    U = Y - lam * C
    order = np.argsort(C.mean(0))                        # cheapest first, so argmax breaks ties cheaply
    if ties == "strong":
        order = order[::-1]
    return order[np.argmax(U[:, order], axis=1)].astype(np.int64)


def fit_direct_router(X, labels, Xv, labels_v, n_models, seed=0, hidden=(256, 256), dropout=0.1,
                      balanced=False, **kw):
    """Baseline for H2: a softmax classifier that directly predicts which model to call for one lambda.
    balanced=True weights classes by inverse frequency."""
    torch.manual_seed(seed)
    model = MLP(X.shape[1], n_models, hidden, dropout)
    w = None
    if balanced:
        cnt = np.bincount(labels, minlength=n_models).astype(np.float32)
        w = torch.tensor(np.where(cnt > 0, cnt.sum() / (n_models * np.maximum(cnt, 1)), 0.0), dtype=torch.float32)
    model, hist = _train(model, nn.CrossEntropyLoss(weight=w), X, labels, Xv, labels_v, seed, **kw)

    def choose(Xq):
        with torch.no_grad():
            return model(torch.as_tensor(Xq, dtype=torch.float32)).argmax(1).numpy()
    choose.history = hist
    return choose
