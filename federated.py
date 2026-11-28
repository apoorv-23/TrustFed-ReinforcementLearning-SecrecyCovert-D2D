import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import parameters_to_vector, vector_to_parameters

AGGREGATORS = ("trust", "fedavg", "median")

class RiskMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1), nn.Sigmoid(),
        )
    def forward(self, x):
        return self.net(x)


class LocalRiskDataset:
    def __init__(self, maxlen: int, dim: int = 5):
        self.maxlen = int(maxlen)
        self.X = np.zeros((self.maxlen, dim), dtype=np.float32)
        self.y = np.zeros(self.maxlen, dtype=np.float32)
        self.ptr = 0
        self.n = 0

    def add(self, x, y):
        self.X[self.ptr] = x
        self.y[self.ptr] = y
        self.ptr = (self.ptr + 1) % self.maxlen
        self.n = min(self.n + 1, self.maxlen)

    def size(self) -> int:
        return self.n

    def as_arrays(self):
        return self.X[:self.n].copy(), self.y[:self.n].copy()


def _get_vec(model) -> np.ndarray:
    return parameters_to_vector(model.parameters()).detach().cpu().numpy().astype(np.float64)


def _set_vec(model, vec: np.ndarray):
    vector_to_parameters(torch.as_tensor(vec, dtype=torch.float32), model.parameters())


class FederatedRiskTrainer:
    def __init__(self, cfg, input_dim: int, aggregator: str = "trust", seed: int = 0):
        if aggregator not in AGGREGATORS:
            raise ValueError(f"unknown aggregator {aggregator}; choose from {AGGREGATORS}")
        self.cfg = cfg
        self.aggregator = aggregator
        self.rng = np.random.default_rng(seed + 7919)
        self.global_model = RiskMLP(input_dim, cfg.fl_hidden_dim)
        self.rounds_done = 0
        self.prev_trust = {}           

    @property
    def is_trained(self) -> bool:
        return self.rounds_done > 0

    def _train_local(self, X, y):
        model = copy.deepcopy(self.global_model)
        model.train()
        n = len(X)
        perm = self.rng.permutation(n)
        n_val = max(1, int(self.cfg.fl_val_fraction * n))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        Xt, yt = torch.as_tensor(X[tr_idx]), torch.as_tensor(y[tr_idx]).unsqueeze(1)
        Xv, yv = torch.as_tensor(X[val_idx]), torch.as_tensor(y[val_idx]).unsqueeze(1)
        opt = optim.Adam(model.parameters(), lr=self.cfg.fl_local_lr)
        bce = nn.BCELoss()
        bs = self.cfg.fl_batch_size
        for _ in range(self.cfg.fl_local_epochs):
            order = self.rng.permutation(len(tr_idx))
            for s in range(0, len(order), bs):
                idx = torch.as_tensor(order[s:s + bs])
                loss = bce(model(Xt[idx]).clamp(1e-6, 1 - 1e-6), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = bce(model(Xv).clamp(1e-6, 1 - 1e-6), yv).item()
        return _get_vec(model), val_loss, len(tr_idx)

    def _trust(self, cids, U, val_losses):
        c = self.cfg
        ref = U.mean(axis=0)
        ref_norm = np.linalg.norm(ref) + 1e-12
        norms = np.linalg.norm(U, axis=1) + 1e-12
        consistency = np.maximum((U * ref).sum(axis=1) / (norms * ref_norm), 0.0)
        dev = np.linalg.norm(U - ref, axis=1)
        deviation = np.exp(-dev / (np.std(dev) + 1e-8))       
        validation = np.exp(-np.asarray(val_losses))
        raw = consistency ** c.trust_psi_c * validation ** c.trust_psi_v * deviation ** c.trust_psi_mu
        trust = raw / raw.sum() if raw.sum() > 0 else np.full(len(cids), 1.0 / len(cids))
        trust = np.clip(trust, c.trust_clip_min, c.trust_clip_max)
        trust = trust / trust.sum()
        w0 = 1.0 / len(cids)
        smooth = np.array([c.trust_ema_lambda * self.prev_trust.get(cid, w0) + (1 - c.trust_ema_lambda) * t
                           for cid, t in zip(cids, trust)])
        smooth = smooth / smooth.sum()
        for cid, s in zip(cids, smooth):
            self.prev_trust[cid] = float(s)
        return smooth

    def aggregate(self, datasets):
        cfg = self.cfg
        cids = [i for i, ds in enumerate(datasets) if ds.size() >= cfg.fl_min_samples]
        if cfg.fl_clients_per_round and len(cids) > cfg.fl_clients_per_round:
            cids = sorted(self.rng.choice(cids, size=cfg.fl_clients_per_round, replace=False).tolist())

        g = _get_vec(self.global_model)
        local, vals, ns, used = [], [], [], []
        for cid in cids:
            X, y = datasets[cid].as_arrays()
            vec, vl, n = self._train_local(X, y)
            local.append(vec); vals.append(vl); ns.append(n); used.append(cid)
        if not used:
            return

        U = np.stack(local) - g                     
        ns = np.asarray(ns, dtype=np.float64)
        if self.aggregator == "fedavg":
            w = ns / ns.sum()
            agg = (w[:, None] * U).sum(axis=0)
        elif self.aggregator == "median":
            agg = np.median(U, axis=0)
        else:
            w = ns * self._trust(used, U, vals)     
            w = w / w.sum()
            agg = (w[:, None] * U).sum(axis=0)

        _set_vec(self.global_model, g + agg)        
        self.rounds_done += 1

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        self.global_model.eval()
        with torch.no_grad():
            return self.global_model(torch.as_tensor(X)).numpy().reshape(-1)
