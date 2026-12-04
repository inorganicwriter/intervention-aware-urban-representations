"""Cell-level representation model: S -> z, then [z, T] -> six responses.

* Encoder: an MLP over the cell's state inputs (history, location, population,
  pre-opening network, optionally AlphaEarth), plus an optional small CNN over
  the station's 1500 m satellite composites at opening-4 and -2. Output z (64-d).
* Head: an MLP over [z, T] (opening year, station type, lines, own-line
  accessibility gain, cell position) predicting the six standardized targets.
* Loss: Huber on standardized targets, missing targets masked, each cell
  weighted by its station weight (centre 0.5, valid ring cells share 0.5).

Inputs are standardized with training-fold statistics only; missing values
become 0 plus a missing indicator. Early stopping uses held-out training
cities, never the test fold.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn


@dataclass
class Config:
    z_dim: int = 64
    hidden: int = 256
    dropout: float = 0.1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 300
    patience: int = 40
    huber_delta: float = 1.0
    use_treatment: bool = True
    ensemble: int = 1  # models averaged per fit (different initializations)
    sv_dim: int = 64  # street-view projection width
    sv_dropout: float = 0.2  # chance of hiding a row's street view in training


class Standardizer:
    """Train-only mean/sd, NaN -> 0 with indicators for columns that have NaN."""

    def fit(self, x: np.ndarray) -> Standardizer:
        finite = np.isfinite(x)
        self.keep = finite.any(axis=0)
        x = np.where(finite, x, np.nan)[:, self.keep]
        self.mean = np.nanmean(x, axis=0)
        self.std = np.nanstd(x, axis=0)
        self.std = np.where(self.std > 1e-9, self.std, 1.0)
        self.flag = (~np.isfinite(x)).any(axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = x[:, self.keep]
        finite = np.isfinite(x)
        z = np.where(finite, (x - self.mean) / self.std, 0.0)
        z = np.clip(z, -10, 10)
        if self.flag.any():
            z = np.hstack([z, (~finite[:, self.flag]).astype(float)])
        return z.astype(np.float32)


def mlp(n_in: int, hidden: int, n_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))


class SatelliteCNN(nn.Module):
    def __init__(self, channels: int, n_out: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, n_out))

    def forward(self, x):
        return self.net(x)


class CellModel(nn.Module):
    def __init__(self, n_state: int, n_treatment: int, n_targets: int, cfg: Config,
                 satellite_channels: int = 0, n_streetview: int = 0):
        super().__init__()
        self.cnn = SatelliteCNN(satellite_channels) if satellite_channels else None
        self.sv = (nn.Sequential(nn.Linear(n_streetview, cfg.sv_dim), nn.LayerNorm(cfg.sv_dim), nn.GELU())
                   if n_streetview else None)
        n_enc = n_state + (32 if self.cnn is not None else 0) + (cfg.sv_dim + 1 if self.sv is not None else 0)
        self.encoder = mlp(n_enc, cfg.hidden, cfg.z_dim, cfg.dropout)
        self.head = mlp(cfg.z_dim + n_treatment, cfg.hidden, n_targets, cfg.dropout)

    def embed(self, s, image=None, sv=None, sv_on=None):
        if self.cnn is not None:
            s = torch.cat([s, self.cnn(image)], dim=1)
        if self.sv is not None:
            s = torch.cat([s, self.sv(sv) * sv_on, sv_on], dim=1)
        return self.encoder(s)

    def forward(self, s, t, image=None, sv=None, sv_on=None):
        z = self.embed(s, image, sv, sv_on)
        return self.head(torch.cat([z, t], dim=1)), z


def _loss(pred, y, w, delta):
    mask = torch.isfinite(y)
    err = nn.functional.huber_loss(pred, torch.nan_to_num(y), delta=delta, reduction="none")
    err = (err * mask).sum(1) / mask.sum(1).clamp(min=1)
    return (err * w).sum() / w.sum().clamp(min=1e-9)


def fit_predict(s: np.ndarray, t: np.ndarray, y: np.ndarray, w: np.ndarray, city: np.ndarray,
                train: np.ndarray, seed: int, cfg: Config, images: np.ndarray | None = None,
                image_index: np.ndarray | None = None, device: str = "cuda",
                streetview: np.ndarray | None = None):
    """Fit on ``train`` rows; return (predictions in target units, z) for all rows.

    ``images`` is (n_stations, C, H, W); ``image_index`` maps each row to its
    station image (-1: none, zeros are used and the CNN learns to ignore them).
    ``streetview`` is (n_rows, d) with NaN rows where a cell has no street
    view; it gets its own projection and an availability bit, and is hidden
    for a random ``cfg.sv_dropout`` share of rows in each training batch.
    With ``cfg.ensemble > 1`` the predictions (and z) of that many
    initializations are averaged.
    """
    if cfg.ensemble > 1:
        one = replace(cfg, ensemble=1)
        runs = [fit_predict(s, t, y, w, city, train, seed * 1000 + k, one, images, image_index, device,
                            streetview) for k in range(cfg.ensemble)]
        # Latent coordinates are unaligned across independent initializations; average predictions only.
        return np.mean([r[0] for r in runs], axis=0), runs[0][1]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cities = np.unique(city[train])
    n_valid = max(1, round(0.15 * len(cities)))
    valid_cities = rng.choice(cities, n_valid, replace=False)
    valid = train & np.isin(city, valid_cities)
    fit_rows = train & ~valid

    s_std = Standardizer().fit(s[fit_rows])
    t_std = Standardizer().fit(t[fit_rows]) if cfg.use_treatment else None
    y_mean = np.nanmean(y[fit_rows], axis=0)
    y_sd = np.nanstd(y[fit_rows], axis=0)
    y_sd = np.where(y_sd > 1e-9, y_sd, 1.0)
    S = torch.tensor(s_std.transform(s), device=device)
    T = (torch.tensor(t_std.transform(t), device=device) if t_std
         else torch.zeros((len(s), 0), device=device))
    Y = torch.tensor(((y - y_mean) / y_sd).astype(np.float32), device=device)
    W = torch.tensor(w.astype(np.float32), device=device)
    SV = SV_ON = None
    if streetview is not None:
        has = np.isfinite(streetview).all(axis=1)
        fit_sv = fit_rows & has
        if fit_sv.any():
            mu = streetview[fit_sv].mean(0)
            sd = streetview[fit_sv].std(0) + 1e-6
            SV = torch.tensor(np.where(has[:, None], (streetview - mu) / sd, 0.0).astype(np.float32), device=device)
            SV_ON = torch.tensor(has[:, None].astype(np.float32), device=device)
    img = None
    if images is not None:
        stack = np.concatenate([images, np.zeros((1, *images.shape[1:]), images.dtype)])
        idx = np.where(image_index >= 0, image_index, len(images))
        fit_img = np.unique(image_index[fit_rows])
        fit_img = fit_img[fit_img >= 0]
        ref_imgs = images[fit_img] if len(fit_img) else images
        chan_mean = np.nanmean(ref_imgs, axis=(0, 2, 3), keepdims=True)
        chan_sd = np.nanstd(ref_imgs, axis=(0, 2, 3), keepdims=True) + 1e-6
        stack = np.nan_to_num((stack - chan_mean) / chan_sd).astype(np.float32)
        stack[-1] = 0.0
        img_all = torch.tensor(stack, device=device)
        img = torch.tensor(idx, device=device)
    model = CellModel(S.shape[1], T.shape[1], Y.shape[1], cfg,
                      images.shape[1] if images is not None else 0,
                      SV.shape[1] if SV is not None else 0).to(device)

    def sv_of(b, train_mode):
        if SV is None:
            return None, None
        on = SV_ON[b]
        if train_mode and cfg.sv_dropout > 0:
            on = on * (torch.rand_like(on) >= cfg.sv_dropout)
        return SV[b], on
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def run(rows, train_mode):
        model.train(train_mode)
        rows_t = torch.tensor(np.flatnonzero(rows), device=device)
        if train_mode:
            rows_t = rows_t[torch.randperm(len(rows_t), device=device)]
        total, weight = 0.0, 0.0
        for start in range(0, len(rows_t), cfg.batch_size):
            b = rows_t[start:start + cfg.batch_size]
            image = img_all[img[b]] if img is not None else None
            sv, sv_on = sv_of(b, train_mode)
            with torch.set_grad_enabled(train_mode):
                pred, _ = model(S[b], T[b], image, sv, sv_on)
                loss = _loss(pred, Y[b], W[b], cfg.huber_delta)
                if train_mode:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            total += float(loss) * float(W[b].sum())
            weight += float(W[b].sum())
        return total / max(weight, 1e-9)

    best, best_state, stale = np.inf, None, 0
    for _ in range(cfg.max_epochs):
        run(fit_rows, True)
        score = run(valid, False)
        if score < best - 1e-4:
            best, stale = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    preds, zs = [], []
    with torch.no_grad():
        for start in range(0, len(S), 4096):
            b = torch.arange(start, min(start + 4096, len(S)), device=device)
            image = img_all[img[b]] if img is not None else None
            sv, sv_on = sv_of(b, False)
            pred, z = model(S[b], T[b], image, sv, sv_on)
            preds.append(pred.cpu().numpy())
            zs.append(z.cpu().numpy())
    return np.vstack(preds) * y_sd + y_mean, np.vstack(zs)
