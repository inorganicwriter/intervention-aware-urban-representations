"""Token-fusion response model: untreated-dynamics pretraining, then placebo-debiased joint fine-tuning.

Encoder (one cell): a [CLS] token plus up to 11 modality tokens -
the cell's own state (``state.parquet``), its eight neighbours' histories
(``neighbours.parquet``, each with a position embedding), AlphaEarth and the
station's street view - fused by a small Transformer. Missing tokens are
masked, and in training each token is hidden at random (modality dropout), so
the model works with any subset of modalities. z is the projected [CLS] output.

Pretraining (optional, once per fold, never on the held-out cities): on untreated
donor grids, z predicts the cell's change from the matching window minus the
city donor mean at years 1-5 (``build_pretrain_table.py``), the same quantity
a label subtracts through its controls.

Fine-tuning, jointly on real and pseudo-treated cells:

* bias head  b(z without street view): one output per target column
  (estimator x outcome x year). Pseudo-treated labels are pure bias + noise,
  so they identify it; street view is withheld because those cells have none.
* response head tau(z, station context; T): one output per outcome x year,
  shared by the estimators. The station context is the mean of the hidden
  states of the station's cells in the batch (the 3x3 structure); T modulates
  it through FiLM.
* a real cell's label for estimator e is tau + b_e, a pseudo-treated cell's is
  b_e. The loss is a Huber loss scaled by a learned noise variance per
  estimator and outcome plus the matching SE, with station weights.

Only tau is the response; tau + b_match is the label prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

N_NEIGHBOURS = 8


@dataclass
class StationConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    z_dim: int = 64
    dropout: float = 0.1
    token_dropout: float = 0.15  # chance of hiding each optional token in training
    sv_dropout: float | None = None  # optional override for street-view token dropout
    lr: float = 3e-4
    encoder_lr: float = 1e-4  # encoder learning rate when it was pretrained
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 300
    patience: int = 40
    huber_delta: float = 1.0
    fake_weight: float = 1.0
    min_log_var: float = -3.0
    pretrain_epochs: int = 8
    pretrain_lr: float = 1e-3
    pretrain_batch: int = 2048
    pretrain_mode: str = "dynamics"  # "dynamics" (untreated change) or "masked" (t-2 spatial reconstruction)
    nb_mode: str = "tokens"  # "tokens" (8 directional tokens) or "summary" (1 rotation-invariant mean+std token)
    arch: str = "token"  # "token" (per-cell token Transformer) or "spatial" (MLP cell encoder + 3x3 cross-cell Transformer)
    spatial_hidden: int = 256  # width of the MLP cell encoder and head under arch="spatial"
    metric_weight: float = 0.0  # weight of cross-station response-similarity alignment loss on z
    residual_own: bool = False  # residual skip from own state into z
    gated_context: bool = False  # zero-init gated 3x3 station context + FiLM directly on z
    single_head: bool = False  # predict labels directly via tau with plain station-weighted Huber loss
    ensemble: int = 1


@dataclass
class StationData:
    """Row-aligned arrays for the labelled cells (NaN where missing)."""

    s: np.ndarray            # (n, ds) state
    nb: np.ndarray           # (n, 8, dn) neighbour histories
    t: np.ndarray            # (n, dt) treatment
    y: np.ndarray            # (n, K) targets
    se: np.ndarray           # (n, K) matching SE, NaN otherwise
    group: np.ndarray        # (n,) station id (pseudo-treated cells: their own)
    w: np.ndarray            # (n,) station weights
    city: np.ndarray         # (n,)
    col_estimator: np.ndarray  # (K,) estimator index of each target column
    col_outcome: np.ndarray    # (K,) outcome index
    col_tau: np.ndarray        # (K,) index into the outcome x year response
    n_tau: int
    ae: np.ndarray | None = None  # (n, 64)
    sv: np.ndarray | None = None  # (n, dsv)
    pos: np.ndarray | None = None  # (n,) 0..8 index of (d_row+1)*3 + (d_col+1) in the station's 3x3 grid


@dataclass
class PretrainData:
    s: np.ndarray
    nb: np.ndarray
    d: np.ndarray            # (m, n_tau) untreated dynamics, same outcome x year order as tau
    city: np.ndarray


def _standardize(x: np.ndarray, rows: np.ndarray, axis=0):
    """Mean/sd from ``rows``; returns (values with NaN -> 0, finite mask)."""
    fit = x[rows]
    mean = np.nanmean(fit.reshape(-1, x.shape[-1]), axis=0)
    sd = np.nanstd(fit.reshape(-1, x.shape[-1]), axis=0)
    mean, sd = np.nan_to_num(mean), np.where(np.nan_to_num(sd) > 1e-9, sd, 1.0)
    finite = np.isfinite(x)
    return np.clip(np.where(finite, (x - mean) / sd, 0.0), -10, 10).astype(np.float32), finite, (mean, sd)


def _apply(x: np.ndarray, mean, sd):
    finite = np.isfinite(x)
    return np.clip(np.where(finite, (x - mean) / sd, 0.0), -10, 10).astype(np.float32), finite


def summarize_neighbours(nb: np.ndarray) -> np.ndarray:
    """Collapse (n, 8, dn) neighbour histories into (n, 1, 2*dn) valid-only mean + std.

    Statistics are computed strictly over finite neighbours (off-grid/missing
    neighbours are never zero-filled). Cells with <2 valid neighbours leave std
    as NaN so the missingness indicator marks it explicitly.
    """
    valid = np.isfinite(nb)
    cnt = valid.sum(axis=1)  # (n, dn)
    sum_v = np.where(valid, nb, 0.0).sum(axis=1)
    mean = np.where(cnt >= 1, sum_v / np.maximum(cnt, 1), np.nan)
    diff = np.where(valid, nb - np.nan_to_num(mean)[:, None, :], 0.0)
    var = np.where(cnt >= 2, (diff ** 2).sum(axis=1) / np.maximum(cnt, 1), np.nan)
    std = np.sqrt(np.where(np.isfinite(var), np.maximum(var, 0.0), np.nan))
    return np.concatenate([mean, std], axis=1)[:, None, :].astype(np.float32)


def _prepare_nb(nb: np.ndarray, cfg: StationConfig) -> np.ndarray:
    return summarize_neighbours(nb) if cfg.nb_mode == "summary" else nb


class Encoder(nn.Module):
    def __init__(self, ds: int, dn: int, cfg: StationConfig, d_ae: int = 0, d_sv: int = 0):
        super().__init__()
        d = cfg.d_model
        n_nb = 1 if cfg.nb_mode == "summary" else N_NEIGHBOURS
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.own = nn.Sequential(nn.Linear(2 * ds, d), nn.GELU(), nn.Linear(d, d))
        self.nb = nn.Linear(2 * dn, d)
        self.nb_pos = nn.Parameter(torch.randn(1, n_nb, d) * 0.02)
        self.ae = nn.Linear(d_ae, d) if d_ae else None
        self.sv = nn.Sequential(nn.LayerNorm(d_sv), nn.Linear(d_sv, d)) if d_sv else None
        self.kind = nn.Parameter(torch.randn(1, 5, d) * 0.02)  # cls, own, nb, ae, sv
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 2 * d, cfg.dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.z_dim)
        self.own_skip = nn.Linear(2 * ds, cfg.z_dim) if cfg.residual_own else None

    def forward(self, s, nb, nb_on, ae=None, ae_on=None, sv=None, sv_on=None):
        n = s.shape[0]
        tokens = [self.cls.expand(n, -1, -1) + self.kind[:, 0:1], (self.own(s) + self.kind[:, 1]).unsqueeze(1),
                  self.nb(nb) + self.nb_pos + self.kind[:, 2:3]]
        on = [torch.ones(n, 2, dtype=torch.bool, device=s.device), nb_on]
        if self.ae is not None and ae is not None:
            tokens.append((self.ae(ae) + self.kind[:, 3]).unsqueeze(1))
            on.append(ae_on.unsqueeze(1))
        if self.sv is not None and sv is not None:
            tokens.append((self.sv(sv) + self.kind[:, 4]).unsqueeze(1))
            on.append(sv_on.unsqueeze(1))
        h = self.transformer(torch.cat(tokens, 1), src_key_padding_mask=~torch.cat(on, 1))
        z = self.out(self.norm(h[:, 0]))
        if self.own_skip is not None:
            z = z + self.own_skip(s)
        return z


def mlp(n_in: int, hidden: int, n_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, n_out))


def mlp3(n_in: int, hidden: int, n_out: int, dropout: float) -> nn.Sequential:
    """Three-layer MLP matching CellModel's capacity and regularization."""
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, n_out),
    )


class SpatialStationModel(nn.Module):
    """MLP cell encoder (256->256->64) + gated 1-layer 3x3 cross-cell Spatial Transformer.

    At initialization (spatial_gate == 0), this reduces identically to CellModel
    (MLP). During training, cells of the same station exchange state + AlphaEarth
    + street-view context via position-aware 3x3 self-attention, while isolated
    pseudo-treated cells (group size 1) gain no extra cross-cell capacity.
    """

    def __init__(self, ds: int, dt: int, n_cols: int, n_tau: int, cfg: StationConfig,
                 d_ae: int = 0, d_sv: int = 0):
        super().__init__()
        self.n_cols = n_cols
        self.single_head = True
        sv_dim = 64
        self.sv_proj = (nn.Sequential(nn.Linear(d_sv, sv_dim), nn.LayerNorm(sv_dim), nn.GELU())
                        if d_sv else None)
        n_enc = 2 * ds + (d_ae + 1 if d_ae else 0) + (sv_dim + 1 if d_sv else 0)
        self.cell_encoder = mlp3(n_enc, cfg.spatial_hidden, cfg.z_dim, cfg.dropout)
        self.pos_emb = nn.Embedding(9, cfg.z_dim)
        self.spatial_attn = nn.TransformerEncoderLayer(
            cfg.z_dim, cfg.n_heads, 2 * cfg.z_dim, cfg.dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.spatial_norm = nn.LayerNorm(cfg.z_dim)
        self.spatial_gate = nn.Parameter(torch.zeros(1))
        self.head = mlp3(cfg.z_dim + 2 * dt, cfg.spatial_hidden, n_tau, cfg.dropout)

    def encode_cells(self, s, ae=None, ae_on=None, sv=None, sv_on=None):
        parts = [s]
        if ae is not None:
            on = ae_on.unsqueeze(1).to(s.dtype)
            parts += [ae * on, on]
        if self.sv_proj is not None and sv is not None:
            on = sv_on.unsqueeze(1).to(s.dtype)
            parts += [self.sv_proj(sv) * on, on]
        return self.cell_encoder(torch.cat(parts, dim=1))

    def spatial_fuse(self, z_cell: torch.Tensor, group: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Apply position-aware 3x3 cross-cell self-attention within each station group."""
        uniq, inv = torch.unique(group, return_inverse=True)
        n_g = len(uniq)
        counts = torch.bincount(inv, minlength=n_g)
        max_len = int(counts.max().item())
        if max_len <= 1:
            return z_cell
        # Sort by group so each station forms a contiguous slice; scatter into (n_g, max_len, z_dim).
        order = torch.argsort(inv, stable=True)
        inv_s = inv[order]
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(len(group), device=group.device) - starts[inv_s]
        buf = torch.zeros((n_g, max_len, z_cell.shape[1]), device=z_cell.device, dtype=z_cell.dtype)
        pad = torch.ones((n_g, max_len), device=z_cell.device, dtype=torch.bool)
        tokens = z_cell[order] + self.pos_emb(pos[order].clamp(0, 8))
        buf[inv_s, slot] = tokens
        pad[inv_s, slot] = False
        attended = self.spatial_norm(self.spatial_attn(buf, src_key_padding_mask=pad))
        delta = torch.empty_like(z_cell)
        delta[order] = attended[inv_s, slot]
        return z_cell + torch.tanh(self.spatial_gate) * delta

    def forward_batch(self, s, t, group, pos, ae=None, ae_on=None, sv=None, sv_on=None):
        z_cell = self.encode_cells(s, ae, ae_on, sv, sv_on)
        z = self.spatial_fuse(z_cell, group, pos)
        tau = self.head(torch.cat([z, t], dim=1))
        bias = torch.zeros((len(z), self.n_cols), device=z.device, dtype=z.dtype)
        return tau, bias, z


def response_alignment_loss(z: torch.Tensor, y: torch.Tensor, group: torch.Tensor,
                            real: torch.Tensor) -> torch.Tensor:
    """Align cross-station cosine similarity in z with standardized response vector similarity."""
    mask = torch.isfinite(y)
    keep = real & (mask.sum(dim=1) >= 2)
    if int(keep.sum().item()) < 4:
        return z.new_zeros(())
    zk = z[keep]
    yk = torch.nan_to_num(y[keep])
    mk = mask[keep].to(z.dtype)
    gk = group[keep]
    zn = nn.functional.normalize(zk, dim=1, eps=1e-6)
    sz = zn @ zn.T  # (m, m)
    # Pairwise cosine similarity of y over shared finite outcomes.
    shared = mk @ mk.T
    num = (yk * mk) @ (yk * mk).T
    yn2 = (yk ** 2) * mk
    den = torch.sqrt((yn2 @ mk.T) * (mk @ yn2.T)).clamp(min=1e-6)
    sy = (num / den).clamp(-1.0, 1.0)
    pair = (gk[:, None] != gk[None, :]) & (shared >= 2.0)
    pair = torch.triu(pair, diagonal=1)
    if not pair.any():
        return z.new_zeros(())
    return nn.functional.mse_loss(sz[pair], sy[pair])


class StationModel(nn.Module):
    def __init__(self, ds, dn, dt, n_cols, n_tau, n_estimators, n_outcomes, cfg: StationConfig,
                 d_ae=0, d_sv=0):
        super().__init__()
        self.encoder = Encoder(ds, dn, cfg, d_ae, d_sv)
        self.gated_context = cfg.gated_context
        self.single_head = cfg.single_head
        self.n_cols = n_cols
        z, h = cfg.z_dim, cfg.d_model
        self.bias_head = None if cfg.single_head else mlp(z, h, n_cols, cfg.dropout)
        if cfg.gated_context:
            self.context_gate = nn.Parameter(torch.zeros(1))
            self.film = nn.Linear(2 * dt, 2 * z)
            self.response = mlp(z, h, n_tau, cfg.dropout)
        else:
            self.hidden = nn.Sequential(nn.Linear(z, h), nn.GELU())
            self.film = nn.Linear(2 * dt, 4 * h)
            self.response = mlp(2 * h, h, n_tau, cfg.dropout)
        self.log_var = nn.Parameter(torch.zeros(n_estimators, n_outcomes))

    def heads(self, z, z_bias, t, group):
        """Response (outcome x year) and bias (per target column) for a batch of cells."""
        uniq, inverse = torch.unique(group, return_inverse=True)
        count = torch.zeros(len(uniq), device=z.device).index_add_(0, inverse, torch.ones_like(group, dtype=z.dtype))
        if self.gated_context:
            total = torch.zeros(len(uniq), z.shape[1], device=z.device).index_add_(0, inverse, z)
            context = (total / count.unsqueeze(1))[inverse]
            z_eff = z + torch.tanh(self.context_gate) * context
            gamma, beta = self.film(t).chunk(2, dim=1)
            u = z_eff * (1 + gamma) + beta
        else:
            h = self.hidden(z)
            total = torch.zeros(len(uniq), h.shape[1], device=h.device).index_add_(0, inverse, h)
            context = (total / count.unsqueeze(1))[inverse]
            gamma, beta = self.film(t).chunk(2, dim=1)
            u = torch.cat([h, context], 1) * (1 + gamma) + beta
        bias = (torch.zeros((len(z), self.n_cols), device=z.device, dtype=z.dtype)
                if self.bias_head is None else self.bias_head(z_bias))
        return self.response(u), bias


class _Tensors:
    """Device copies of the standardized inputs."""

    def __init__(self, data: StationData, fit_rows: np.ndarray, device: str, cfg: StationConfig,
                 stats: dict | None = None):
        nb_raw = _prepare_nb(data.nb, cfg)
        if stats is None:
            stats = {"s": _standardize(data.s, fit_rows)[2], "nb": _standardize(nb_raw, fit_rows)[2]}
        s, s_ok = _apply(data.s, *stats["s"])
        nb, nb_ok = _apply(nb_raw, *stats["nb"])
        t, t_ok, _ = _standardize(data.t, fit_rows)
        tt = lambda a: torch.tensor(a, device=device)  # noqa: E731
        self.s = tt(np.concatenate([s, (~s_ok).astype(np.float32)], 1))
        self.nb = tt(np.concatenate([nb, (~nb_ok).astype(np.float32)], 2))
        self.nb_on = tt(nb_ok.any(axis=2))
        self.t = tt(np.concatenate([t, (~t_ok).astype(np.float32)], 1))
        self.ae = self.ae_on = self.sv = self.sv_on = None
        if data.ae is not None:
            ae, ae_ok, _ = _standardize(data.ae, fit_rows)
            self.ae, self.ae_on = tt(ae), tt(ae_ok.all(axis=1))
        if data.sv is not None:
            sv, sv_ok, _ = _standardize(data.sv, fit_rows)
            self.sv, self.sv_on = tt(sv), tt(sv_ok.all(axis=1))
        self.stats = stats


def _token_dropout(on: torch.Tensor, p: float, train: bool) -> torch.Tensor:
    return on & (torch.rand(on.shape, device=on.device) >= p) if train and p > 0 else on


def _encode(model, x: _Tensors, b, cfg, train, with_sv=True):
    p = cfg.token_dropout
    p_sv = cfg.sv_dropout if cfg.sv_dropout is not None else p
    nb_on = _token_dropout(x.nb_on[b], p, train)
    ae_on = _token_dropout(x.ae_on[b], p, train) if x.ae is not None else None
    sv_on = None
    if x.sv is not None:
        sv_on = _token_dropout(x.sv_on[b], p_sv, train) if with_sv else torch.zeros_like(x.sv_on[b])
    return model.encoder(x.s[b], x.nb[b], nb_on, x.ae[b] if x.ae is not None else None, ae_on,
                         x.sv[b] if x.sv is not None else None, sv_on)


def _group_batches(group: np.ndarray, rows: np.ndarray, size: int, rng) -> list[np.ndarray]:
    """Shuffled batches of whole groups (stations)."""
    idx = np.flatnonzero(rows)
    order = np.argsort(group[idx], kind="stable")
    idx = idx[order]
    starts = np.flatnonzero(np.r_[True, group[idx][1:] != group[idx][:-1]])
    chunks = np.split(idx, starts[1:])
    rng.shuffle(chunks)
    batches, current, n = [], [], 0
    for chunk in chunks:
        current.append(chunk)
        n += len(chunk)
        if n >= size:
            batches.append(np.concatenate(current))
            current, n = [], 0
    if current:
        batches.append(np.concatenate(current))
    return batches


def pretrain_encoder(data: StationData, pre: PretrainData, rows: np.ndarray, seed: int, cfg: StationConfig,
                     device: str = "cuda") -> dict:
    """Untreated-dynamics pretraining on ``rows`` of ``pre``; returns the encoder state and input scaling.

    Run once per fold (excluding its held-out cities) and pass the result to
    every ``fit_station_model`` call of that fold.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pre_nb = _prepare_nb(pre.nb, cfg)
    stats = {"s": _standardize(pre.s, rows)[2], "nb": _standardize(pre_nb, rows)[2]}
    s, s_ok = _apply(pre.s[rows], *stats["s"])
    nb, nb_ok = _apply(pre_nb[rows], *stats["nb"])
    d = pre.d[rows]
    d_mean, d_sd = np.nanmean(d, 0), np.nanstd(d, 0) + 1e-6
    S = torch.tensor(np.concatenate([s, (~s_ok).astype(np.float32)], 1), device=device)
    NB = torch.tensor(np.concatenate([nb, (~nb_ok).astype(np.float32)], 2), device=device)
    NB_ON = torch.tensor(nb_ok.any(axis=2), device=device)
    D = torch.tensor(((d - d_mean) / d_sd).astype(np.float32), device=device)
    encoder = Encoder(pre.s.shape[1], pre_nb.shape[2], cfg,
                      data.ae.shape[1] if data.ae is not None else 0,
                      data.sv.shape[1] if data.sv is not None else 0).to(device)
    head = mlp(cfg.z_dim, cfg.d_model, D.shape[1], cfg.dropout).to(device)
    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.pretrain_lr, weight_decay=cfg.weight_decay)
    steps = cfg.pretrain_epochs * int(np.ceil(len(S) / cfg.pretrain_batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.pretrain_lr, total_steps=max(steps, 1))
    encoder.train()
    head.train()
    for _ in range(cfg.pretrain_epochs):
        perm = torch.tensor(rng.permutation(len(S)), device=device)
        for start in range(0, len(S), cfg.pretrain_batch):
            b = perm[start:start + cfg.pretrain_batch]
            z = encoder(S[b], NB[b], _token_dropout(NB_ON[b], cfg.token_dropout, True))
            target = D[b]
            mask = torch.isfinite(target)
            err = nn.functional.huber_loss(head(z), torch.nan_to_num(target), delta=cfg.huber_delta,
                                           reduction="none")
            loss = (err * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return {"encoder": {k: v.detach().clone() for k, v in encoder.state_dict().items()}, "stats": stats,
            "final_loss": float(loss.detach())}


def pretrain_masked_encoder(
    data: StationData,
    pre: PretrainData | None,
    pre_rows: np.ndarray | None,
    train_data_rows: np.ndarray,
    seed: int,
    cfg: StationConfig,
    device: str = "cuda",
    nbr_s_cols: tuple[int, ...] = (),
) -> dict:
    """Self-supervised t-2 spatial-structure masked reconstruction on urban controls + training cells.

    Masks neighbour tokens/summary and 30% of self-state features, then
    reconstructs them from z. When neighbour tokens are masked, any ``*:nbr``
    columns in ``s`` (``nbr_s_cols``) are also masked so the encoder cannot
    trivially copy neighbour means from ``s``. Never touches post-opening
    changes or held-out cities.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    s_parts = [data.s[train_data_rows]]
    nb_parts = [_prepare_nb(data.nb[train_data_rows], cfg)]
    if pre is not None and pre_rows is not None and pre_rows.any():
        s_parts.append(pre.s[pre_rows])
        nb_parts.append(_prepare_nb(pre.nb[pre_rows], cfg))
    s_all = np.concatenate(s_parts, axis=0)
    nb_all = np.concatenate(nb_parts, axis=0)
    all_idx = np.ones(len(s_all), dtype=bool)
    s_std, s_ok, s_stat = _standardize(s_all, all_idx)
    nb_std, nb_ok, nb_stat = _standardize(nb_all, all_idx)
    stats = {"s": s_stat, "nb": nb_stat}

    S_VAL = torch.tensor(s_std, device=device)
    S_OK = torch.tensor(s_ok, device=device)
    NB_VAL = torch.tensor(nb_std, device=device)
    NB_OK = torch.tensor(nb_ok, device=device)
    NB_ON = torch.tensor(nb_ok.any(axis=2), device=device)
    nbr_idx = torch.tensor(list(nbr_s_cols), dtype=torch.long, device=device) if nbr_s_cols else None

    ds, n_nb, dn = s_all.shape[1], nb_all.shape[1], nb_all.shape[2]
    encoder = Encoder(ds, dn, cfg,
                      data.ae.shape[1] if data.ae is not None else 0,
                      data.sv.shape[1] if data.sv is not None else 0).to(device)
    head_s = mlp(cfg.z_dim, cfg.d_model, ds, cfg.dropout).to(device)
    head_nb = mlp(cfg.z_dim, cfg.d_model, n_nb * dn, cfg.dropout).to(device)
    params = list(encoder.parameters()) + list(head_s.parameters()) + list(head_nb.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.pretrain_lr, weight_decay=cfg.weight_decay)
    steps = cfg.pretrain_epochs * int(np.ceil(len(S_VAL) / cfg.pretrain_batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.pretrain_lr, total_steps=max(steps, 1))
    encoder.train()
    head_s.train()
    head_nb.train()
    last_loss = float("nan")
    for _ in range(cfg.pretrain_epochs):
        perm = torch.tensor(rng.permutation(len(S_VAL)), device=device)
        for start in range(0, len(S_VAL), cfg.pretrain_batch):
            b = perm[start:start + cfg.pretrain_batch]
            sv, sok = S_VAL[b], S_OK[b]
            nbv, nbok, nbon = NB_VAL[b], NB_OK[b], NB_ON[b]
            mask_s = sok & (torch.rand(sv.shape, device=device) < 0.30)
            mask_nb_tok = nbon & (torch.rand(nbon.shape, device=device) < 0.50)
            hide_s = mask_s.clone()
            if nbr_idx is not None and len(nbr_idx) > 0:
                any_nb_masked = mask_nb_tok.any(dim=1, keepdim=True)
                hide_s[:, nbr_idx] = hide_s[:, nbr_idx] | any_nb_masked
            s_in = torch.cat([sv.masked_fill(hide_s, 0.0), (~sok | hide_s).to(sv.dtype)], dim=1)
            nb_in = torch.cat([nbv.masked_fill(mask_nb_tok.unsqueeze(-1), 0.0),
                               (~nbok | mask_nb_tok.unsqueeze(-1)).to(nbv.dtype)], dim=2)
            z = encoder(s_in, nb_in, nbon & ~mask_nb_tok)
            loss_s = (nn.functional.huber_loss(head_s(z), sv, delta=cfg.huber_delta, reduction="none") * mask_s).sum()
            loss_s = loss_s / mask_s.sum().clamp(min=1)
            pred_nb = head_nb(z).view(-1, n_nb, dn)
            nb_loss_mask = nbok & mask_nb_tok.unsqueeze(-1)
            loss_nb = (nn.functional.huber_loss(pred_nb, nbv, delta=cfg.huber_delta, reduction="none") * nb_loss_mask).sum()
            loss_nb = loss_nb / nb_loss_mask.sum().clamp(min=1)
            loss = loss_s + loss_nb
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            last_loss = float(loss.detach())
    return {"encoder": {k: v.detach().clone() for k, v in encoder.state_dict().items()}, "stats": stats,
            "final_loss": last_loss}


def fit_station_model(data: StationData, train: np.ndarray, real: np.ndarray, seed: int, cfg: StationConfig,
                      pretrained: dict | None = None, device: str = "cuda") -> dict[str, np.ndarray]:
    """Fit on ``train`` rows (``real`` marks cells whose label includes tau); predict all rows.

    Returns ``tau`` (n, n_tau) and ``bias`` (n, K) in label units, and ``z`` (n, z_dim).
    """
    if cfg.ensemble > 1:
        one = replace(cfg, ensemble=1)
        runs = [fit_station_model(data, train, real, seed * 1000 + k, one, pretrained, device)
                for k in range(cfg.ensemble)]
        # Predictions are averaged; z spaces differ between members, so z is the first member's.
        return {"tau": np.mean([r["tau"] for r in runs], axis=0),
                "bias": np.mean([r["bias"] for r in runs], axis=0), "z": runs[0]["z"]}
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cities = np.unique(data.city[train])
    valid_cities = rng.choice(cities, max(1, round(0.15 * len(cities))), replace=False)
    valid = train & np.isin(data.city, valid_cities)
    fit_rows = train & ~valid

    x = _Tensors(data, fit_rows, device, cfg, pretrained["stats"] if pretrained else None)
    # One scale per outcome: the sd (and mean when single_head) of the fitted real labels.
    n_out = int(data.col_outcome.max()) + 1
    mean = np.zeros(data.y.shape[1], np.float32)
    scale = np.ones(data.y.shape[1], np.float32)
    for o in range(n_out):
        cols = data.col_outcome == o
        vals = data.y[np.ix_(fit_rows & real, cols)]
        if cfg.single_head or cfg.arch == "spatial":
            mu = np.nanmean(vals)
            mean[cols] = mu if np.isfinite(mu) else 0.0
        sd = np.nanstd(vals)
        scale[cols] = sd if np.isfinite(sd) and sd > 1e-9 else 1.0
    tau_mean = np.zeros(data.n_tau, np.float32)
    tau_scale = np.ones(data.n_tau, np.float32)
    tau_mean[data.col_tau] = mean
    tau_scale[data.col_tau] = scale
    Y = torch.tensor(((data.y - mean) / scale).astype(np.float32), device=device)
    SE2 = torch.tensor(np.nan_to_num(data.se / scale) ** 2, device=device, dtype=torch.float32)
    W = torch.tensor(data.w.astype(np.float32), device=device)
    REAL = torch.tensor(real, device=device)
    GROUP = torch.tensor(data.group, device=device)
    POS = torch.tensor(data.pos if data.pos is not None else np.full(len(data.group), 4, np.int64),
                       device=device, dtype=torch.long)
    COL_TAU = torch.tensor(data.col_tau, device=device)
    COL_E = torch.tensor(data.col_estimator, device=device)
    COL_O = torch.tensor(data.col_outcome, device=device)

    if cfg.arch == "spatial":
        model = SpatialStationModel(
            x.s.shape[1] // 2, x.t.shape[1] // 2, data.y.shape[1], data.n_tau, cfg,
            x.ae.shape[1] if x.ae is not None else 0,
            x.sv.shape[1] if x.sv is not None else 0,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        def forward(b, train_mode):
            p_sv = cfg.sv_dropout if cfg.sv_dropout is not None else cfg.token_dropout
            ae_on = x.ae_on[b] if x.ae is not None else None
            sv_on = _token_dropout(x.sv_on[b], p_sv, train_mode) if x.sv is not None else None
            return model.forward_batch(
                x.s[b], x.t[b], GROUP[b], POS[b],
                x.ae[b] if x.ae is not None else None, ae_on,
                x.sv[b] if x.sv is not None else None, sv_on,
            )
    else:
        model = StationModel(x.s.shape[1] // 2, x.nb.shape[2] // 2, x.t.shape[1] // 2, data.y.shape[1],
                             data.n_tau, int(data.col_estimator.max()) + 1, n_out, cfg,
                             x.ae.shape[1] if x.ae is not None else 0,
                             x.sv.shape[1] if x.sv is not None else 0).to(device)
        if pretrained:
            own = model.encoder.state_dict()
            matched = {k: v for k, v in pretrained["encoder"].items() if k in own and v.shape == own[k].shape}
            missing, _ = model.encoder.load_state_dict(matched, strict=False)
            bad = [k for k in missing if not k.startswith(("ae.", "sv."))]
            if bad:
                raise RuntimeError(f"Pretrained encoder missing backbone keys: {bad}")
        # Pretraining only trains the tabular/neighbour backbone; newly added ae/sv projections use full lr.
        unpretrained = ("encoder.ae.", "encoder.sv.")
        encoder_params = [p for n, p in model.named_parameters()
                          if n.startswith("encoder.") and not n.startswith(unpretrained)]
        other = [p for n, p in model.named_parameters()
                 if not n.startswith("encoder.") or n.startswith(unpretrained)]
        opt = torch.optim.AdamW([{"params": encoder_params, "lr": cfg.encoder_lr if pretrained else cfg.lr},
                                 {"params": other, "lr": cfg.lr}], weight_decay=cfg.weight_decay)

        def forward(b, train_mode):
            z = _encode(model, x, b, cfg, train_mode, with_sv=True)
            z_bias = z if (cfg.single_head or x.sv is None) else _encode(model, x, b, cfg, train_mode, with_sv=False)
            tau, bias = model.heads(z, z_bias, x.t[b], GROUP[b])
            return tau, bias, z

    def loss_of(b, train_mode):
        tau, bias, z = forward(b, train_mode)
        y = Y[b]
        mask = torch.isfinite(y)
        if cfg.single_head or cfg.arch == "spatial":
            pred = tau[:, COL_TAU]
            err = nn.functional.huber_loss(pred, torch.nan_to_num(y), delta=cfg.huber_delta, reduction="none")
            per_row = (err * mask).sum(1) / mask.sum(1).clamp(min=1)
            w = W[b] * (mask.any(1)) * REAL[b]
            total = (per_row * w).sum() / w.sum().clamp(min=1e-9)
            if cfg.metric_weight > 0:
                total = total + cfg.metric_weight * response_alignment_loss(z, y, GROUP[b], REAL[b])
            return total
        pred = bias + tau[:, COL_TAU] * REAL[b].unsqueeze(1)
        var = torch.exp(model.log_var.clamp(min=cfg.min_log_var))[COL_E, COL_O] + SE2[b]
        err = nn.functional.huber_loss(pred, torch.nan_to_num(y), delta=cfg.huber_delta, reduction="none")
        elem = (err / var + 0.5 * torch.log(var)) * mask
        per_row = elem.sum(1) / mask.sum(1).clamp(min=1)
        w = W[b] * (mask.any(1))
        r, f = REAL[b], ~REAL[b]
        total = (per_row * w * r).sum() / (w * r).sum().clamp(min=1e-9)
        if f.any():
            total = total + cfg.fake_weight * (per_row * w * f).sum() / (w * f).sum().clamp(min=1e-9)
        return total

    best, best_state, stale = np.inf, None, 0
    for _ in range(cfg.max_epochs):
        model.train()
        for batch in _group_batches(data.group, fit_rows, cfg.batch_size, rng):
            loss = loss_of(torch.tensor(batch, device=device), True)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            scores = [float(loss_of(torch.tensor(b, device=device), False)) * len(b)
                      for b in _group_batches(data.group, valid, 4096, np.random.default_rng(0))]
        score = sum(scores) / max(valid.sum(), 1)
        if score < best - 1e-4:
            best, stale = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    taus, biases, zs, order = [], [], [], []
    with torch.no_grad():
        for b in _group_batches(data.group, np.ones(len(data.group), bool), 4096, np.random.default_rng(0)):
            tau, bias, z = forward(torch.tensor(b, device=device), False)
            taus.append(tau.cpu().numpy())
            biases.append(bias.cpu().numpy())
            zs.append(z.cpu().numpy())
            order.append(b)
    order = np.concatenate(order)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return {"tau": np.vstack(taus)[inv] * tau_scale + tau_mean, "bias": np.vstack(biases)[inv] * scale,
            "z": np.vstack(zs)[inv]}
