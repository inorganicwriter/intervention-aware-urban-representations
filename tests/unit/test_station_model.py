import numpy as np
import pytest

torch = pytest.importorskip("torch")

from urban_intervention.representation.station_model import (  # noqa: E402
    PretrainData,
    StationConfig,
    StationData,
    _group_batches,
    fit_station_model,
    pretrain_encoder,
    pretrain_masked_encoder,
    response_alignment_loss,
    summarize_neighbours,
)

SMALL = dict(d_model=16, n_heads=2, n_layers=1, z_dim=8, batch_size=64, patience=10, lr=3e-3)


def _data(seed=0, n_stations=60, cells_per_station=3, n_fakes=150):
    """Real cells: y = tau(x1) + bias(x0); pseudo-treated cells: y = bias(x0)."""
    rng = np.random.default_rng(seed)
    n_real = n_stations * cells_per_station
    n = n_real + n_fakes
    s = rng.normal(size=(n, 4)).astype(np.float32)
    real = np.arange(n) < n_real
    bias, tau = 1.0 * s[:, 0], 1.0 * s[:, 1]
    y = np.stack([bias + tau * real, bias + 0.5 + tau * real], 1) + 0.1 * rng.normal(size=(n, 2))
    sv = rng.normal(size=(n, 5)).astype(np.float32)
    sv[~real] = np.nan  # pseudo-treated cells have no street view
    group = np.r_[np.repeat(np.arange(n_stations), cells_per_station), n_stations + np.arange(n_fakes)]
    data = StationData(
        s=s, nb=rng.normal(size=(n, 8, 3)).astype(np.float32), t=rng.normal(size=(n, 2)).astype(np.float32),
        y=y.astype(np.float32), se=np.full((n, 2), np.nan, np.float32), group=group,
        w=np.ones(n, np.float32), city=np.array([f"c{g % 8}" for g in group]),
        col_estimator=np.array([0, 1]), col_outcome=np.array([0, 0]), col_tau=np.array([0, 0]), n_tau=1,
        sv=sv)
    return data, real, bias, tau


def test_group_batches_keep_stations_whole():
    group = np.repeat(np.arange(50), 3)
    batches = _group_batches(group, np.ones(150, bool), 20, np.random.default_rng(0))
    assert sorted(np.concatenate(batches)) == list(range(150))
    for b in batches:
        assert all((group[b] == g).sum() == 3 for g in np.unique(group[b]))


def test_joint_fit_separates_response_from_bias():
    data, real, bias, tau = _data()
    cfg = StationConfig(**SMALL, max_epochs=60)
    out = fit_station_model(data, np.ones(len(real), bool), real, 0, cfg, device="cpu")
    assert out["tau"].shape == (len(real), 1) and out["bias"].shape == (len(real), 2)
    assert out["z"].shape == (len(real), cfg.z_dim) and np.isfinite(out["z"]).all()
    assert np.corrcoef(out["tau"][:, 0], tau)[0, 1] > 0.8
    assert np.corrcoef(out["bias"][:, 0], bias)[0, 1] > 0.8
    assert abs(np.corrcoef(out["tau"][:, 0], bias)[0, 1]) < 0.4  # bias does not leak into tau


def test_pretrained_encoder_loads_into_fine_tuning():
    data, real, _, _ = _data(n_stations=20, n_fakes=40)
    rng = np.random.default_rng(1)
    pre = PretrainData(s=rng.normal(size=(300, 4)).astype(np.float32),
                       nb=rng.normal(size=(300, 8, 3)).astype(np.float32),
                       d=rng.normal(size=(300, 1)).astype(np.float32), city=np.array(["p"] * 300))
    cfg = StationConfig(**SMALL, max_epochs=2, pretrain_epochs=1, pretrain_batch=128, ensemble=2)
    pretrained = pretrain_encoder(data, pre, np.ones(300, bool), 0, cfg, device="cpu")
    assert np.isfinite(pretrained["final_loss"])
    out = fit_station_model(data, np.ones(len(real), bool), real, 0, cfg, pretrained, device="cpu")
    assert np.isfinite(out["tau"]).all() and np.isfinite(out["bias"]).all()


def test_masked_pretrain_encoder_loads_into_fine_tuning():
    data, real, _, _ = _data(n_stations=20, n_fakes=40)
    rng = np.random.default_rng(2)
    pre = PretrainData(s=rng.normal(size=(200, 4)).astype(np.float32),
                       nb=rng.normal(size=(200, 8, 3)).astype(np.float32),
                       d=rng.normal(size=(200, 1)).astype(np.float32), city=np.array(["p"] * 200))
    cfg = StationConfig(**SMALL, max_epochs=2, pretrain_epochs=1, pretrain_batch=64, pretrain_mode="masked")
    pretrained = pretrain_masked_encoder(data, pre, np.ones(200, bool), np.ones(len(real), bool), 0, cfg, device="cpu")
    assert np.isfinite(pretrained["final_loss"])
    out = fit_station_model(data, np.ones(len(real), bool), real, 0, cfg, pretrained, device="cpu")
    assert np.isfinite(out["tau"]).all() and np.isfinite(out["bias"]).all()


def test_summarize_neighbours_uses_only_finite_values():
    nb = np.full((2, 8, 2), np.nan, dtype=np.float32)
    nb[0, 0, :] = [2.0, 4.0]
    nb[0, 1, :] = [4.0, 8.0]  # 2 valid neighbours -> mean [3, 6], std [1, 2]
    nb[1, 0, :] = [5.0, 7.0]  # 1 valid neighbour -> mean [5, 7], std NaN
    out = summarize_neighbours(nb)
    assert out.shape == (2, 1, 4)
    assert np.allclose(out[0, 0, :2], [3.0, 6.0])
    assert np.allclose(out[0, 0, 2:], [1.0, 2.0])
    assert np.allclose(out[1, 0, :2], [5.0, 7.0])
    assert np.isnan(out[1, 0, 2:]).all()


def test_compact_mode_with_masked_pretrain_and_single_head():
    data, real, _, _ = _data(n_stations=20, n_fakes=40)
    rng = np.random.default_rng(3)
    pre = PretrainData(s=rng.normal(size=(200, 4)).astype(np.float32),
                       nb=rng.normal(size=(200, 8, 3)).astype(np.float32),
                       d=rng.normal(size=(200, 1)).astype(np.float32), city=np.array(["p"] * 200))
    cfg = StationConfig(
        **SMALL, max_epochs=2, pretrain_epochs=1, pretrain_batch=64,
        pretrain_mode="masked", nb_mode="summary", residual_own=True,
        gated_context=True, single_head=True, fake_weight=0.0, sv_dropout=0.2,
    )
    pretrained = pretrain_masked_encoder(
        data, pre, np.ones(200, bool), np.ones(len(real), bool), 0, cfg,
        device="cpu", nbr_s_cols=(0, 1),
    )
    assert np.isfinite(pretrained["final_loss"])
    out = fit_station_model(data, real, real, 0, cfg, pretrained, device="cpu")
    assert np.isfinite(out["tau"]).all() and np.isfinite(out["z"]).all()
    assert np.allclose(out["bias"], 0.0)


def test_spatial_station_model_and_response_alignment_loss():
    rng = np.random.default_rng(7)
    n_stations, per_st, n_fakes = 20, 4, 30
    n_real = n_stations * per_st
    n = n_real + n_fakes
    s = rng.normal(size=(n, 6)).astype(np.float32)
    y = rng.normal(size=(n, 3)).astype(np.float32)
    real = np.arange(n) < n_real
    group = np.r_[np.repeat(np.arange(n_stations), per_st), n_stations + np.arange(n_fakes)]
    pos = np.r_[np.tile([4, 1, 3, 5], n_stations), np.full(n_fakes, 4)]
    sv = rng.normal(size=(n, 8)).astype(np.float32)
    sv[~real] = np.nan
    data = StationData(
        s=s, nb=np.zeros((n, 8, 2), np.float32), t=rng.normal(size=(n, 3)).astype(np.float32),
        y=y, se=np.full_like(y, np.nan), group=group, w=np.ones(n, np.float32),
        city=np.array([f"c{g % 6}" for g in group]),
        col_estimator=np.zeros(3, int), col_outcome=np.arange(3), col_tau=np.arange(3), n_tau=3,
        ae=rng.normal(size=(n, 4)).astype(np.float32), sv=sv, pos=pos,
    )
    loss_val = response_alignment_loss(
        torch.tensor(rng.normal(size=(20, 8)), dtype=torch.float32),
        torch.tensor(y[:20]), torch.tensor(group[:20]), torch.ones(20, dtype=torch.bool),
    )
    assert torch.isfinite(loss_val) and float(loss_val) > 0.0
    cfg = StationConfig(
        arch="spatial", spatial_hidden=32, n_heads=2, z_dim=8,
        batch_size=32, max_epochs=3, patience=5, lr=3e-3,
        single_head=True, fake_weight=0.0, metric_weight=0.2, sv_dropout=0.2,
    )
    out_real = fit_station_model(data, real, real, 0, cfg, device="cpu")
    assert out_real["tau"].shape == (n, 3) and out_real["z"].shape == (n, 8)
    assert np.isfinite(out_real["tau"]).all() and np.isfinite(out_real["z"]).all()
    assert np.allclose(out_real["bias"], 0.0)
    # Placebo arm (isolated cells, sv=None) must also produce finite predictions.
    from dataclasses import replace
    out_fake = fit_station_model(replace(data, sv=None), ~real, ~real, 0, cfg, device="cpu")
    assert np.isfinite(out_fake["tau"]).all() and np.isfinite(out_fake["z"]).all()
