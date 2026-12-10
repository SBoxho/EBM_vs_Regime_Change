"""Symbol-generic perm-surrogate jobs (Tier 1 arm B): same keys as the BTC slice, ETH windows, ETH seed."""

import numpy as np
import pandas as pd
import pytest

from ebmregime import panel as P
from ebmregime import surfloor as S
from ebmregime import surfloor_ext as E
from ebmregime import surfloor_perm as Q
from ebmregime import surfloor_tier1 as T
from ebmregime.config import load_config


def _have_panel(sym):
    return P.panel_path(sym).exists()


needs_btc = pytest.mark.skipif(not _have_panel("BTCUSDT"), reason="BTC panel not built")
needs_eth = pytest.mark.skipif(not _have_panel("ETHUSDT"), reason="ETH panel not built")


def test_datasets_range():
    assert T.datasets(0, 3) == ["surrogate:0", "surrogate:1", "surrogate:2"]
    assert T.datasets(5, 5) == []
    with pytest.raises(ValueError):
        T.datasets(3, 2)


def test_btc_jobs_equal_slice_jobs():
    pr = load_config("prereg")
    a = T.seed_jobs("BTCUSDT", S.datasets(20), S.TARGETS, pr)
    assert a == S.seed_jobs(S.datasets(20), S.TARGETS, pr)
    assert T.perm_jobs("BTCUSDT", "vol", 20, 120, pr) == E.ext_jobs(20, 120, pr)


@needs_btc
def test_btc_keys_equal_slice_keys():
    """(a) Same cache keys as surfloor.seed_jobs and surfloor_ext.ext_jobs under the perm key."""
    pr = load_config("prereg")
    new = T.jobs_for([("BTCUSDT", "dir", 0, 2), ("BTCUSDT", "vol", 20, 22)], pr)
    old = S.seed_jobs(S.datasets(2), ["dir"], pr) + E.ext_jobs(20, 22, pr)
    assert [Q.key_fn(j) for j in new] == [Q.key_fn(j) for j in old]


@needs_btc
@pytest.mark.skipif(not Q.CACHE.exists(), reason="perm fit cache absent")
def test_btc_vol_0_119_and_dir_0_19_all_cached():
    """(b) Cache dry-run: BTC vol surrogates 0-119 and dir 0-19 are all cached (D-71 reuse)."""
    p = T.plan(T.jobs_for([("BTCUSDT", "vol", 0, 120), ("BTCUSDT", "dir", 0, 20)]))
    assert p["groups"]["BTCUSDT vol"] == {"jobs": 120 * 83 * 5, "cached": 120 * 83 * 5}
    assert p["groups"]["BTCUSDT dir"] == {"jobs": 20 * 83 * 5, "cached": 20 * 83 * 5}
    assert p["n_todo"] == 0 and not p["missing"]


def test_eth_jobs_have_eth_window_count():
    """(c) ETH: 83 cut-offs from prereg.windows, 5 seed-only fits each, ETH seeds."""
    pr = load_config("prereg")
    jobs = T.perm_jobs("ETHUSDT", "vol", 0, 2, pr)
    taus = sorted({j.tau for j in jobs})
    assert len(taus) == 83 and taus[0] == "2019-12-01" and taus[-1] == "2026-10-01"
    assert len(jobs) == 2 * 83 * 5
    assert {j.symbol for j in jobs} == {"ETHUSDT"} and {j.protocol for j in jobs} == {"seed"}
    btc = T.perm_jobs("BTCUSDT", "vol", 0, 2, pr)
    assert {j.seed for j in jobs}.isdisjoint({j.seed for j in btc})
    sol = T.perm_jobs("SOLUSDT", "vol", 0, 1, pr)
    assert len({j.tau for j in sol}) == 56


def test_overlapping_specs_rejected():
    with pytest.raises(ValueError):
        T.jobs_for([("ETHUSDT", "vol", 0, 3), ("ETHUSDT", "vol", 2, 4)])


@needs_eth
def test_eth_perm_panel_reproducible_from_seed():
    """(d) The ETH perm panel is a function of its seed: rebuilt from scratch it is identical,
    every source row appears once, and another index gives another panel."""
    from ebmregime.stability.surrogate import surrogate_bounds

    pr = load_config("prereg")
    start, end = surrogate_bounds("ETHUSDT", pr)
    mb = float(pr["surrogates"]["mean_block_hours"])
    seed = Q.perm_seed("ETHUSDT", 0, pr)
    assert seed != Q.perm_seed("BTCUSDT", 0, pr)
    a = Q.make_perm_surrogate(P.load_panel("ETHUSDT"), start, end, mb, seed)
    b = Q.make_perm_surrogate(P.load_panel("ETHUSDT").copy(), start, end, mb, seed)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, Q.perm_panel("ETHUSDT", 0))
    real = P.load_panel("ETHUSDT").loc[start:end - pd.Timedelta(hours=1)]
    assert a.index.equals(real.index)
    np.testing.assert_array_equal(np.sort(a["ret_1h"].to_numpy()), np.sort(real["ret_1h"].to_numpy()))
    c = Q.make_perm_surrogate(P.load_panel("ETHUSDT"), start, end, mb, Q.perm_seed("ETHUSDT", 1, pr))
    assert not np.array_equal(a["ret_1h"].to_numpy(), c["ret_1h"].to_numpy(), equal_nan=True)
