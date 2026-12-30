import numpy as np
import pandas as pd

from openterminal.indicators import zscore


def test_no_value_when_the_price_does_not_move():
    c = np.r_[np.random.default_rng(1).normal(100, 1, 60), np.full(60, 101.37), 101.4, np.full(30, 0.1)]
    z, = zscore(pd.DataFrame({"close": c}), 20)
    flat = np.array([i >= 19 and np.ptp(c[i - 19:i + 1]) == 0 for i in range(len(c))])
    assert flat.sum() > 40 and np.isnan(z[flat]).all()
    seen = ~flat & (np.arange(len(c)) >= 19)
    want = np.array([(c[i] - c[i - 19:i + 1].mean()) / c[i - 19:i + 1].std(ddof=1) for i in np.flatnonzero(seen)])
    wide = np.array([np.ptp(c[i - 19:i + 1]) > .01 for i in np.flatnonzero(seen)])
    assert np.allclose(z[seen][wide], want[wide], atol=1e-6) or np.allclose(z[seen][wide], want[wide] * np.sqrt(20 / 19), atol=1e-6)
