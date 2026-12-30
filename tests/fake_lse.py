"""A stand-in for London Strategic Edge that behaves like it: it counts the minutes it reads, refuses what is too wide, serves the forming bar if one asks for it."""
import httpx
import numpy as np
import pandas as pd

from openterminal import connectors, paper

FRAMES = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1D"}


class FakeLSE:
    def __init__(self, now, first="2016-12-30", listed=None, per_day=12_500_000, plan="free", always=False, latency=0, seed=1):
        self.now, self.first, self.listed = pd.Timestamp(now, tz="UTC"), first, listed or first
        self.per_day, self.plan, self.latency, self.used, self.day = per_day, plan, latency, 0, None
        self.exports, self.calls, self.refuse, self.holes, self.scale, self.queued = [], [], [], [], 1.0, False
        t = pd.date_range(pd.Timestamp(self.listed, tz="UTC"), self.now + pd.Timedelta(days=12), freq="min")
        ny = t.tz_convert("America/New_York")
        if not always:
            t = t[~((ny.day_of_week == 5) | ((ny.day_of_week == 4) & (ny.hour >= 17)) | ((ny.day_of_week == 6) & (ny.hour < 17)))]
        r = np.random.default_rng(seed)
        c = 1.1 * np.exp(np.cumsum(r.normal(0, 1e-4, len(t))))
        o = np.r_[1.1, c[:-1]]
        self.bars = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.00005, "low": np.minimum(o, c) * 0.99995, "close": c, "volume": 1.0}, index=t)

    def no(self, status, code, **head):
        return httpx.Response(status, json={"code": code, "message": code}, headers=head)

    def __call__(self, req):
        p, path = req.url.params, req.url.path
        assert req.headers["X-API-Key"] == "fake" and "fake" not in str(req.url)
        self.calls.append(path)
        if self.day != self.now.date():
            self.day, self.used = self.now.date(), 0
        if path == "/v3/usage":
            return httpx.Response(200, json={"plan": self.plan, "rate": {"per_minute": 60}, "rows": {"used_today": self.used, "per_day": self.per_day},
                                             "data_history": {"first": f"{self.now - pd.DateOffset(years=10):%Y-%m-%d}"}})
        if path == "/v3/pairs":
            return httpx.Response(200, json={"total": 1, "pairs": [{"folder": p.get("market"), "symbol": p["q"], "name": "x", "active": True, "tick_first": self.listed}]})
        if path.startswith("/v3/jobs/"):
            return httpx.Response(200, text=self.kept) if path.endswith("/file") else httpx.Response(200, json={"status": "ready"})
        assert path == "/v3/export"
        if self.refuse:
            return self.refuse.pop(0)
        a, b = pd.Timestamp(p["from"], tz="UTC"), pd.Timestamp(p["to"], tz="UTC")
        assert len(p["from"]) == len(p["to"]) == 19 and a < b
        if a < self.now.normalize() - pd.DateOffset(years=10):
            return self.no(403, "history-limit")
        if (b - a).total_seconds() / 60 > 2_500_000:
            return self.no(413, "export-too-wide")
        m = self.bars[(self.bars.index >= a) & (self.bars.index < min(b, self.now - pd.Timedelta(seconds=self.latency)))]
        for x, y in self.holes:
            m = m[(m.index < pd.Timestamp(x, tz="UTC")) | (m.index >= pd.Timestamp(y, tz="UTC"))]
        if not len(m):
            return self.no(404, "data-unavailable")
        if self.per_day and self.used + len(m) > self.per_day:
            return self.no(429, "rows-exhausted")
        self.used += len(m)
        self.exports.append((p["timeframe"], a, b, len(m)))
        g = m.resample(FRAMES[p["timeframe"]]).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        g[["open", "high", "low", "close"]] *= self.scale
        g.insert(0, "time", g.index.strftime("%Y-%m-%d %H:%M:%S"))
        text = g.assign(trades=3, date=g.index.strftime("%Y-%m-%d")).to_csv(index=False)
        if self.queued:
            self.kept = text
            return httpx.Response(202, json={"job_id": "j"})
        return httpx.Response(200, text=text)

    def plug(self, monkeypatch):
        """Everything reads the clock of this server, and no request leaves the computer."""
        real = httpx.Client
        monkeypatch.setattr(httpx, "Client", lambda **kw: real(**{**kw, "verify": False, "transport": httpx.MockTransport(self)}))
        monkeypatch.setenv("LSE_API_KEY", "fake")
        for m in (connectors, paper):
            monkeypatch.setattr(m, "_now", lambda: self.now)
        monkeypatch.setattr(connectors.time, "sleep", lambda s: setattr(self, "slept", getattr(self, "slept", 0) + s))
        for kept in (connectors._lse_usage, connectors._lse_first, connectors._lse_last, paper._asked, paper.errors):
            kept.clear()
        return self
