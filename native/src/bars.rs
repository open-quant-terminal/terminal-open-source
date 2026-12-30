//! Series of bars held as six columns. Times are nanoseconds in UTC, or the unit the caller says.
use rayon::prelude::*;

#[derive(Default, Clone)]
pub struct Bars {
    pub t: Vec<i64>,
    pub o: Vec<f64>,
    pub h: Vec<f64>,
    pub l: Vec<f64>,
    pub c: Vec<f64>,
    pub v: Vec<f64>,
}

#[derive(Clone, Copy)]
pub struct View<'a> {
    pub t: &'a [i64],
    pub o: &'a [f64],
    pub h: &'a [f64],
    pub l: &'a [f64],
    pub c: &'a [f64],
    pub v: &'a [f64],
}

impl Bars {
    pub fn with_capacity(n: usize) -> Self {
        let f = || Vec::with_capacity(n);
        Bars { t: Vec::with_capacity(n), o: f(), h: f(), l: f(), c: f(), v: f() }
    }

    pub fn push(&mut self, t: i64, o: f64, h: f64, l: f64, c: f64, v: f64) {
        self.t.push(t);
        self.o.push(o);
        self.h.push(h);
        self.l.push(l);
        self.c.push(c);
        self.v.push(v);
    }

    pub fn view(&self) -> View<'_> {
        View { t: &self.t, o: &self.o, h: &self.h, l: &self.l, c: &self.c, v: &self.v }
    }

    /// Glues pieces, in their order.
    pub fn glue(parts: Vec<Bars>) -> Bars {
        if parts.len() == 1 {
            return parts.into_iter().next().unwrap();
        }
        let mut out = Bars::with_capacity(parts.iter().map(|p| p.t.len()).sum());
        for p in &parts {
            out.t.extend_from_slice(&p.t);
            out.o.extend_from_slice(&p.o);
            out.h.extend_from_slice(&p.h);
            out.l.extend_from_slice(&p.l);
            out.c.extend_from_slice(&p.c);
            out.v.extend_from_slice(&p.v);
        }
        out
    }
}

const MISSING: i64 = i64::MIN; // NaT

/// Same rule as data.normalize once the columns are numbers: drops what is not finite, sorts, keeps the last of two bars with the same time,
/// absorbs the rounding dust. None when nothing is left or when a bar is impossible: Python then says why.
pub fn normalize(x: View) -> Option<Bars> {
    let n = x.t.len();
    let good = |i: usize| x.t[i] != MISSING && x.o[i].is_finite() && x.h[i].is_finite() && x.l[i].is_finite() && x.c[i].is_finite() && !x.v[i].is_infinite();
    let clean = (0..n).into_par_iter().with_min_len(1 << 14).all(good) && x.t.par_windows(2).with_min_len(1 << 14).all(|w| w[0] < w[1]);
    let bar = |i: usize| -> Option<[f64; 5]> {
        let (o, c) = (x.o[i], x.c[i]);
        let (top, bottom, dust) = (o.max(c), o.min(c), c.abs() * 1e-9);
        let h = if x.h[i] >= top || top - x.h[i] > dust { x.h[i] } else { top };
        let l = if x.l[i] <= bottom || x.l[i] - bottom > dust { x.l[i] } else { bottom };
        let v = if x.v[i].is_nan() { 0.0 } else { x.v[i] };
        (h >= top && l <= bottom && l > 0.0).then_some([o, h, l, c, v])
    };
    let kept: Option<Vec<usize>> = if clean {
        None
    } else {
        let mut at: Vec<usize> = (0..n).filter(|&i| good(i)).collect();
        at.par_sort_by_key(|&i| x.t[i]); // stable
        let last: Vec<usize> = at.iter().enumerate().filter(|(k, &i)| k + 1 == at.len() || x.t[at[k + 1]] != x.t[i]).map(|(_, &i)| i).collect();
        Some(last)
    };
    let m = kept.as_ref().map_or(n, Vec::len);
    if m == 0 {
        return None;
    }
    let size = 1 << 16;
    let parts: Option<Vec<Bars>> = (0..m.div_ceil(size))
        .into_par_iter()
        .map(|k| {
            let (a, b) = (k * size, ((k + 1) * size).min(m));
            let mut out = Bars::with_capacity(b - a);
            for j in a..b {
                let i = kept.as_ref().map_or(j, |v| v[j]);
                let [o, h, l, c, v] = bar(i)?;
                out.push(x.t[i], o, h, l, c, v);
            }
            Some(out)
        })
        .collect();
    parts.map(Bars::glue)
}

fn median(v: &mut [f64]) -> f64 {
    let (n, by) = (v.len(), f64::total_cmp);
    let (low, mid, _) = v.select_nth_unstable_by(n / 2, by);
    if n % 2 == 1 {
        *mid
    } else {
        (low.iter().copied().max_by(by).unwrap() + *mid) / 2.0
    }
}

pub struct Quality {
    pub usual: f64,
    pub gaps: usize,
    pub longest: f64,
    pub flat: usize,
    pub spikes: usize,
    pub silent: usize,
}

const DAY: i64 = 86_400_000_000_000;

/// The counts of data.quality, for a sorted series.
pub fn quality(x: View) -> Quality {
    let day = |t: i64| (t.div_euclid(DAY) + 3).rem_euclid(7); // Monday is 0
    let steps: Vec<f64> = x.t.par_windows(2).with_min_len(1 << 14).map(|w| (w[1] - w[0]) as f64 / 1e9).collect();
    let mut wicks: Vec<f64> = (0..x.t.len()).into_par_iter().with_min_len(1 << 14).map(|i| (x.h[i] - x.l[i]) / x.c[i]).collect();
    let (usual, limit) = rayon::join(|| if steps.is_empty() { 0.0 } else { median(&mut steps.clone()) }, || median(&mut wicks) * 25.0);
    let open_saturday = x.t.par_iter().with_min_len(1 << 14).any(|&t| day(t) == 5);
    let late = |i: usize| {
        let (a, b, s) = (x.t[i], x.t[i + 1], steps[i]);
        if s <= usual * 1.5 {
            return false;
        }
        let saturday = (a.div_euclid(DAY) + (5 - day(a)).rem_euclid(7)) * DAY;
        open_saturday || !(saturday > a && saturday < b && s <= 5.0 * 86400.0)
    };
    Quality {
        usual,
        gaps: if usual != 0.0 { (0..steps.len()).into_par_iter().with_min_len(1 << 14).filter(|&i| late(i)).count() } else { 0 },
        longest: steps.iter().copied().fold(0.0, f64::max),
        flat: x.h.iter().zip(x.l).filter(|(h, l)| h == l).count(),
        spikes: if limit > 0.0 { wicks.par_iter().with_min_len(1 << 14).filter(|&&w| w > limit).count() } else { 0 },
        silent: x.v.iter().filter(|&&v| v == 0.0).count(),
    }
}
