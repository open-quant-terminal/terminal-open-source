//! The heavy part of loading prices. Everything here has a twin in Python: the terminal works without this library, only slower.
mod bars;
mod text;

use bars::{Bars, View};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};
use rayon::prelude::*;
use std::fmt::Write;
use std::io::Read;

/// time, open, high, low, close, volume: eight bytes a value, read by numpy without another copy.
type Columns<'py> = [Bound<'py, PyByteArray>; 6];

fn give<'py>(py: Python<'py>, b: &Bars) -> Columns<'py> {
    fn raw<'py, T>(py: Python<'py>, v: &[T]) -> Bound<'py, PyByteArray> {
        // SAFETY: i64 and f64 have no padding, any byte is readable.
        PyByteArray::new(py, unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) })
    }
    [raw(py, &b.t), raw(py, &b.o), raw(py, &b.h), raw(py, &b.l), raw(py, &b.c), raw(py, &b.v)]
}

/// Six numpy columns, kept alive while they are read.
struct Taken {
    t: PyBuffer<i64>,
    x: [PyBuffer<f64>; 5],
}

type Arrays = (PyBuffer<i64>, PyBuffer<f64>, PyBuffer<f64>, PyBuffer<f64>, PyBuffer<f64>, PyBuffer<f64>);

impl Taken {
    fn new(a: Arrays) -> PyResult<Self> {
        let me = Taken { t: a.0, x: [a.1, a.2, a.3, a.4, a.5] };
        let n = me.t.item_count();
        if !me.t.is_c_contiguous() || me.x.iter().any(|b| b.item_count() != n || !b.is_c_contiguous()) {
            return Err(PyValueError::new_err("columns must be contiguous and of the same length"));
        }
        Ok(me)
    }

    fn view(&self) -> View<'_> {
        fn slice<T: pyo3::buffer::Element>(b: &PyBuffer<T>) -> &[T] {
            if b.item_count() == 0 {
                return &[];
            }
            // SAFETY: contiguous (checked above) and held by the buffer. The Python side never writes in a column it has handed over.
            unsafe { std::slice::from_raw_parts(b.buf_ptr().cast::<T>(), b.item_count()) }
        }
        let [o, h, l, c, v] = &self.x;
        View { t: slice(&self.t), o: slice(o), h: slice(h), l: slice(l), c: slice(c), v: slice(v) }
    }
}

/// One Dukascopy file: seconds since its start, open, close, low, high, volume, big-endian. The flat minutes without a quote are left out.
fn bi5(raw: &[u8], start: i64, point: f64) -> Option<Bars> {
    if raw.is_empty() {
        return Some(Bars::default());
    }
    let mut all = Vec::with_capacity(1440 * 24);
    lzma_rust2::LzmaReader::new_mem_limit(raw, 1 << 20, None).ok()?.take(1 << 28).read_to_end(&mut all).ok()?;
    if all.len() % 24 != 0 {
        return None;
    }
    let mut out = Bars::with_capacity(all.len() / 24);
    for r in all.chunks_exact(24) {
        let word = |k: usize| [r[4 * k], r[4 * k + 1], r[4 * k + 2], r[4 * k + 3]];
        let (price, v) = (|k: usize| i32::from_be_bytes(word(k)) as f64 / point, f32::from_be_bytes(word(5)));
        if v > 0.0 {
            out.push(i32::from_be_bytes(word(0)) as i64 + start, price(1), price(4), price(3), price(2), v as f64);
        }
    }
    Some(out)
}

fn unzip(raw: &[u8]) -> Option<Bars> {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(raw)).ok()?;
    let mut all = Vec::new();
    z.by_index(0).ok()?.take(1 << 30).read_to_end(&mut all).ok()?;
    text::candles(&all)
}

/// The bars of all the files one after the other, how many each holds, and -1 for a file this library does not understand: Python then reads it.
fn many(found: Vec<Option<Bars>>) -> (Bars, Vec<i64>) {
    let sizes = found.iter().map(|f| f.as_ref().map_or(-1, |b| b.t.len() as i64)).collect();
    (Bars::glue(found.into_iter().flatten().collect()), sizes)
}

#[pyfunction]
fn read_bi5<'py>(py: Python<'py>, files: Vec<Bound<'py, PyBytes>>, starts: Vec<i64>, point: f64) -> PyResult<(Columns<'py>, Vec<i64>)> {
    if files.len() != starts.len() {
        return Err(PyValueError::new_err("one start for each file"));
    }
    let raws: Vec<&[u8]> = files.iter().map(|f| f.as_bytes()).collect();
    let (all, sizes) = py.detach(|| many(raws.par_iter().zip(&starts).map(|(r, &s)| bi5(r, s, point)).collect()));
    Ok((give(py, &all), sizes))
}

#[pyfunction]
fn read_zips<'py>(py: Python<'py>, files: Vec<Bound<'py, PyBytes>>) -> (Columns<'py>, Vec<i64>) {
    let raws: Vec<&[u8]> = files.iter().map(|f| f.as_bytes()).collect();
    let (all, sizes) = py.detach(|| many(raws.par_iter().map(|r| unzip(r)).collect()));
    (give(py, &all), sizes)
}

#[pyfunction]
fn read_csv<'py>(py: Python<'py>, raw: Bound<'py, PyBytes>) -> Option<Columns<'py>> {
    let bytes = raw.as_bytes();
    py.detach(|| text::parse(bytes)).map(|b| give(py, &b))
}

#[pyfunction]
fn normalize(py: Python<'_>, columns: Arrays) -> PyResult<Option<Columns<'_>>> {
    let x = Taken::new(columns)?;
    Ok(py.detach(|| bars::normalize(x.view())).map(|b| give(py, &b)))
}

/// usual step, gaps, longest step, flat bars, spikes, bars without volume
#[pyfunction]
fn quality(py: Python<'_>, columns: Arrays) -> PyResult<(f64, usize, f64, usize, usize, usize)> {
    let x = Taken::new(columns)?;
    if x.t.item_count() == 0 {
        return Err(PyValueError::new_err("no bar"));
    }
    let q = py.detach(|| bars::quality(x.view()));
    Ok((q.usual, q.gaps, q.longest, q.flat, q.spikes, q.silent))
}

/// The columns written for the chart: `"time":[...],"open":[...],...`, times in seconds. None if a value has no place in JSON.
#[pyfunction]
fn json(py: Python<'_>, columns: Arrays) -> PyResult<Option<Bound<'_, PyBytes>>> {
    let x = Taken::new(columns)?;
    let text = py.detach(|| {
        let v = x.view();
        let floats = [("open", v.o), ("high", v.h), ("low", v.l), ("close", v.c), ("volume", v.v)];
        if floats.iter().any(|(_, c)| c.iter().any(|f| !f.is_finite())) {
            return None;
        }
        let mut parts: Vec<String> = floats
            .par_iter()
            .map(|(name, c)| {
                let mut s = String::with_capacity(c.len() * 20 + 16);
                let _ = write!(s, "\"{name}\":[");
                for (i, f) in c.iter().enumerate() {
                    let _ = write!(s, "{}{f:?}", if i > 0 { "," } else { "" });
                }
                s.push(']');
                s
            })
            .collect();
        let mut time = String::with_capacity(v.t.len() * 11 + 16);
        time.push_str("\"time\":[");
        for (i, t) in v.t.iter().enumerate() {
            let _ = write!(time, "{}{}", if i > 0 { "," } else { "" }, t.div_euclid(1_000_000_000));
        }
        time.push(']');
        parts.insert(0, time);
        Some(parts.join(","))
    });
    Ok(text.map(|t| PyBytes::new(py, t.as_bytes())))
}

#[pymodule]
fn openterminal_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    for f in [
        wrap_pyfunction!(read_bi5, m)?,
        wrap_pyfunction!(read_zips, m)?,
        wrap_pyfunction!(read_csv, m)?,
        wrap_pyfunction!(normalize, m)?,
        wrap_pyfunction!(quality, m)?,
        wrap_pyfunction!(json, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
