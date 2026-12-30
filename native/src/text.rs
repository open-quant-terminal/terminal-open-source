//! Prices written as text. Only plain files are read here: at the first doubt the answer is None and Python reads the file with its own rules.
use crate::bars::{normalize, Bars};
use rayon::prelude::*;

/// A plain number, rounded to the nearest double like pandas does. Names (nan, inf), spaces and very long numbers are left to Python.
pub fn number(s: &[u8]) -> Option<f64> {
    let body = s.strip_prefix(b"-").unwrap_or(s);
    let (mut digits, mut zero, mut point, mut i) = (0, false, false, 0);
    while i < body.len() {
        match body[i] {
            b'0' if digits == 0 => zero = true, // zeros in front carry nothing
            b'0'..=b'9' => digits += 1,
            b'.' if !point && i > 0 => point = true,
            b'e' | b'E' if digits > 0 || zero => {
                let rest = &body[i + 1..];
                let rest = rest.strip_prefix(b"-").or(rest.strip_prefix(b"+")).unwrap_or(rest);
                if !matches!(rest.len(), 1..=3) || !rest.iter().all(u8::is_ascii_digit) {
                    return None;
                }
                break;
            }
            _ => return None,
        }
        i += 1;
    }
    if (digits == 0 && !zero) || digits > if point { 17 } else { 15 } {
        return None;
    }
    std::str::from_utf8(s).ok()?.parse().ok()
}

fn digits(s: &[u8]) -> Option<i64> {
    (!s.is_empty() && s.len() <= 19 && s.iter().all(u8::is_ascii_digit)).then(|| s.iter().try_fold(0i64, |a, d| a.checked_mul(10)?.checked_add((d - b'0') as i64)))?
}

/// Days since 1970 of YYYY-MM-DD or YYYY.MM.DD.
fn day(s: &[u8]) -> Option<i64> {
    if s.len() != 10 || s[4] != s[7] || !matches!(s[4], b'-' | b'.') {
        return None;
    }
    let (y, m, d) = (digits(&s[..4])?, digits(&s[5..7])?, digits(&s[8..])?);
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let most = [31, 28 + leap as i64, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if !(1700..=2200).contains(&y) || !(1..=12).contains(&m) || d < 1 || d > most[m as usize - 1] {
        return None;
    }
    let y = y - (m <= 2) as i64;
    let (era, yoe) = (y.div_euclid(400), y.rem_euclid(400));
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    Some(era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468)
}

/// Seconds of HH:MM or HH:MM:SS.
fn clock(s: &[u8]) -> Option<i64> {
    if !matches!(s.len(), 5 | 8) || s[2] != b':' || (s.len() == 8 && s[5] != b':') {
        return None;
    }
    let (h, m, x) = (digits(&s[..2])?, digits(&s[3..5])?, if s.len() == 8 { digits(&s[6..])? } else { 0 });
    (h < 24 && m < 60 && x < 60).then_some(h * 3600 + m * 60 + x)
}

/// Seconds since 1970 of a date written like the first one of the file: same length, same separators.
fn stamp(s: &[u8], like: &[u8]) -> Option<i64> {
    if s.len() != like.len() || s.len() < 10 || s[4] != like[4] {
        return None;
    }
    let d = day(&s[..10])? * 86400;
    if s.len() == 10 {
        return Some(d);
    }
    if s[10] != like[10] || !matches!(s[10], b' ' | b'T') {
        return None;
    }
    let mut rest = &s[11..];
    for zone in [&b"Z"[..], b"+00:00"] {
        if like.ends_with(zone) {
            rest = rest.strip_suffix(zone)?;
            break;
        }
    }
    Some(d + clock(rest)?)
}

#[derive(Clone, Copy)]
enum When {
    Number(usize),
    Text(usize),
    Split(usize, usize),
}

struct Plan {
    when: When,
    at: [usize; 5], // open, high, low, close, volume (usize::MAX when the file has none)
    width: usize,
    exact: bool, // a file without title line may have more columns, never fewer
    sep: u8,
}

fn lines(raw: &[u8]) -> impl Iterator<Item = &[u8]> {
    raw.split(|&b| b == b'\n').map(|l| l.strip_suffix(b"\r").unwrap_or(l))
}

/// What data.read_csv and data.normalize understand from the first lines.
fn plan(first: &[u8], second: Option<&[u8]>) -> Option<(Plan, bool)> {
    let count = |c: u8| first.iter().filter(|&&b| b == c).count();
    let sep = [b';', b'\t'].into_iter().fold(b',', |best, c| if count(c) > count(best) { c } else { best });
    let cells: Vec<&[u8]> = first.split(|&b| b == sep).collect();
    let year = first.len() > 5 && first[..4].iter().all(u8::is_ascii_digit) && matches!(first[4], b'.' | b'-' | b'/') && first[5].is_ascii_digit();
    if year {
        let split = cells.len() > 1 && clock(cells[1]).is_some();
        let from = 1 + split as usize;
        if cells.len() < from + 4 {
            return None;
        }
        let when = if split { When::Split(0, 1) } else { When::Text(0) };
        let volume = if cells.len() > from + 4 { from + 4 } else { usize::MAX };
        return Some((Plan { when, at: [from, from + 1, from + 2, from + 3, volume], width: cells.len(), exact: true, sep }, false));
    }
    let names: Vec<String> = cells
        .iter()
        .map(|c| String::from_utf8_lossy(c).trim().trim_matches(['<', '>']).to_lowercase().replace(' ', "_"))
        .collect();
    let find = |n: &str| names.iter().position(|x| x == n);
    if names.iter().enumerate().any(|(i, n)| n.is_empty() || names[..i].contains(n)) {
        return None;
    }
    // One column for each role: two that could play the same one are left to Python.
    let role = |name: &str, others: &[&str]| -> Option<Option<usize>> {
        if let Some(i) = find(name) {
            return Some(Some(i));
        }
        let hits: Vec<usize> = others.iter().filter_map(|o| find(o)).collect();
        (hits.len() < 2).then(|| hits.first().copied())
    };
    let sample: Vec<&[u8]> = second?.split(|&b| b == sep).collect();
    let kind = |i: usize| if sample.get(i).is_some_and(|c| digits(c).is_some()) { When::Number(i) } else { When::Text(i) };
    let when = match (find("date"), find("time"), find("timestamp")) {
        (Some(d), Some(t), None) => {
            if find("datetime").is_some() || find("ts").is_some() {
                return None;
            }
            let cell = sample.get(t)?;
            if cell.len() >= 10 && (day(&cell[..10]).is_some() && cell[4] == b'-' || digits(cell).is_some()) {
                kind(t)
            } else {
                When::Split(d, t)
            }
        }
        (Some(_), Some(_), Some(_)) => return None,
        (Some(d), None, None) => {
            if find("datetime").is_some() || find("ts").is_some() {
                return None;
            }
            kind(d)
        }
        (_, _, Some(t)) => kind(t),
        (None, _, None) => kind(role("timestamp", &["time", "datetime", "ts"])??),
    };
    let at = [
        role("open", &["o"])??,
        role("high", &["h"])??,
        role("low", &["l"])??,
        role("close", &["c"])??,
        role("volume", &["v", "vol", "tick_volume", "tickvol"])?.unwrap_or(usize::MAX),
    ];
    Some((Plan { when, at, width: names.len(), exact: true, sep }, true))
}

fn rows(part: &[u8], p: &Plan, like: &[u8]) -> Option<Bars> {
    let mut out = Bars::with_capacity(part.len() / 40 + 1);
    let mut cells: Vec<&[u8]> = Vec::with_capacity(p.width);
    for line in lines(part) {
        cells.clear();
        cells.extend(line.split(|&b| b == p.sep));
        if p.exact && cells.len() != p.width {
            return None;
        }
        let t = match p.when {
            When::Number(i) if cells[i].len() >= 9 => digits(cells[i])?,
            When::Number(_) => return None,
            When::Text(i) => stamp(cells[i], like)?,
            When::Split(d, t) => {
                if cells[d].len() != 10 || cells[d][4] != like[4] || cells[t].len() != like.len() - 11 {
                    return None;
                }
                day(cells[d])? * 86400 + clock(cells[t])?
            }
        };
        let mut x = [0.0; 5];
        for (k, &i) in p.at.iter().enumerate() {
            if i != usize::MAX {
                x[k] = number(cells[i])?;
            }
        }
        out.push(t, x[0], x[1], x[2], x[3], x[4]);
    }
    Some(out)
}

/// A whole price file, already normalized (times in nanoseconds).
pub fn parse(raw: &[u8]) -> Option<Bars> {
    let raw = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(raw);
    let raw = raw.strip_suffix(b"\n").unwrap_or(raw);
    let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
    if raw.is_empty() || raw[0].is_ascii_whitespace() {
        return None;
    }
    // No quotes, no accents, no control characters, no old Mac line endings.
    let size = 1 << 20;
    let plain = raw.par_chunks(size).all(|c| c.iter().all(|&b| b != b'"' && b < 127 && (b >= 32 || matches!(b, b'\n' | b'\r' | b'\t'))));
    if !plain || raw.iter().enumerate().any(|(i, &b)| b == b'\r' && raw.get(i + 1) != Some(&b'\n')) {
        return None;
    }
    let mut head = lines(raw);
    let first = head.next()?;
    let second = head.next();
    let (p, title) = plan(first, second)?;
    let body = if title { &raw[raw.iter().position(|&b| b == b'\n')? + 1..] } else { raw };
    let sample: Vec<&[u8]> = if title { second? } else { first }.split(|&b| b == p.sep).collect();
    let like: Vec<u8> = match p.when {
        When::Number(i) | When::Text(i) => sample.get(i)?.to_vec(),
        When::Split(d, t) => [sample.get(d)?, &b" "[..], sample.get(t)?].concat(),
    };
    if like.len() < 9 {
        return None;
    }
    let mut cuts = vec![0];
    while body.len() - cuts[cuts.len() - 1] > size {
        let from = cuts[cuts.len() - 1] + size;
        match body[from..].iter().position(|&b| b == b'\n') {
            Some(n) => cuts.push(from + n + 1),
            None => break,
        }
    }
    let ends: Vec<usize> = cuts[1..].iter().map(|c| c - 1).chain([body.len()]).collect();
    let parts: Option<Vec<Bars>> = cuts.par_iter().zip(&ends).map(|(&a, &b)| rows(&body[a..b], &p, &like)).collect();
    let mut all = Bars::glue(parts?);
    let unit = match p.when {
        When::Number(_) => match all.t.iter().max()? {
            m if *m as f64 > 1e17 => 1,
            m if *m as f64 > 1e14 => 1_000,
            m if *m as f64 > 1e11 => 1_000_000,
            _ => 1_000_000_000,
        },
        _ => 1_000_000_000,
    };
    for t in &mut all.t {
        *t = t.checked_mul(unit)?;
    }
    normalize(all.view())
}

/// The candles of one file of the Binance archive: no title, or one that does not start with a digit. Times in milliseconds.
pub fn candles(raw: &[u8]) -> Option<Bars> {
    let mut out = Bars::with_capacity(raw.len() / 100 + 1);
    if raw.iter().any(|&b| b == b'"' || b >= 127) {
        return None;
    }
    for line in lines(raw) {
        let mut cells = line.split(|&b| b == b',');
        let first = cells.next()?;
        if first.is_empty() || !first.iter().all(u8::is_ascii_digit) {
            continue;
        }
        let t = digits(first)?;
        let mut x = [0.0; 5];
        for v in &mut x {
            *v = number(cells.next()?)?;
        }
        out.push(if t < 100_000_000_000_000 { t } else { t / 1000 }, x[0], x[1], x[2], x[3], x[4]);
    }
    Some(out)
}
