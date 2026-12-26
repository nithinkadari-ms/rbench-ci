use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct Row { pub id: u64, pub file: u64, pub base: u64, pub text: String }
#[derive(Clone)]
pub struct Query { pub id: u64, pub text: String, pub bases: Vec<u64> }

pub fn rows(path: &str) -> impl Iterator<Item = Row> {
    BufReader::new(std::fs::File::open(path).unwrap()).lines().map(|l| {
        let x: Value = serde_json::from_str(&l.unwrap()).unwrap();
        Row { id: x["id"].as_u64().unwrap(), file: x["file"].as_u64().unwrap(), base: x["base"].as_u64().unwrap(), text: x["text"].as_str().unwrap().to_string() }
    })
}
pub fn queries(data: &str) -> Vec<Query> {
    BufReader::new(std::fs::File::open(format!("{data}/queries.jsonl")).unwrap()).lines().map(|l| {
        let x: Value = serde_json::from_str(&l.unwrap()).unwrap();
        Query { id: x["id"].as_u64().unwrap(), text: x["text"].as_str().unwrap().to_string(), bases: x["bases"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap()).collect() }
    }).collect()
}
#[cfg(target_os = "linux")]
pub fn mem() -> Value {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let g = |k: &str| s.lines().find(|l| l.starts_with(k)).map(|l| l.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() / 1024).unwrap_or(0);
    json!({"rss_mb": g("VmRSS"), "anon_mb": g("RssAnon"), "file_mb": g("RssFile"), "peak_mb": g("VmHWM"), "virtual_mb": g("VmSize")})
}
#[cfg(not(target_os = "linux"))]
pub fn mem() -> Value {
    let c = format!("$p=Get-Process -Id {}; \"$([int]($p.WorkingSet64/1MB)) $([int]($p.PrivateMemorySize64/1MB)) $([int]($p.PeakWorkingSet64/1MB))\"", std::process::id());
    let o = std::process::Command::new("powershell").args(["-NoProfile", "-Command", &c]).output().unwrap();
    let v: Vec<u64> = String::from_utf8_lossy(&o.stdout).split_whitespace().filter_map(|x| x.parse().ok()).collect();
    json!({"working_set_mb": v.first(), "private_commit_mb": v.get(1), "peak_working_set_mb": v.get(2)})
}
pub fn disk(p: &Path) -> u64 {
    std::fs::read_dir(p).map(|d| d.flatten().map(|e| { let m = e.metadata().unwrap(); if m.is_dir() { disk(&e.path()) } else { m.len() } }).sum()).unwrap_or(0)
}
pub fn disk_blocks(p: &Path) -> u64 {
    #[cfg(unix)]
    { use std::os::unix::fs::MetadataExt;
      std::fs::read_dir(p).map(|d| d.flatten().map(|e| { let m = e.metadata().unwrap(); if m.is_dir() { disk_blocks(&e.path()) } else { m.blocks() * 512 } }).sum()).unwrap_or(0) }
    #[cfg(not(unix))]
    { disk(p) }
}
pub fn files_with(p: &Path, needle: &[u8]) -> usize {
    let mut n = 0;
    if let Ok(d) = std::fs::read_dir(p) { for e in d.flatten() {
        if e.path().is_dir() { n += files_with(&e.path(), needle) }
        else if let Ok(b) = std::fs::read(e.path()) { if b.windows(needle.len()).any(|w| w == needle) { n += 1; } }
    } }
    n
}
pub fn pct(ms: &[f64]) -> (f64, f64, f64) {
    let mut m = ms.to_vec(); m.sort_by(|a, b| a.total_cmp(b)); let at = |p: f64| m[((m.len() as f64 * p) as usize).min(m.len() - 1)];
    (at(0.5), at(0.95), at(0.99))
}
fn r(x: f64) -> f64 { (x * 1000.0).round() / 1000.0 }

pub type SearchFn = Arc<dyn Fn(&str, Option<&[u64]>) -> Vec<u64> + Send + Sync>;

pub fn load(f: &SearchFn, qs: &[Query], based: bool, callers: usize) -> (Vec<f64>, f64, BTreeMap<String, Vec<u64>>) {
    let next = AtomicUsize::new(0); let out = Mutex::new((Vec::new(), BTreeMap::new())); let t = Instant::now();
    std::thread::scope(|s| for _ in 0..callers { s.spawn(|| loop {
        let k = next.fetch_add(1, SeqCst); if k >= qs.len() { break; }
        let q = &qs[k]; let t = Instant::now(); let ids = f(&q.text, based.then_some(&q.bases[..])); let ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut o = out.lock().unwrap(); o.0.push(ms); o.1.insert(q.id.to_string(), ids);
    }); });
    let secs = t.elapsed().as_secs_f64(); let o = out.into_inner().unwrap(); (o.0, qs.len() as f64 / secs, o.1)
}
pub fn bench(f: &SearchFn, qs: &[Query], answers: &str) -> Value {
    let mut res = serde_json::Map::new(); let mut ans = serde_json::Map::new();
    for (name, based) in [("all", false), ("based", true)] {
        load(f, &qs[..50], based, 1);
        for callers in [1, 8, 25] {
            let mut runs = Vec::new(); let mut last = BTreeMap::new();
            for _ in 0..3 { let (ms, qps, a) = load(f, qs, based, callers); let p = pct(&ms); runs.push((p.0, p.1, p.2, qps)); last = a; }
            runs.sort_by(|a, b| a.0.total_cmp(&b.0)); let m = runs[1];
            res.insert(format!("{name}_{callers}"), json!({"p50": r(m.0), "p95": r(m.1), "p99": r(m.2), "qps": r(m.3), "p50_spread": [r(runs[0].0), r(runs[2].0)]}));
            ans.insert(name.to_string(), json!(last));
        }
    }
    std::fs::write(answers, Value::Object(ans).to_string()).unwrap();
    res.insert("memory_after_search".into(), mem()); Value::Object(res)
}
pub fn cold(f: &SearchFn, qs: &[Query]) -> Value {
    let (ms, _, _) = load(f, &qs[..50], false, 1); let p = pct(&ms); json!({"first50_p50": r(p.0), "first50_p95": r(p.1), "memory": mem()})
}
/// Runs `work` while 8 callers search; latency of the 3 s before, during and the 3 s after it.
pub fn under_load(f: &SearchFn, qs: &[Query], work: impl FnOnce() -> Value) -> Value {
    let stop = AtomicBool::new(false); let phase = AtomicUsize::new(0); let lat = Mutex::new(vec![Vec::new(), Vec::new(), Vec::new()]); let mut out = Value::Null;
    std::thread::scope(|s| {
        for c in 0..8 { let (stop, phase, lat) = (&stop, &phase, &lat); s.spawn(move || { let mut k = c * 60; while !stop.load(SeqCst) {
            let q = &qs[k % qs.len()]; k += 1; let p = phase.load(SeqCst); let t = Instant::now(); f(&q.text, None); let ms = t.elapsed().as_secs_f64() * 1000.0; lat.lock().unwrap()[p].push(ms);
        } }); }
        std::thread::sleep(Duration::from_secs(3)); phase.store(1, SeqCst); out = work(); phase.store(2, SeqCst); std::thread::sleep(Duration::from_secs(3)); stop.store(true, SeqCst);
    });
    let l = lat.into_inner().unwrap();
    let p = |v: &Vec<f64>| if v.is_empty() { Value::Null } else { let x = pct(v); json!({"n": v.len(), "p50": r(x.0), "p95": r(x.1), "max": r(v.iter().cloned().fold(0.0, f64::max))}) };
    json!({"work": out, "before": p(&l[0]), "during": p(&l[1]), "after": p(&l[2])})
}
pub fn emit(name: &str, v: Value) { println!("RESULT {name} {v}"); std::io::stdout().flush().unwrap(); }
pub fn secs(t: Instant) -> f64 { r(t.elapsed().as_secs_f64()) }
pub fn canary() -> &'static str { "zqxwvkjcanaryplainwordthatmustvanishfromdisk0918273645" }
