use std::collections::HashSet;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

pub use ::anyhow::{Context, Result, anyhow, ensure};
pub use serde_json::{self, Value, json};

pub const DIMS: usize = 1536;
pub const ROWS: usize = 600_000;
pub const PER_FILE: usize = 60;

pub fn rows() -> usize {
    std::env::var("VB_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(ROWS)
}

pub fn say(v: Value) {
    println!("{v}");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("out/results.jsonl") {
        let _ = writeln!(f, "{v}");
    }
}

pub struct Vectors(memmap2::Mmap);

impl Vectors {
    pub fn open(path: &str) -> Result<Self> {
        let f = std::fs::File::open(path).with_context(|| path.to_string())?;
        Ok(Self(unsafe { memmap2::Mmap::map(&f)? }))
    }
    pub fn set(k: usize) -> Result<Self> {
        Self::open(&format!("set{k}/v.f32"))
    }
    pub fn len(&self) -> usize {
        self.0.len() / (DIMS * 4)
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn all(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() / 4) }
    }
    pub fn row(&self, i: usize) -> &[f32] {
        &self.all()[i * DIMS..(i + 1) * DIMS]
    }
}

/// The judged questions of every set, in the order of truth.jsonl.
pub struct Asked {
    pub vectors: Vec<Vec<f32>>,
    pub ids: Vec<String>,
    pub home: Vec<usize>,
    pub judged: Vec<Vec<u32>>,
    pub truth: Vec<Vec<u32>>,
}

/// `sets` 1: the exact best 100 of set 0 alone (truth0.u32, computed here); 5: the given truth over all five.
pub fn asked(sets: usize) -> Result<Asked> {
    let mut out = Asked { vectors: vec![], ids: vec![], home: vec![], judged: vec![], truth: vec![] };
    for k in 0..5 {
        let v = Vectors::open(&format!("give/set{k}/q.f32"))?;
        out.vectors.extend((0..v.len()).map(|i| v.row(i).to_vec()));
    }
    let n = rows();
    for line in std::fs::read_to_string("give/truth.jsonl")?.lines() {
        let x: Value = serde_json::from_str(line)?;
        let id = |p: &Value| (p[0].as_u64().unwrap() as usize * ROWS + p[1].as_u64().unwrap() as usize) as u32;
        out.ids.push(x["id"].as_str().unwrap().to_string());
        out.home.push(x["home"].as_u64().unwrap() as usize);
        out.judged.push(x["judged"].as_array().unwrap().iter().map(id).filter(|p| sets == 5 || (*p as usize) < n).collect());
        out.truth.push(x["best_100"].as_array().unwrap().iter().map(id).collect());
    }
    ensure!(out.ids.len() == out.vectors.len(), "questions and truth differ");
    let own = if sets == 1 { "truth0.u32".to_string() } else { "truth5.u32".to_string() };
    if let Ok(bytes) = std::fs::read(&own) {
        let all: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        ensure!(all.len() == out.ids.len() * 100, "{own} has the wrong size");
        out.truth = all.chunks_exact(100).map(<[u32]>::to_vec).collect();
    } else {
        ensure!(sets == 5, "truth0.u32 is missing");
    }
    Ok(out)
}

pub fn memory() -> Value {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |name: &str| text.lines().find(|l| l.starts_with(name)).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()).unwrap_or(0) / 1024;
    json!({"peak_mb": get("VmHWM:"), "now_mb": get("VmRSS:"), "own_mb": get("RssAnon:"), "files_mb": get("RssFile:")})
}

pub fn reset_peak() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

pub fn disk_mb(path: &str) -> u64 {
    fn size(p: &std::path::Path) -> u64 {
        match std::fs::symlink_metadata(p) {
            Ok(m) if m.is_dir() => std::fs::read_dir(p).map(|d| d.flatten().map(|e| size(&e.path())).sum()).unwrap_or(0),
            Ok(m) => m.len(),
            Err(_) => 0,
        }
    }
    size(std::path::Path::new(path)) / 1_000_000
}

pub fn spread(ms: &mut [f64]) -> Value {
    if ms.is_empty() {
        return json!(null);
    }
    ms.sort_by(f64::total_cmp);
    let at = |p: f64| (ms[((ms.len() - 1) as f64 * p).round() as usize] * 100.0).round() / 100.0;
    json!({"n": ms.len(), "p50": at(0.5), "p95": at(0.95), "max": at(1.0)})
}

pub fn each(n: usize, threads: usize, work: impl Fn(usize) -> Result<()> + Sync) -> Result<()> {
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let hands: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| -> Result<()> {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            return Ok(());
                        }
                        work(i).inspect_err(|_| next.store(n, Ordering::Relaxed))?;
                    }
                })
            })
            .collect();
        hands.into_iter().try_for_each(|h| h.join().map_err(|_| anyhow!("a thread panicked"))?)
    })
}

pub type Search<'a> = dyn Fn(&[f32], usize) -> Result<Vec<u32>> + Sync + 'a;

pub const DEPTHS: [usize; 13] = [100, 150, 200, 250, 300, 400, 500, 700, 1000, 1500, 2000, 3000, 6000];

/// Share of the exact best 100 and judged passages found, at each depth of the returned list. The numbers of the
/// questions that lost a judged passage go to out/lost.jsonl, never to the log.
pub fn score(name: &Value, asked: &Asked, sets: usize, found: &[Vec<u32>]) {
    let longest = found.iter().map(Vec::len).max().unwrap_or(0);
    let depths: Vec<usize> = DEPTHS.iter().copied().filter(|d| *d <= longest.max(100)).collect();
    let mut rows = Vec::new();
    for d in depths {
        let (mut share, mut worst, mut have, mut exact, mut lost_ids) = (0.0, 1.0f64, 0usize, 0usize, Vec::new());
        let (mut under, mut all) = (0usize, 0usize);
        for i in 0..found.len() {
            let got: HashSet<u32> = found[i].iter().take(d).copied().collect();
            let s = asked.truth[i].iter().filter(|p| got.contains(p)).count() as f64 / asked.truth[i].len() as f64;
            share += s;
            worst = worst.min(s);
            under += usize::from(s < 0.9);
            all += usize::from(s == 1.0);
            if sets == 1 && asked.home[i] != 0 {
                continue;
            }
            let mut lost = 0;
            for p in asked.judged[i].iter().filter(|p| asked.truth[i].contains(p)) {
                exact += 1;
                have += usize::from(got.contains(p));
                lost += usize::from(!got.contains(p));
            }
            if lost > 0 {
                lost_ids.push(asked.ids[i].clone());
            }
        }
        rows.push(json!({"depth": d, "share": (share / found.len() as f64 * 1e5).round() / 1e5, "worst": worst, "under_90": under, "complete": all, "judged_exact": exact, "judged_lost": exact - have}));
        if !lost_ids.is_empty() {
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("out/lost.jsonl") {
                let _ = writeln!(f, "{}", json!({"name": name, "sets": sets, "depth": d, "questions": lost_ids}));
            }
        }
    }
    say(json!({"step": "accuracy", "name": name, "sets": sets, "questions": found.len(), "at": rows}));
}

pub fn accuracy(name: &Value, asked: &Asked, sets: usize, k: usize, search: &Search) -> Result<()> {
    let n = std::env::var("VB_ASK").ok().and_then(|v| v.parse().ok()).unwrap_or(asked.ids.len()).min(asked.ids.len());
    let out: Vec<Mutex<Vec<u32>>> = (0..n).map(|_| Mutex::default()).collect();
    let start = Instant::now();
    each(n, 4, |i| {
        *out[i].lock().unwrap() = search(&asked.vectors[i], k)?;
        Ok(())
    })?;
    let secs = start.elapsed().as_secs_f64();
    let found: Vec<Vec<u32>> = out.into_iter().map(|x| x.into_inner().unwrap()).collect();
    ensure!(found.iter().all(|f| f.iter().collect::<HashSet<_>>().len() == f.len()), "a passage came twice");
    say(json!({"step": "accuracy pass", "name": name, "sets": sets, "seconds": secs.round(), "short_lists": found.iter().filter(|f| f.len() < k.min(100)).count()}));
    score(name, asked, sets, &found);
    Ok(())
}

/// Median, 95th percentile and searches a second for 1, 10 and 25 callers without pauses. No question is asked twice in a process.
pub fn speed(name: &Value, asked: &Asked, sets: usize, k: usize, search: &Search) -> Result<()> {
    let next = AtomicUsize::new(0);
    // VB_RUN: a number of its own for every run in a job. The run then asks new questions, each a blend of two judged ones,
    // so that no run finds pages warmed by the same questions of another.
    let run: Option<u64> = std::env::var("VB_RUN").ok().and_then(|v| v.parse().ok());
    let mut dice = 7u64 + run.unwrap_or(0) * 7919;
    let mut order: Vec<usize> = (0..asked.ids.len()).collect();
    for i in (1..order.len()).rev() {
        dice = dice.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        order.swap(i, (dice >> 33) as usize % (i + 1));
    }
    let only: usize = std::env::var("VB_CALLERS").ok().and_then(|v| v.parse().ok()).unwrap_or(25);
    let step = run.unwrap_or(0) as usize * 2 + 1;
    let ask = |n: usize| -> Vec<f32> {
        let i = order[n];
        if run.is_none() { return asked.vectors[i].clone(); }
        let j = (i + step) % order.len();
        let mut q: Vec<f32> = asked.vectors[i].iter().zip(&asked.vectors[j]).map(|(a, b)| 0.75 * a + 0.25 * b).collect();
        let long = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        q.iter_mut().for_each(|x| *x /= long);
        q
    };
    let warm = if only == 1 { 2 } else { 200.min(order.len() / 20) };
    each(warm, 4, |_| search(&ask(next.fetch_add(1, Ordering::Relaxed)), k).map(|_| ()))?;
    let secs: f64 = std::env::var("VB_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(20.0);
    for (callers, most) in [(1usize, 1200usize), (10, 2600), (25, 2900)].into_iter().filter(|x| x.0 <= only) {
        let most = most.min(order.len() / 4);
        let from = next.load(Ordering::Relaxed);
        let to = (from + most).min(order.len());
        let took = Mutex::new(Vec::new());
        let start = Instant::now();
        std::thread::scope(|s| {
            let hands: Vec<_> = (0..callers)
                .map(|_| {
                    s.spawn(|| -> Result<()> {
                        let mut mine = Vec::new();
                        while start.elapsed().as_secs_f64() < secs {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= to {
                                break;
                            }
                            let q = ask(i);
                            let t = Instant::now();
                            search(&q, k)?;
                            mine.push(t.elapsed().as_secs_f64() * 1000.0);
                        }
                        took.lock().unwrap().extend(mine);
                        Ok(())
                    })
                })
                .collect();
            hands.into_iter().try_for_each(|h| h.join().map_err(|_| anyhow!("a caller panicked"))?)
        })?;
        let wall = start.elapsed().as_secs_f64();
        let mut took = took.into_inner().unwrap();
        let rate = took.len() as f64 / wall;
        next.fetch_min(to, Ordering::Relaxed);
        say(json!({"step": "speed", "name": name, "sets": sets, "callers": callers, "run": run, "ms": spread(&mut took), "per_second": (rate * 10.0).round() / 10.0}));
    }
    Ok(())
}

/// The first 50 searches after a cold start.
pub fn cold(name: &Value, asked: &Asked, sets: usize, k: usize, opened_ms: f64, search: &Search) -> Result<()> {
    let mut took = Vec::new();
    let mut first = 0.0;
    // Other questions in every cold run of a job.
    let run: usize = std::env::var("VB_RUN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    for i in 0..50 {
        let q = &asked.vectors[(run * 50 + i) * 13 % asked.vectors.len()];
        let t = Instant::now();
        search(q, k)?;
        let x = t.elapsed().as_secs_f64() * 1000.0;
        if i == 0 {
            first = x;
        }
        took.push(x);
    }
    say(json!({"step": "cold", "name": name, "sets": sets, "open_ms": opened_ms.round(), "first_search_ms": first.round(), "first_50": spread(&mut took), "memory": memory()}));
    Ok(())
}

/// VB_DO: a list of cold, speed, accuracy.
pub fn measure(mut name: Value, sets: usize, k: usize, opened: Instant, search: &Search) -> Result<()> {
    let opened_ms = opened.elapsed().as_secs_f64() * 1000.0;
    let rest = memory();
    if let Ok(tag) = std::env::var("VB_TAG") { name["tag"] = json!(tag); }
    let what = std::env::var("VB_DO").unwrap_or_else(|_| "speed,accuracy".into());
    let asked = asked(sets)?;
    if what.contains("cold") {
        return cold(&name, &asked, sets, k, opened_ms, search);
    }
    if what.contains("speed") {
        speed(&name, &asked, sets, k, search)?;
    }
    if what.contains("accuracy") {
        accuracy(&name, &asked, sets, k, search)?;
    }
    say(json!({"step": "memory", "name": name, "sets": sets, "open_ms": opened_ms.round(), "after_open": rest, "after_searches": memory()}));
    Ok(())
}

pub fn file_id(set: usize, file: usize) -> uuid::Uuid {
    let mix = |mut z: u64| {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let x = (set as u64) << 32 | file as u64;
    uuid::Uuid::from_u64_pair(mix(x), mix(x ^ 0xABCD_EF01_2345_6789))
}

pub fn pg() -> Result<postgres::Client> {
    Ok(postgres::Client::connect("host=localhost user=postgres password=x", postgres::NoTls)?)
}

/// The exact second look in Postgres at a list of candidates, with a fixed number of places at the database.
pub struct Look {
    hands: Mutex<Vec<postgres::Client>>,
    free: Condvar,
}

impl Look {
    pub fn open(places: usize) -> Result<Self> {
        Ok(Self { hands: Mutex::new((0..places).map(|_| pg()).collect::<Result<_>>()?), free: Condvar::new() })
    }
    pub fn best(&self, q: &[f32], ids: &[u32], k: usize) -> Result<Vec<u32>> {
        let files: Vec<uuid::Uuid> = ids.iter().map(|i| file_id(*i as usize / ROWS, *i as usize % ROWS / PER_FILE)).collect();
        let ords: Vec<i32> = ids.iter().map(|i| (*i as usize % ROWS % PER_FILE) as i32).collect();
        let v = pgvector::Vector::from(q.to_vec());
        let mut hands = self.hands.lock().unwrap();
        let mut c = loop {
            match hands.pop() {
                Some(c) => break c,
                None => hands = self.free.wait(hands).unwrap(),
            }
        };
        drop(hands);
        let rows = c.query(
            "WITH c AS MATERIALIZED (SELECT * FROM unnest($2::uuid[], $3::integer[]) AS t(file_id, ordinal))
             SELECT f.set_no, f.number, l.ordinal FROM c JOIN leaves l ON l.file_id = c.file_id AND l.version = 1 AND l.ordinal = c.ordinal
             JOIN files f ON f.id = l.file_id AND f.version = l.version WHERE f.status = 'ready'
             ORDER BY l.embedding <=> $1, l.file_id, l.ordinal LIMIT $4",
            &[&v, &files, &ords, &(k as i64)],
        );
        self.hands.lock().unwrap().push(c);
        self.free.notify_one();
        Ok(rows?.iter().map(|r| (r.get::<_, i32>(0) as usize * ROWS + r.get::<_, i32>(1) as usize * PER_FILE + r.get::<_, i32>(2) as usize) as u32).collect())
    }
}

/// Candidates of several sets, merged by distance.
pub fn merge(mut near: Vec<(f32, u32)>, k: usize) -> Vec<u32> {
    near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    near.truncate(k);
    near.into_iter().map(|x| x.1).collect()
}

/// The life of an index: what a library must offer.
pub trait Live: Sync {
    fn search(&self, q: &[f32], k: usize) -> Result<Vec<u32>>;
    /// Adds the rows and returns when they can be found.
    fn add(&self, from: usize, to: usize, v: &Vectors) -> Result<()>;
    /// Hides whole files; when it returns, nothing of them may be found.
    fn delete(&self, files: &[usize]) -> Result<()>;
    /// What the library recommends after many deletes.
    fn tidy(&self) -> Result<()> {
        Ok(())
    }
}

/// Add 1,000 passages, then delete 10% and 30% of the files, while 4 callers search. The last 1,000 rows are not in the index at the start.
pub fn life(name: Value, index: &dyn Live, exact: &dyn Fn(&[bool]) -> Result<Vec<Vec<u32>>>, questions: usize) -> Result<()> {
    let asked = asked(1)?;
    let v = Vectors::set(0)?;
    let n = rows();
    let held = 1_000 / PER_FILE * PER_FILE + PER_FILE;
    let start = n - held;
    let mut alive = vec![true; n];
    let dead: Vec<std::sync::atomic::AtomicBool> = (0..n / PER_FILE).map(|_| false.into()).collect();
    let back = AtomicUsize::new(0);
    let next = AtomicUsize::new(0);
    let during = |what: &str, work: &(dyn Fn() -> Result<Value> + Sync)| -> Result<()> {
        let stop = std::sync::atomic::AtomicBool::new(false);
        let took = Mutex::new(Vec::new());
        let done = std::thread::scope(|s| -> Result<Value> {
            let hands: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(|| -> Result<()> {
                        while !stop.load(Ordering::Relaxed) {
                            let i = next.fetch_add(1, Ordering::Relaxed) % asked.ids.len();
                            let gone: Vec<bool> = dead.iter().map(|d| d.load(Ordering::SeqCst)).collect();
                            let t = Instant::now();
                            let found = index.search(&asked.vectors[i], 100)?;
                            took.lock().unwrap().push(t.elapsed().as_secs_f64() * 1000.0);
                            back.fetch_add(found.iter().filter(|p| gone[**p as usize / PER_FILE]).count(), Ordering::Relaxed);
                        }
                        Ok(())
                    })
                })
                .collect();
            std::thread::sleep(Duration::from_secs(1));
            let out = work();
            std::thread::sleep(Duration::from_millis(500));
            stop.store(true, Ordering::Relaxed);
            for h in hands {
                h.join().map_err(|_| anyhow!("a caller panicked"))??;
            }
            out
        })?;
        say(json!({"step": "life", "name": name, "what": what, "work": done, "search_meanwhile_ms": spread(&mut took.into_inner().unwrap()), "deleted_came_back": back.load(Ordering::Relaxed)}));
        Ok(())
    };
    let check = |what: &str, alive: &[bool]| -> Result<()> {
        let truth = exact(alive)?;
        let share: Mutex<(f64, usize, f64)> = Mutex::new((0.0, 0, 1.0));
        let took = Mutex::new(Vec::new());
        each(questions, 4, |i| {
            let t = Instant::now();
            let found = index.search(&asked.vectors[i], 100)?;
            took.lock().unwrap().push(t.elapsed().as_secs_f64() * 1000.0);
            let got: HashSet<u32> = found.iter().copied().collect();
            let one = truth[i].iter().filter(|p| got.contains(p)).count() as f64 / truth[i].len() as f64;
            let mut s = share.lock().unwrap();
            s.0 += one;
            s.1 += found.iter().filter(|p| !alive[**p as usize]).count();
            s.2 = s.2.min(one);
            Ok(())
        })?;
        let s = share.into_inner().unwrap();
        say(json!({"step": "life accuracy", "name": name, "after": what, "share": (s.0 / questions as f64 * 1e5).round() / 1e5, "worst": s.2, "not_alive_returned": s.1, "ms_4_callers": spread(&mut took.into_inner().unwrap()), "memory": memory()}));
        Ok(())
    };
    during("nothing", &|| {
        std::thread::sleep(Duration::from_secs(5));
        Ok(json!(null))
    })?;
    let mut before = alive.clone();
    before[start..].fill(false);
    check("start, 1,020 rows held back", &before)?;
    during("add 1,020 passages in files of 60", &|| {
        let mut took = Vec::new();
        for f in (start..n).step_by(PER_FILE) {
            let t = Instant::now();
            index.add(f, f + PER_FILE, &v)?;
            took.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let mut missing = 0;
        for i in start..n {
            missing += usize::from(!index.search(v.row(i), 100)?.contains(&(i as u32)));
        }
        Ok(json!({"ms_per_file": spread(&mut took), "added_not_found_by_own_vector": missing}))
    })?;
    check("add", &alive)?;
    let mut dice = 99u64;
    for share in [10usize, 30] {
        let files = n / PER_FILE;
        let mut want: Vec<usize> = Vec::new();
        let mut gone = alive.chunks(PER_FILE).filter(|c| !c[0]).count();
        let mut picked: HashSet<usize> = HashSet::new();
        while gone < files * share / 100 {
            dice = dice.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (dice >> 33) as usize % files;
            if alive[f * PER_FILE] && picked.insert(f) {
                want.push(f);
                gone += 1;
            }
        }
        during(&format!("delete up to {share}%"), &|| {
            let t = Instant::now();
            let mut took = Vec::new();
            // The first 100 files one by one, as users delete them; the rest in groups of 100.
            for one in want.iter().take(100).map(std::slice::from_ref).chain(want.get(100..).unwrap_or_default().chunks(100)) {
                let t = Instant::now();
                index.delete(one)?;
                if one.len() == 1 {
                    took.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                for f in one {
                    dead[*f].store(true, Ordering::SeqCst);
                }
            }
            Ok(json!({"files": want.len(), "ms_one_file": spread(&mut took), "seconds": t.elapsed().as_secs_f64().round()}))
        })?;
        for f in &want {
            alive[f * PER_FILE..(f + 1) * PER_FILE].fill(false);
        }
        check(&format!("{share}% deleted"), &alive)?;
        during("tidy", &|| {
            let t = Instant::now();
            index.tidy()?;
            Ok(json!({"seconds": (t.elapsed().as_secs_f64() * 10.0).round() / 10.0}))
        })?;
        check(&format!("{share}% deleted and tidied"), &alive)?;
    }
    Ok(())
}

/// The exact best 100 of set 0 among the rows still alive, by the program `ours`, for the first questions.
pub fn exact_by_file(questions: usize) -> impl Fn(&[bool]) -> Result<Vec<Vec<u32>>> {
    move |alive| {
        let mark: Vec<u8> = alive.iter().map(|a| u8::from(*a)).collect();
        // The four files are only the same work once: every library deletes the same files.
        let sum = mark.iter().enumerate().fold(0u64, |h, (i, a)| if *a == 1 { h } else { h.wrapping_mul(1099511628211).wrapping_add(i as u64 + 1) });
        let path = format!("life-{sum:x}-{questions}.u32");
        if !std::path::Path::new(&path).exists() {
            std::fs::write("alive.u8", &mark)?;
            let ok = std::process::Command::new("bin/ours").args(["truth", "alive.u8", &questions.to_string(), &path]).stdout(std::process::Stdio::null()).status()?;
            ensure!(ok.success(), "no exact answer");
        }
        let all: Vec<u32> = std::fs::read(&path)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        Ok(all.chunks_exact(100).map(<[u32]>::to_vec).collect())
    }
}

pub fn args() -> Vec<String> {
    let _ = std::fs::create_dir_all("out");
    std::env::args().skip(1).collect()
}

pub fn num(a: &[String], i: usize, or: usize) -> usize {
    a.get(i).and_then(|v| v.parse().ok()).unwrap_or(or)
}
