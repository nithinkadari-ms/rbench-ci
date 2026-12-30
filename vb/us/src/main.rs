use std::time::Instant;
use usearch::{Index, IndexOptions, MetricKind, ScalarKind, b1x8};
use vb::*;

/// kind-M-efbuild, for example f16-16-128
fn options(cfg: &str, ef: usize) -> IndexOptions {
    let p: Vec<&str> = cfg.split('-').collect();
    let (metric, quantization) = match p[0] {
        "f32" => (MetricKind::IP, ScalarKind::F32),
        "f16" => (MetricKind::IP, ScalarKind::F16),
        "i8" => (MetricKind::Cos, ScalarKind::I8),
        "b1" => (MetricKind::Hamming, ScalarKind::B1),
        _ => panic!("kind"),
    };
    IndexOptions { dimensions: DIMS, metric, quantization, connectivity: p[1].parse().unwrap(), expansion_add: p[2].parse().unwrap(), expansion_search: ef, multi: false }
}

static EMPTY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn bits(v: &[f32]) -> Vec<u8> {
    v.chunks(8).map(|c| c.iter().enumerate().fold(0u8, |b, (i, x)| b | (u8::from(*x > 0.0) << (7 - i)))).collect()
}

fn add(index: &Index, b1: bool, key: u64, v: &[f32]) -> Result<()> {
    if b1 { index.add(key, b1x8::from_u8s(&bits(v)))? } else { index.add(key, v)? }
    Ok(())
}

fn find(index: &Index, b1: bool, exact: bool, q: &[f32], k: usize) -> Result<Vec<(f32, u32)>> {
    let m = match (b1, exact) {
        (true, true) => index.exact_search(b1x8::from_u8s(&bits(q)), k)?,
        (true, false) => index.search(b1x8::from_u8s(&bits(q)), k)?,
        (false, true) => index.exact_search(q, k)?,
        (false, false) => index.search(q, k)?,
    };
    // A search that overlaps a removal can hand back the mark of an emptied place instead of a key: counted and left out.
    let all = m.keys.len();
    let out: Vec<(f32, u32)> = m.distances.into_iter().zip(m.keys).filter(|x| x.1 < 3_000_000).map(|x| (x.0, x.1 as u32)).collect();
    EMPTY.fetch_add(all - out.len(), std::sync::atomic::Ordering::Relaxed);
    Ok(out)
}

fn path(cfg: &str, set: usize) -> String {
    format!("ix/us-{cfg}-{set}.usearch")
}

fn open(cfg: &str, set: usize, ef: usize) -> Result<Index> {
    let index = Index::new(&options(cfg, ef))?;
    if std::env::var("VB_VIEW").is_ok() {
        index.view(&path(cfg, set))?;
        let _ = index.reserve_capacity_and_threads(index.size(), 40);
    } else {
        index.load(&path(cfg, set))?;
        index.reserve_capacity_and_threads(index.size() + 2_000, 40)?;
    }
    index.change_expansion_search(ef);
    Ok(index)
}

struct Own {
    index: Index,
    b1: bool,
}

impl Live for Own {
    fn search(&self, q: &[f32], k: usize) -> Result<Vec<u32>> {
        Ok(find(&self.index, self.b1, false, q, k)?.into_iter().map(|x| x.1).collect())
    }
    fn add(&self, from: usize, to: usize, v: &Vectors) -> Result<()> {
        (from..to).try_for_each(|i| add(&self.index, self.b1, i as u64, v.row(i)))
    }
    fn delete(&self, files: &[usize]) -> Result<()> {
        for f in files {
            for i in f * PER_FILE..(f + 1) * PER_FILE {
                self.index.remove(i as u64)?;
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let a = args();
    std::fs::create_dir_all("ix")?;
    let cfg = a[1].as_str();
    let b1 = cfg.starts_with("b1");
    match a[0].as_str() {
        // build CFG SET [HELD BACK]
        "build" => {
            let set = num(&a, 2, 0);
            let v = Vectors::set(set)?;
            let n = rows() - num(&a, 3, 0);
            let index = Index::new(&options(cfg, 64))?;
            index.reserve_capacity_and_threads(n, 40)?;
            let start = Instant::now();
            each(n.div_ceil(500), 4, |b| (b * 500..((b + 1) * 500).min(n)).try_for_each(|i| add(&index, b1, i as u64, v.row(i))))?;
            let built = start.elapsed().as_secs_f64();
            let out = if num(&a, 3, 0) > 0 { path(cfg, 9) } else { path(cfg, set) };
            index.save(&out)?;
            say(json!({"step": "built", "lib": "usearch", "cfg": cfg, "set": set, "rows": index.size(), "build_s": built.round(), "save_s": (start.elapsed().as_secs_f64() - built).round(), "disk_mb": disk_mb(&out), "memory": memory(), "simd": index.hardware_acceleration()}));
        }
        // run CFG SETS EF K [LOOK] [exact]
        "run" => {
            let (sets, ef, k) = (num(&a, 2, 1), num(&a, 3, 64), num(&a, 4, 100));
            let (look, exact) = (a.iter().any(|x| x == "look"), a.iter().any(|x| x == "scan"));
            let start = Instant::now();
            let all: Vec<Index> = (0..sets).map(|s| open(cfg, s, ef)).collect::<Result<_>>()?;
            let second = if look { Some(Look::open(4)?) } else { None };
            measure(json!({"lib": "usearch", "cfg": cfg, "ef": ef, "k": k, "whole_scan": exact, "mapped_file": std::env::var("VB_VIEW").is_ok(), "second_look": look}), sets, k, start, &|q, k| {
                let mut near = Vec::new();
                for (s, index) in all.iter().enumerate() {
                    near.extend(find(index, b1, exact, q, k)?.into_iter().map(|x| (x.0, x.1 + (s * ROWS) as u32)));
                }
                let ids = merge(near, k);
                match &second {
                    Some(l) => l.best(q, &ids, 100),
                    None => Ok(ids),
                }
            })?;
        }
        // life CFG EF QUESTIONS   (needs: build CFG 0 1020)
        "life" => {
            let n = num(&a, 3, 1000);
            life(json!({"lib": "usearch", "cfg": cfg, "ef": num(&a, 2, 64)}), &Own { index: open(cfg, 9, num(&a, 2, 64))?, b1 }, &exact_by_file(n), n)?;
            say(json!({"step": "marks of emptied places among the keys", "lib": "usearch", "count": EMPTY.load(std::sync::atomic::Ordering::Relaxed)}));
        }
        // killed: adds and saves over the same file again and again until it is killed from outside
        "writer" => {
            let index = open(cfg, 9, 64)?;
            let v = Vectors::set(0)?;
            let safe = a.iter().any(|x| x == "safe");
            for i in 0.. {
                let key = rows() - 1_020 + i % 1_020;
                let _ = index.remove(key as u64);
                add(&index, b1, key as u64, v.row(key))?;
                println!("saving");
                if safe {
                    index.save(&(path(cfg, 9) + ".new"))?;
                    std::fs::rename(path(cfg, 9) + ".new", path(cfg, 9))?;
                } else {
                    index.save(&path(cfg, 9))?;
                }
                println!("saved");
            }
        }
        // opens after a kill: does it load, does it still answer
        "after" => {
            let state = match open(cfg, 9, 256) {
                Err(_) => json!({"opens": false}),
                Ok(index) => {
                    let v = Vectors::set(0)?;
                    let mut found = 0;
                    for i in 0..200 {
                        let row = i * 2_971 % (rows() - 2_000);
                        found += usize::from(find(&index, b1, false, v.row(row), 10)?.iter().any(|x| x.1 as usize == row));
                    }
                    json!({"opens": true, "size": index.size(), "of_200_rows_found": found})
                }
            };
            say(json!({"step": "after a kill", "lib": "usearch", "cfg": cfg, "state": state}));
        }
        _ => return Err(anyhow!("unknown")),
    }
    Ok(())
}
