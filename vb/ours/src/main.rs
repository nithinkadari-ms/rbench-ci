#![allow(dead_code)]
#[path = "../../../src/eval/kbm/src/common.rs"]
mod common;
#[path = "../../../src/eval/kbm/src/vectors.rs"]
mod vectors;

use std::io::{Read, Write};
use std::path::Path;
use std::sync::RwLock;
use std::time::Instant;

use vb::*;
use vectors::{Code, code, code_from_bytes, dot, exact_and_codes, nearest};

fn threads() -> usize {
    std::env::var("VB_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
}

/// Set k's codes from the database, as (code, row), in the database's order.
fn held(set: usize) -> Result<(Vec<Code>, Vec<u32>)> {
    let mut c = pg()?;
    let mut out = (Vec::with_capacity(ROWS), Vec::with_capacity(ROWS));
    let mut bytes = Vec::new();
    c.copy_out(format!("COPY (SELECT c.row_no, bit_send(c.code) FROM codes{set} c JOIN files f ON f.id = c.file_id WHERE f.status = 'ready' ORDER BY c.row_no) TO STDOUT (FORMAT binary)").as_str())?.read_to_end(&mut bytes)?;
    let mut at = 19;
    while i16::from_be_bytes(bytes[at..at + 2].try_into()?) == 2 {
        out.1.push(i32::from_be_bytes(bytes[at + 6..at + 10].try_into()?) as u32);
        out.0.push(code_from_bytes(&bytes[at + 18..at + 18 + DIMS / 8]));
        at += 18 + DIMS / 8;
    }
    Ok(out)
}

fn load(set: usize) -> Result<()> {
    let v = Vectors::set(set)?;
    let n = rows();
    let mut c = pg()?;
    c.batch_execute("CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE IF NOT EXISTS files (id uuid PRIMARY KEY, set_no integer NOT NULL, number integer NOT NULL, version integer NOT NULL, status text NOT NULL);
        CREATE TABLE IF NOT EXISTS leaves (file_id uuid NOT NULL, version integer NOT NULL, ordinal integer NOT NULL, kind text NOT NULL, prefix text NOT NULL, text text NOT NULL, embedding vector, PRIMARY KEY (file_id, version, ordinal));")?;
    let version: String = c.query_one("SELECT version() || ' pgvector ' || (SELECT extversion FROM pg_extension WHERE extname = 'vector')", &[])?.get(0);
    let start = Instant::now();
    c.batch_execute(&format!("INSERT INTO files SELECT * FROM (VALUES {}) AS t(id, a, b, c, d)", (0..n / PER_FILE).map(|f| format!("('{}'::uuid, {set}, {f}, 1, 'ready')", file_id(set, f))).collect::<Vec<_>>().join(",")))?;
    let filler = "x".repeat(300);
    each(n / PER_FILE / 100, 4, |g| {
        let mut c = pg()?;
        let mut w = c.copy_in("COPY leaves FROM STDIN (FORMAT binary)")?;
        let mut b = Vec::with_capacity(64 << 20);
        b.extend(b"PGCOPY\n\xff\r\n\0");
        b.extend([0u8; 8]);
        let mut field = |b: &mut Vec<u8>, x: &[u8]| {
            b.extend((x.len() as i32).to_be_bytes());
            b.extend(x);
        };
        for f in g * 100..(g + 1) * 100 {
            for o in 0..PER_FILE {
                b.extend(7i16.to_be_bytes());
                field(&mut b, file_id(set, f).as_bytes());
                field(&mut b, &1i32.to_be_bytes());
                field(&mut b, &(o as i32).to_be_bytes());
                field(&mut b, b"text");
                field(&mut b, b"");
                field(&mut b, filler.as_bytes());
                let row = v.row(f * PER_FILE + o);
                b.extend((4 + 4 * DIMS as i32).to_be_bytes());
                b.extend((DIMS as i16).to_be_bytes());
                b.extend(0i16.to_be_bytes());
                row.iter().for_each(|x| b.extend(x.to_be_bytes()));
            }
        }
        b.extend((-1i16).to_be_bytes());
        w.write_all(&b)?;
        w.finish()?;
        Ok(())
    })?;
    let stored = start.elapsed().as_secs_f64();
    c.batch_execute(&format!("CREATE TABLE codes{set} (file_id uuid, ordinal integer, kind smallint NOT NULL, row_no integer NOT NULL, code bit({DIMS}) NOT NULL, PRIMARY KEY (file_id, ordinal, kind));
        INSERT INTO codes{set} SELECT l.file_id, l.ordinal, 0::smallint, f.number * {PER_FILE} + l.ordinal, binary_quantize(l.embedding)::bit({DIMS}) FROM leaves l JOIN files f ON f.id = l.file_id WHERE f.set_no = {set}"))?;
    c.batch_execute(&format!("VACUUM ANALYZE codes{set}"))?;
    c.batch_execute("VACUUM ANALYZE leaves")?;
    c.batch_execute("ANALYZE files")?;
    let mb = |c: &mut postgres::Client, t: &str| -> Result<i64> { Ok(c.query_one("SELECT pg_total_relation_size($1::text::regclass) / 1000000", &[&t])?.get(0)) };
    say(json!({"step": "loaded into Postgres", "set": set, "rows": n, "store_s": stored.round(), "with_codes_s": start.elapsed().as_secs_f64().round(), "all_leaves_mb": mb(&mut c, "leaves")?, "codes_mb": mb(&mut c, &format!("codes{set}"))?, "version": version.split(' ').take(2).chain(version.rsplit(' ').take(1)).collect::<Vec<_>>().join(" ")}));
    Ok(())
}

struct Ours {
    codes: RwLock<(Vec<Code>, Vec<u32>)>,
    look: Look,
    cands: usize,
}

impl Live for Ours {
    fn search(&self, q: &[f32], k: usize) -> Result<Vec<u32>> {
        let own = code(q);
        let ids: Vec<u32> = {
            let held = self.codes.read().unwrap();
            nearest(&held.0, &own, self.cands, threads()).into_iter().map(|x| held.1[x.1 as usize]).collect()
        };
        self.look.best(q, &ids, k)
    }
    fn add(&self, from: usize, to: usize, v: &Vectors) -> Result<()> {
        let mut c = pg()?;
        let mut t = c.transaction()?;
        let id = file_id(0, from / PER_FILE);
        let filler = "x".repeat(300);
        let put = t.prepare("INSERT INTO leaves VALUES ($1, 1, $2, 'text', '', $3, $4)")?;
        for i in from..to {
            t.execute(&put, &[&id, &((i % PER_FILE) as i32), &filler, &pgvector::Vector::from(v.row(i).to_vec())])?;
        }
        t.execute("INSERT INTO files VALUES ($1, 0, $2, 1, 'ready')", &[&id, &((from / PER_FILE) as i32)])?;
        t.execute(&format!("INSERT INTO codes0 SELECT file_id, ordinal, 0::smallint, {from} + ordinal, binary_quantize(embedding)::bit({DIMS}) FROM leaves WHERE file_id = $1"), &[&id])?;
        t.commit()?;
        let mut held = self.codes.write().unwrap();
        for i in from..to {
            held.0.push(code(v.row(i)));
            held.1.push(i as u32);
        }
        Ok(())
    }
    fn delete(&self, files: &[usize]) -> Result<()> {
        let ids: Vec<uuid::Uuid> = files.iter().map(|f| file_id(0, *f)).collect();
        let mut c = pg()?;
        let mut t = c.transaction()?;
        t.execute("UPDATE files SET status = 'deleted' WHERE id = ANY($1)", &[&ids])?;
        t.execute("DELETE FROM codes0 WHERE file_id = ANY($1)", &[&ids])?;
        t.commit()?;
        let gone: std::collections::HashSet<u32> = files.iter().map(|f| *f as u32).collect();
        let mut held = self.codes.write().unwrap();
        let (codes, places) = &mut *held;
        let mut to = 0;
        for i in 0..places.len() {
            if !gone.contains(&(places[i] / PER_FILE as u32)) {
                codes[to] = codes[i];
                places[to] = places[i];
                to += 1;
            }
        }
        codes.truncate(to);
        places.truncate(to);
        Ok(())
    }
}

fn main() -> Result<()> {
    let a = args();
    ensure!(vectors::machine_fits(), "the processor lacks AVX2");
    match a[0].as_str() {
        "truth" => {
            let asked: Vec<Vec<f32>> = (0..5).flat_map(|k| { let v = Vectors::open(&format!("give/set{k}/q.f32")).unwrap(); (0..v.len()).map(|i| v.row(i).to_vec()).collect::<Vec<_>>() }).take(num(&a, 2, usize::MAX)).collect();
            let sets = num(&a, 4, 1);
            let refs: Vec<&[f32]> = asked.iter().map(Vec::as_slice).collect();
            let start = Instant::now();
            let mut top: Vec<Vec<(f32, u32)>> = vec![vec![]; refs.len()];
            for k in 0..sets {
                let all = common::Rows::open(Path::new(&format!("set{k}/v.f32")))?;
                let keep: Vec<bool> = if a[1] == "-" { vec![true; all.rows] } else { std::fs::read(&a[1])?.iter().map(|x| *x == 1).collect() };
                let (own, _) = exact_and_codes(&all, &keep, &refs, 100, 4)?;
                for (t, o) in top.iter_mut().zip(own) {
                    t.extend(o.into_iter().map(|x| (x.0, x.1 + (k * ROWS) as u32)));
                    t.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    t.truncate(100);
                }
            }
            std::fs::write(&a[3], top.iter().flatten().flat_map(|x| x.1.to_le_bytes()).collect::<Vec<u8>>())?;
            say(json!({"step": "exact answers", "sets": sets, "questions": refs.len(), "seconds": start.elapsed().as_secs_f64().round()}));
        }
        "check-truth" => {
            // The given truth over five sets against the one computed here.
            let given = std::fs::read_to_string("give/truth.jsonl")?;
            let own: Vec<u32> = std::fs::read(&a[1])?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let mut same = 0usize;
            let mut all = 0usize;
            for (line, own) in given.lines().zip(own.chunks_exact(100)) {
                let x: Value = serde_json::from_str(line)?;
                let g: Vec<u32> = x["best_100"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as usize * ROWS + p[1].as_u64().unwrap() as usize) as u32).collect();
                all += g.len();
                same += g.iter().filter(|p| own.contains(p)).count();
            }
            say(json!({"step": "given truth against ours", "places": all, "same": same}));
        }
        "load" => load(num(&a, 1, 0))?,
        "run" => {
            let (cands, sets) = (num(&a, 1, 1500), num(&a, 2, 1));
            let start = Instant::now();
            let held: Vec<_> = (0..sets).map(held).collect::<Result<_>>()?;
            let look = Look::open(4)?;
            let name = json!({"lib": "ours", "cands": cands, "threads": threads()});
            measure(name, sets, 100, start, &|q, k| {
                let own = code(q);
                let mut near: Vec<(f32, u32)> = Vec::new();
                for (s, h) in held.iter().enumerate() {
                    near.extend(nearest(&h.0, &own, cands, threads()).into_iter().map(|x| (x.0 as f32, (s * ROWS) as u32 + h.1[x.1 as usize])));
                }
                look.best(q, &merge(near, cands), k)
            })?;
        }
        "first" => {
            let (depth, sets) = (num(&a, 1, 3000), num(&a, 2, 1));
            let start = Instant::now();
            let held: Vec<_> = (0..sets).map(held).collect::<Result<_>>()?;
            measure(json!({"lib": "ours", "first_step_alone": depth, "threads": threads()}), sets, depth, start, &|q, k| {
                let own = code(q);
                let mut near: Vec<(f32, u32)> = Vec::new();
                for (s, h) in held.iter().enumerate() {
                    near.extend(nearest(&h.0, &own, k, threads()).into_iter().map(|x| (x.0 as f32, (s * ROWS) as u32 + h.1[x.1 as usize])));
                }
                Ok(merge(near, k))
            })?;
        }
        // variant KIND DEPTH SETS: the same 1-bit scan with the mean taken off first ("mean"), and with the question kept in 8 bits ("mean8")
        "variant" => {
            let (kind, depth, sets) = (a[1].as_str(), num(&a, 2, 3000), num(&a, 3, 1));
            let start = Instant::now();
            let mut all: Vec<(Vec<f32>, Vec<Code>)> = Vec::new();
            for k in 0..sets {
                let v = Vectors::set(k)?;
                let mut mean = vec![0f64; DIMS];
                (0..v.len()).step_by(10).for_each(|i| v.row(i).iter().zip(&mut mean).for_each(|(x, m)| *m += f64::from(*x)));
                let n = v.len().div_ceil(10) as f64;
                let mean: Vec<f32> = mean.iter().map(|m| (m / n) as f32).collect();
                let out: Vec<std::sync::Mutex<Vec<Code>>> = (0..v.len().div_ceil(1_000)).map(|_| Default::default()).collect();
                each(out.len(), 4, |b| {
                    *out[b].lock().unwrap() = (b * 1_000..((b + 1) * 1_000).min(v.len())).map(|i| code(&v.row(i).iter().zip(&mean).map(|(x, m)| x - m).collect::<Vec<_>>())).collect();
                    Ok(())
                })?;
                all.push((mean, out.into_iter().flat_map(|x| x.into_inner().unwrap()).collect()));
            }
            measure(json!({"lib": "ours", "variant": kind, "first_step_alone": depth}), sets, depth, start, &|q, k| {
                let mut near: Vec<(f32, u32)> = Vec::new();
                for (s, (mean, codes)) in all.iter().enumerate() {
                    let q: Vec<f32> = q.iter().zip(mean).map(|(x, m)| x - m).collect();
                    let first = nearest(codes, &code(&q), if kind == "mean" { k } else { (k * 4).max(6_000) }, 1);
                    if kind == "mean" {
                        near.extend(first.into_iter().map(|x| (x.0 as f32, (s * ROWS) as u32 + x.1)));
                    } else {
                        // Only the nearest codes are looked at again, with the question in full numbers.
                        let table: Vec<[f32; 256]> = q.chunks(8).map(|c| std::array::from_fn(|b| c.iter().enumerate().map(|(i, x)| if b >> i & 1 == 1 { *x } else { -*x }).sum())).collect();
                        near.extend(first.into_iter().map(|x| {
                            let c = &codes[x.1 as usize];
                            (-(0..DIMS / 8).map(|j| table[j][(c[j / 8] >> (8 * (j % 8)) & 255) as usize]).sum::<f32>(), (s * ROWS) as u32 + x.1)
                        }));
                    }
                }
                Ok(merge(near, k))
            })?;
        }
        "exact" => {
            let sets = num(&a, 1, 1);
            let start = Instant::now();
            let all: Vec<Vectors> = (0..sets).map(Vectors::set).collect::<Result<_>>()?;
            let own: Vec<Vec<f32>> = if sets == 1 { all.iter().map(|v| v.all().to_vec()).collect() } else { vec![] };
            measure(json!({"lib": "exact scan of the full vectors", "threads": 4}), sets, 100, start, &|q, k| {
                let n = rows();
                let mut near: Vec<(f32, u32)> = Vec::new();
                for (s, v) in all.iter().enumerate() {
                    let v: &[f32] = own.get(s).map_or(v.all(), Vec::as_slice);
                    near.extend(std::thread::scope(|t| {
                        let hands: Vec<_> = (0..4).map(|p| t.spawn(move || {
                            let from = n * p / 4;
                            let mut out: Vec<(f32, u32)> = v[from * DIMS..n * (p + 1) / 4 * DIMS].chunks_exact(DIMS).enumerate().map(|(i, r)| (-dot(q, r), (s * ROWS + from + i) as u32)).collect();
                            out.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
                            out.truncate(k);
                            out
                        })).collect();
                        hands.into_iter().flat_map(|h| h.join().unwrap()).collect::<Vec<_>>()
                    }));
                }
                Ok(merge(near, k))
            })?;
        }
        "life" => {
            let last = rows() - 1_020;
            let mut c = pg()?;
            let late: Vec<uuid::Uuid> = (last / PER_FILE..rows() / PER_FILE).map(|f| file_id(0, f)).collect();
            for t in ["DELETE FROM codes0 WHERE file_id = ANY($1)", "DELETE FROM leaves WHERE file_id = ANY($1)", "DELETE FROM files WHERE id = ANY($1)"] {
                c.execute(t, &[&late])?;
            }
            let cands = num(&a, 1, 1500);
            let ours = Ours { codes: RwLock::new(held(0)?), look: Look::open(4)?, cands };
            life(json!({"lib": "ours", "cands": cands}), &ours, &exact_by_file(num(&a, 2, 1000)), num(&a, 2, 1000))?;
        }
        _ => return Err(anyhow!("unknown")),
    }
    Ok(())
}
