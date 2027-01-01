//! Qdrant's own codes (its crate `quantization`, Apache-2.0, used as it is) beside ours, over the same rows and questions.
//! tq1, tq1.5, tq2: every copy is scored with the question in 8 or 16 bits, as Qdrant does. tq4: in place of our 4 bits for the best 1,000.
use super::*;
use quantization::encoded_storage::{TestEncodedStorage, TestEncodedStorageBuilder};
use quantization::encoded_vectors_tq::EncodedVectorsTQ;
use quantization::turboquant::{TQBits, TQMode, TQRotation};
use quantization::{DistanceType, EncodedVectors, VectorParameters};
use std::sync::atomic::AtomicBool;

type Codes = EncodedVectorsTQ<TestEncodedStorage>;

fn encode(v: &Rows, bits: TQBits) -> Result<Codes> {
    let p = VectorParameters { dim: v.dims, distance_type: DistanceType::Dot, invert: false, deprecated_count: None };
    let size = quantization::encoded_vectors_tq::get_quantized_vector_size(&p, bits, TQMode::Plus);
    EncodedVectorsTQ::encode((0..v.len()).map(|i| v.row(i)), std::iter::repeat_n(true, v.len()), TestEncodedStorageBuilder::new(None, size), &p, bits, TQMode::Plus, TQRotation::Padded, false, 4, None, &AtomicBool::new(false)).map_err(|e| anyhow!("{e}"))
}

/// The `k` best of every row by Qdrant's own score, smaller is nearer.
fn all_of(c: &Codes, q: &[f32], n: usize, k: usize) -> Vec<(f32, u32)> {
    let asked = c.encode_query(q);
    let mut scores = [0f32; 256];
    let mut ids = [0u32; 256];
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(4 * k);
    let mut least = f32::MIN;
    for at in (0..n).step_by(256) {
        let m = 256.min(n - at);
        (0..m).for_each(|i| ids[i] = (at + i) as u32);
        c.score_points(&asked, &ids[..m], &mut scores[..m]).unwrap();
        for i in 0..m { if scores[i] > least { top.push((scores[i], ids[i])); } }
        if top.len() >= 3 * k { top = best(top, k); least = top[k - 1].0; }
    }
    best(top, k).into_iter().map(|x| (-x.0, x.1)).collect()
}

/// Ours, without the first look by bit distance: every copy is judged with its correction.
fn every(b: &Bits, a: &rq::Asked, k: usize) -> Vec<(f32, u32)> {
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(4 * k);
    let mut least = f32::MIN;
    for (i, (w, f)) in b.bits.chunks_exact(b.words).zip(&b.f).enumerate() {
        let d = -rq::near_one(a, w, *f);
        if d > least { top.push((d, i as u32)); }
        if top.len() >= 3 * k { top = best(top, k); least = top[k - 1].0; }
    }
    best(top, k).into_iter().map(|x| (-x.0, x.1)).collect()
}

const WHOLE: [&str; 5] = ["codes", "codes, every copy judged", "tq1", "tq1.5", "tq2"];
const LAST: [&str; 3] = ["then our 4 bits", "then tq4", "then tq4, rows shifted by one"];

pub fn run(what: &str, dims: usize, all: &Ask, sets: usize) -> Result<()> {
    let mut book = Book { lists: all.q.iter().map(|_| HashMap::new()).collect() };
    let mut truth: Vec<Vec<(f32, u32)>> = vec![vec![]; all.q.len()];
    std::fs::create_dir_all("lists")?;
    for s in 0..sets {
        let start = Instant::now();
        let v = Rows::open(&format!("set{s}/v.f32"), dims)?;
        let n = v.len();
        for (t, e) in truth.iter_mut().zip(exact(&v, &all.q, 0, n)?) {
            t.extend(e.into_iter().map(|x| (x.0, x.1 + (s * ROWS) as u32)));
            *t = best(std::mem::take(t), KEEP);
        }
        let c = rq::Codec::new(rq::Codec::mean(dims, (0..n).step_by(10).map(|i| v.row(i))));
        let ours = make(&v, &c, 2, 0, n)?;
        let plain = make(&v, &c, 0, 0, n)?;
        let made = Instant::now();
        let theirs: Vec<Codes> = [TQBits::Bits1, TQBits::Bits1_5, TQBits::Bits2, TQBits::Bits4].into_iter().map(|b| encode(&v, b)).collect::<Result<_>>()?;
        say(json!({"step": "codes made", "set": s, "theirs_s": made.elapsed().as_secs_f64().round(), "bytes_each": theirs.iter().map(|t| t.quantized_vector_size()).collect::<Vec<_>>(), "ours_bytes": dims / 8 + 8}));
        let new = Mutex::new(Vec::new());
        let spent: [std::sync::atomic::AtomicU64; 5] = Default::default();
        each(all.q.len(), 4, |i| {
            let _scope = common::ambient::test_guard();
            let q = &all.q[i];
            let asked = c.ask(q);
            let mut out: Vec<(String, Given)> = Vec::new();
            let mut w = vec![0u64; plain.words];
            c.one(q, &mut w);
            out.push(("signs".into(), give(&v, q, s, &rq::nearest(&plain.bits, plain.words, &w, 3000).into_iter().map(|x| (x.0 as f32, x.1)).collect::<Vec<_>>(), 3000, false)));
            let mut timed = |k: usize, x: &dyn Fn() -> Vec<(f32, u32)>| { let t = Instant::now(); let r = x(); spent[k].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed); r };
            let two = timed(0, &|| twice(&ours, &asked, 6000));
            let middle: Vec<(f32, u32)> = two.iter().take(MIDDLE).copied().collect();
            out.push((WHOLE[0].into(), give(&v, q, s, &middle, MIDDLE, false)));
            out.push((WHOLE[1].into(), give(&v, q, s, &timed(1, &|| every(&ours, &asked, MIDDLE)), MIDDLE, false)));
            for k in 0..3 { out.push((WHOLE[2 + k].into(), give(&v, q, s, &timed(2 + k, &|| all_of(&theirs[k], q, n, MIDDLE)), MIDDLE, false))); }
            let mut code = vec![0u8; dims];
            let their = theirs[3].encode_query(q);
            let by = |shift: u32| -> Vec<(f32, u32)> {
                let ids: Vec<u32> = middle.iter().map(|p| (p.1 + shift) % n as u32).collect();
                let mut scores = vec![0f32; ids.len()];
                theirs[3].score_points(&their, &ids, &mut scores).unwrap();
                scores.iter().zip(&middle).map(|(s, p)| (-s, p.1)).collect()
            };
            let lists = [middle.iter().map(|p| { let f = c.more(&c.turn(v.row(p.1 as usize)), 4, &mut code); (rq::near_more(&asked, &code, 4, f), p.1) }).collect::<Vec<_>>(), by(0), by(1)];
            for (name, x) in LAST.iter().zip(lists) {
                let mut g = give(&v, q, s, &x, MIDDLE, false);
                g.iter_mut().zip(&middle).for_each(|(g, p)| g.4 = p.0);
                g.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                g.truncate(600);
                out.push((name.to_string(), g));
            }
            new.lock().unwrap().push((i, out));
            Ok(())
        })?;
        for (i, out) in new.into_inner().unwrap() { for (w, g) in out { book.put(i, &w, g); } }
        book.trim();
        for l in &mut book.lists { for w in &WHOLE[1..] { let x = l.get_mut(*w).unwrap(); x.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))); x.truncate(MIDDLE); } }
        say(json!({"step": "set done", "data": what, "set": s, "rows": n, "seconds": start.elapsed().as_secs_f64().round(), "ms_a_question_with_4_at_once": WHOLE.iter().zip(&spent).map(|(w, t)| (w.to_string(), json!((t.load(std::sync::atomic::Ordering::Relaxed) as f64 / all.q.len() as f64 / 100.0).round() / 10.0))).collect::<serde_json::Map<_, _>>(), "memory": memory()}));
        if s != 0 && s + 1 != sets { continue; }
        let name = format!("{what}, {} set(s)", s + 1);
        let judged: Vec<Vec<u32>> = all.judged.iter().map(|j| j.iter().copied().filter(|p| (*p as usize) < (s + 1) * ROWS).collect()).collect();
        let counts: Vec<bool> = judged.iter().map(|j| !j.is_empty()).collect();
        let today = finish(&book, "signs", 3000, false).hundred;
        let facts = Facts { group: &all.group, truth: &truth, today: Some(&today), judged: &judged, ids: &all.ids, counts: &counts };
        tell(&name, "exact against itself", 100, &truth, &facts);
        tell(&name, "signs", 3000, &today, &facts);
        for w in WHOLE { for k in [300, 500, 700, 1000] { tell(&name, w, k, &finish(&book, w, k, false).hundred, &facts); } }
        for w in LAST { for k in [100, 110, 120, 150] { tell(&name, w, k, &finish(&book, w, k, false).hundred, &facts); } }
    }
    Ok(())
}
