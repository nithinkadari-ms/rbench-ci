//! Accuracy without a database: which passages each way would hand over, and what the exact look makes of them.
use half::f16;
use half::slice::HalfFloatSliceExt;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::Instant;
use vb::*;

struct Rows { map: Vectors, dims: usize }

impl Rows {
    fn open(p: &str, dims: usize) -> Result<Self> { Ok(Self { map: Vectors::open(p)?, dims }) }
    fn len(&self) -> usize { self.map.all().len() / self.dims }
    fn row(&self, i: usize) -> &[f32] { &self.map.all()[i * self.dims..(i + 1) * self.dims] }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 32];
    for (a, b) in a.chunks_exact(32).zip(b.chunks_exact(32)) {
        for i in 0..32 { s[i] = a[i].mul_add(b[i], s[i]); }
    }
    s.iter().sum()
}

fn best(mut x: Vec<(f32, u32)>, k: usize) -> Vec<(f32, u32)> {
    let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    if x.len() > k { x.select_nth_unstable_by(k - 1, order); x.truncate(k); }
    x.sort_unstable_by(order);
    x
}

/// The exact best 100 of every question among the rows `from..to` of one set.
fn exact(v: &Rows, qs: &[Vec<f32>], from: usize, to: usize) -> Result<Vec<Vec<(f32, u32)>>> {
    // Four threads, each with its own part of the rows and its own best lists; 64 rows at a time stay in the processor's cache.
    let parts: Vec<Mutex<Vec<Vec<(f32, u32)>>>> = (0..4).map(|_| Mutex::default()).collect();
    each(4, 4, |t| {
        let (a, z) = (from + (to - from) * t / 4, from + (to - from) * (t + 1) / 4);
        let mut mine: Vec<(f32, Vec<(f32, u32)>)> = qs.iter().map(|_| (f32::MIN, Vec::with_capacity(400))).collect();
        for at in (a..z).step_by(64) {
            for (q, (least, top)) in qs.iter().zip(&mut mine) {
                for i in at..(at + 64).min(z) {
                    let d = dot(q, v.row(i));
                    if d > *least { top.push((d, i as u32)); }
                }
                if top.len() >= 300 {
                    *top = best(std::mem::take(top), 100);
                    *least = top[99].0;
                }
            }
        }
        *parts[t].lock().unwrap() = mine.into_iter().map(|x| best(x.1, 100)).collect();
        Ok(())
    })?;
    let mut parts: Vec<_> = parts.into_iter().map(|p| p.into_inner().unwrap()).collect();
    Ok((0..qs.len()).map(|i| best(parts.iter_mut().flat_map(|p| std::mem::take(&mut p[i])).collect(), 100)).collect())
}

struct Bits { words: usize, bits: Vec<u64>, f: Vec<[f32; 2]> }

/// kind 0: plain signs; 1: signs without the average; 2: turned, with factors
fn make(v: &Rows, c: &rq::Codec, kind: u8, from: usize, to: usize) -> Result<Bits> {
    let words = v.dims.div_ceil(64);
    let parts: Vec<Mutex<(Vec<u64>, Vec<[f32; 2]>)>> = (0..(to - from).div_ceil(1_000)).map(|_| Mutex::default()).collect();
    each(parts.len(), 4, |b| {
        let mut p = parts[b].lock().unwrap();
        for i in from + b * 1_000..(from + (b + 1) * 1_000).min(to) {
            let mut w = vec![0u64; words];
            let r = v.row(i);
            let f = match kind {
                0 => c.one(r, &mut w),
                1 => c.one(&r.iter().zip(&c.centre).map(|(x, m)| x - m).collect::<Vec<_>>(), &mut w),
                _ => c.one(&c.turn(r), &mut w),
            };
            p.0.extend(w);
            p.1.push(f);
        }
        Ok(())
    })?;
    let mut out = Bits { words, bits: vec![], f: vec![] };
    for p in parts { let p = p.into_inner().unwrap(); out.bits.extend(p.0); out.f.extend(p.1); }
    Ok(out)
}

/// The nearest `glance` by bits, then by estimate: (estimate, place), nearest first.
fn twice(b: &Bits, a: &rq::Asked, glance: usize) -> Vec<(f32, u32)> {
    let mut x: Vec<(f32, u32)> = rq::nearest(&b.bits, b.words, &a.bits, glance).into_iter().map(|(_, i)| (rq::near_one(a, &b.bits[i as usize * b.words..(i as usize + 1) * b.words], b.f[i as usize]), i)).collect();
    x.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    x
}

/// What one way hands over from one set: (its own score, row, exact product, product with 16-bit numbers)
type Given = Vec<(f32, u32, f32, f32)>;

struct Book { lists: Vec<HashMap<String, Given>> }

impl Book {
    fn put(&mut self, q: usize, way: &str, x: Given) { self.lists[q].entry(way.to_string()).or_default().extend(x); }
}

fn give(v: &Rows, q: &[f32], set: usize, x: &[(f32, u32)], k: usize, half: bool) -> Given {
    let mut room = vec![f16::ZERO; v.dims];
    let mut back = vec![0f32; v.dims];
    x.iter().take(k).map(|(s, i)| {
        let r = v.row(*i as usize);
        let h = if half { room.convert_from_f32_slice(r); room.convert_to_f32_slice(&mut back); dot(q, &back) } else { 0.0 };
        (*s, (set * ROWS) as u32 + i, dot(q, r), h)
    }).collect()
}

type Found = Vec<Vec<(f32, u32)>>;

struct Finished { hundred: Found, half: Option<Found> }

/// The best 100 of a way that hands over its `k` best of all sets together. With 16-bit numbers the order comes from them, the
/// score written down stays the exact one.
fn finish(book: &Book, way: &str, k: usize, half: bool) -> Finished {
    let of = |x: &Given, h: bool| -> Vec<(f32, u32)> {
        let mut x = x.clone();
        x.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        x.truncate(k);
        x.sort_unstable_by(|a, b| if h { b.3.total_cmp(&a.3) } else { b.2.total_cmp(&a.2) }.then(a.1.cmp(&b.1)));
        x.truncate(100);
        x.into_iter().map(|p| (p.2, p.1)).collect()
    };
    Finished { hundred: book.lists.iter().map(|l| of(&l[way], false)).collect(), half: half.then(|| book.lists.iter().map(|l| of(&l[way], true)).collect()) }
}

/// Two products closer than this are a tie: neither a loss nor a gain.
const TIE: f32 = 1e-6;

struct Facts<'a> { truth: &'a Found, today: Option<&'a Found>, judged: &'a [Vec<u32>], ids: &'a [String], counts: &'a [bool] }

/// Counts for the log, each as [half for choosing, half for reporting]; the questions that lost something go to out/lost.jsonl.
/// A handed-over passage is right when its exact product reaches the 100th best (the 10th best), so that ties do not count.
fn tell(what: &str, way: &str, k: usize, found: &Found, f: &Facts) -> [f64; 2] {
    let (mut n, mut share, mut worst, mut ten) = ([0f64; 2], [0f64; 2], [1f64; 2], [0f64; 2]);
    let (mut home_n, mut home) = (0f64, 0f64);
    let (mut judged, mut lost, mut lost_today, mut outside, mut lost_ten, mut names) = ([0usize; 2], [0usize; 2], [0usize; 2], [0usize; 2], [0usize; 2], Vec::new());
    for i in 0..found.len() {
        let h = i % 2;
        let t = &f.truth[i];
        let (full, least) = (t.len().min(100), t[t.len().min(100) - 1].0);
        let least_ten = t[t.len().min(10) - 1].0;
        let s = found[i].iter().filter(|p| p.0 >= least - TIE).count().min(full) as f64 / full as f64;
        n[h] += 1.0;
        share[h] += s;
        worst[h] = worst[h].min(s);
        ten[h] += found[i].iter().take(10).filter(|p| p.0 >= least_ten - TIE).count() as f64 / t.len().min(10) as f64;
        if !f.counts[i] { continue; }
        home_n += 1.0;
        home += s;
        let mut gone = false;
        let in_list = |l: &[(f32, u32)], p: u32| l.iter().any(|x| x.1 == p);
        for p in &f.judged[i] {
            let exact = t.iter().find(|x| x.1 == *p).map(|x| x.0);
            if let Some(e) = exact {
                judged[h] += 1;
                if e > least + TIE && !in_list(&found[i], *p) { lost[h] += 1; gone = true; }
                if e > least_ten + TIE && !in_list(&found[i][..found[i].len().min(10)], *p) { lost_ten[h] += 1; gone = true; }
            }
            if f.today.is_some_and(|x| in_list(&x[i], *p)) && !in_list(&found[i], *p) && exact.is_none_or(|e| e > least + TIE) {
                lost_today[h] += 1;
                outside[h] += usize::from(exact.is_none());
                gone = true;
            }
        }
        if gone { names.push(f.ids[i].clone()); }
    }
    let r = |x: f64| (x * 1e5).round() / 1e5;
    let part = |x: [f64; 2]| [r(x[0] / n[0]), r(x[1] / n[1])];
    say(json!({"step": "found", "data": what, "way": way, "k": k, "questions": found.len(), "share": part(share), "share_of_all": r((share[0] + share[1]) / (n[0] + n[1])), "share_where_judged": r(home / f64::max(home_n, 1.0)), "worst": worst, "ten": part(ten), "judged": judged, "lost": lost, "lost_that_3000_finds": lost_today, "of_these_outside_the_exact_100": outside, "lost_from_ten": lost_ten}));
    if !names.is_empty() {
        use std::io::Write;
        if let Ok(mut o) = std::fs::OpenOptions::new().create(true).append(true).open("out/lost.jsonl") { let _ = writeln!(o, "{}", json!({"data": what, "way": way, "k": k, "questions": names})); }
    }
    part(share)
}

fn write(path: &str, x: &Found) -> Result<()> {
    Ok(std::fs::write(path, x.iter().flat_map(|l| (0..100).map(|i| l.get(i).map_or(u32::MAX, |p| p.1))).flat_map(u32::to_le_bytes).collect::<Vec<u8>>())?)
}

fn write_scores(path: &str, x: &Found) -> Result<()> {
    Ok(std::fs::write(path, x.iter().flatten().flat_map(|p| [p.0.to_le_bytes(), p.1.to_le_bytes()]).flatten().collect::<Vec<u8>>())?)
}

fn read_scores(path: &str) -> Result<Found> {
    let all: Vec<(f32, u32)> = std::fs::read(path)?.chunks_exact(8).map(|b| (f32::from_le_bytes(b[..4].try_into().unwrap()), u32::from_le_bytes(b[4..].try_into().unwrap()))).collect();
    Ok(all.chunks_exact(100).map(<[(f32, u32)]>::to_vec).collect())
}

struct Ask { q: Vec<Vec<f32>>, ids: Vec<String>, home: Vec<usize>, judged: Vec<Vec<u32>> }

/// QUESTIONS: a file of vectors in the order of FACTS (lines with id, home, judged [set, row]).
fn ask(q: &str, facts: &str, dims: usize) -> Result<Ask> {
    let v = Rows::open(q, dims)?;
    let mut a = Ask { q: (0..v.len()).map(|i| v.row(i).to_vec()).collect(), ids: vec![], home: vec![], judged: vec![] };
    for line in std::fs::read_to_string(facts)?.lines() {
        let x: Value = serde_json::from_str(line)?;
        a.ids.push(x["id"].as_str().unwrap().to_string());
        a.home.push(x["home"].as_u64().unwrap() as usize);
        a.judged.push(x["judged"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as usize * ROWS + p[1].as_u64().unwrap() as usize) as u32).collect());
    }
    ensure!(a.q.len() == a.ids.len(), "questions and facts differ: {} {}", a.q.len(), a.ids.len());
    Ok(a)
}

const FINAL: [(&str, usize); 17] = [("signs", 1500), ("signs", 3000), ("average", 1000), ("average", 1500), ("average", 3000), ("codes", 300), ("codes", 500), ("codes", 1000), ("codes g3000", 500), ("then 2 bits", 100), ("then 2 bits", 150), ("then 2 bits", 300), ("then 4 bits", 100), ("then 4 bits", 150), ("then 4 bits", 200), ("then 5 bits", 150), ("then 8 bits", 100)];

fn main() -> Result<()> {
    let a = args();
    let (what, dims) = (a[1].clone(), num(&a, 2, 1536));
    let all = ask(&a[3], &a[4], dims)?;
    let sets: usize = num(&a, 5, 1);
    match a[0].as_str() {
        // whole NAME DIMS QUESTIONS FACTS SETS: every way over 1 and over SETS sets; lists for the evidence test go to lists/
        "whole" => {
            let mut book = Book { lists: all.q.iter().map(|_| HashMap::new()).collect() };
            let mut truth: Vec<Vec<(f32, u32)>> = vec![vec![]; all.q.len()];
            std::fs::create_dir_all("lists")?;
            let tiers = [2u32, 4, 5, 8];
            for s in 0..sets {
                let start = Instant::now();
                let v = Rows::open(&format!("set{s}/v.f32"), dims)?;
                let n = v.len();
                let own = exact(&v, &all.q, 0, n)?;
                write_scores(&format!("lists/scores{s}"), &own)?;
                for (t, e) in truth.iter_mut().zip(own) {
                    t.extend(e.into_iter().map(|x| (x.0, x.1 + (s * ROWS) as u32)));
                    *t = best(std::mem::take(t), 100);
                }
                let c = rq::Codec::new(rq::Codec::mean(dims, (0..n).step_by(10).map(|i| v.row(i))));
                let kinds: Vec<Bits> = (0..3).map(|k| make(&v, &c, k, 0, n)).collect::<Result<_>>()?;
                let ready = start.elapsed().as_secs_f64();
                let new = Mutex::new(Vec::new());
                each(all.q.len(), 4, |i| {
                    let q = &all.q[i];
                    let sign = |x: &[f32]| { let mut w = vec![0u64; kinds[0].words]; c.one(x, &mut w); w };
                    let by = |k: usize, own: &[u64], n: usize| -> Vec<(f32, u32)> { rq::nearest(&kinds[k].bits, kinds[k].words, own, n).into_iter().map(|x| (x.0 as f32, x.1)).collect() };
                    let mut out: Vec<(String, Given)> = Vec::new();
                    out.push(("signs".into(), give(&v, q, s, &by(0, &sign(q), 3000), 3000, false)));
                    out.push(("average".into(), give(&v, q, s, &by(1, &sign(&q.iter().zip(&c.centre).map(|(x, m)| x - m).collect::<Vec<_>>()), 3000), 3000, false)));
                    let asked = c.ask(q);
                    let two = twice(&kinds[2], &asked, 6000);
                    out.push(("codes".into(), give(&v, q, s, &two, 1000, true)));
                    out.push(("codes g3000".into(), give(&v, q, s, &twice(&kinds[2], &asked, 3000), 500, false)));
                    let mut code = vec![0u8; dims];
                    let middle: Vec<u32> = two.iter().take(if sets > 1 { 1000 } else { 2000 }).map(|x| x.1).collect();
                    let turned: Vec<Vec<f32>> = middle.iter().map(|p| c.turn(v.row(*p as usize))).collect();
                    for b in tiers {
                        let mut x: Vec<(f32, u32)> = middle.iter().zip(&turned).map(|(p, t)| { let f = c.more(t, b, &mut code); (rq::near_more(&asked, &code, b, f), *p) }).collect();
                        x.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        out.push((format!("then {b} bits"), give(&v, q, s, &x, 300, b == 4)));
                    }
                    new.lock().unwrap().push((i, out));
                    Ok(())
                })?;
                for (i, out) in new.into_inner().unwrap() { for (w, g) in out { book.put(i, &w, g); } }
                say(json!({"step": "set done", "data": what, "set": s, "rows": n, "exact_and_codes_s": ready.round(), "seconds": start.elapsed().as_secs_f64().round(), "memory": memory()}));
                if s != 0 && s + 1 != sets { continue; }
                let so_far = s + 1;
                let name = format!("{what}, {so_far} set(s)");
                let counts: Vec<bool> = all.home.iter().map(|h| *h < so_far).collect();
                let judged: Vec<Vec<u32>> = all.judged.iter().map(|j| j.iter().copied().filter(|p| (*p as usize) < so_far * ROWS).collect()).collect();
                write(&format!("lists/{so_far} exact"), &truth)?;
                write_scores(&format!("lists/{so_far} exact scores"), &truth)?;
                let today = finish(&book, "signs", 3000, false).hundred;
                write_scores(&format!("lists/{so_far} today scores"), &today)?;
                let facts = Facts { truth: &truth, today: Some(&today), judged: &judged, ids: &all.ids, counts: &counts };
                tell(&name, "exact against itself", 100, &truth, &facts);
                for (way, k) in FINAL {
                    let half = way == "codes" || way == "then 4 bits";
                    let r = finish(&book, way, k, half);
                    tell(&name, way, k, &r.hundred, &facts);
                    write(&format!("lists/{so_far} {way} {k}"), &r.hundred)?;
                    if let Some(h) = r.half {
                        tell(&name, &format!("{way}, 16-bit last look"), k, &h, &facts);
                        write(&format!("lists/{so_far} {way} {k} half"), &h)?;
                    }
                }
            }
        }
        // small NAME DIMS QUESTIONS FACTS: each question of set 0 over a dataset of 1,000 and of 10,000 passages that holds its judged passage
        "small" => {
            let v = Rows::open("set0/v.f32", dims)?;
            for size in [1_000usize, 10_000] {
                let own: Vec<usize> = (0..all.q.len()).filter(|i| all.home[*i] == 0 && (all.judged[*i][0] as usize) < v.len()).collect();
                let done: Mutex<HashMap<usize, Vec<(String, usize, Vec<(f32, u32)>)>>> = Mutex::default();
                let slices: HashSet<usize> = own.iter().map(|i| all.judged[*i][0] as usize / size).collect();
                let slices: Vec<usize> = slices.into_iter().collect();
                each(slices.len(), 4, |x| {
                    let (from, to) = (slices[x] * size, (slices[x] + 1) * size);
                    let c = rq::Codec::new(rq::Codec::mean(dims, (from..to).map(|i| v.row(i))));
                    let kinds: Vec<Bits> = (0..3).map(|k| make(&v, &c, k, from, to)).collect::<Result<_>>()?;
                    for i in own.iter().copied().filter(|i| all.judged[*i][0] as usize / size == slices[x]) {
                        let q = &all.q[i];
                        let sign = |x: &[f32]| { let mut w = vec![0u64; kinds[0].words]; c.one(x, &mut w); w };
                        let last = |x: Vec<u32>| best(x.into_iter().map(|p| (dot(q, v.row(from + p as usize)), (from + p as usize) as u32)).collect(), 100);
                        let mut out = vec![("exact".to_string(), 0, last((0..size as u32).collect()))];
                        for k in [1500, 3000] { out.push(("signs".into(), k, last(rq::nearest(&kinds[0].bits, kinds[0].words, &sign(q), k).into_iter().map(|x| x.1).collect()))); }
                        let m = sign(&q.iter().zip(&c.centre).map(|(x, m)| x - m).collect::<Vec<_>>());
                        out.push(("average".into(), 1500, last(rq::nearest(&kinds[1].bits, kinds[1].words, &m, 1500).into_iter().map(|x| x.1).collect())));
                        let two = twice(&kinds[2], &c.ask(q), 6000);
                        for k in [300, 500, 1000] { out.push(("codes".into(), k, last(two.iter().take(k).map(|x| x.1).collect()))); }
                        done.lock().unwrap().insert(i, out);
                    }
                    Ok(())
                })?;
                let done = done.into_inner().unwrap();
                let pick = |w: usize| -> Found { own.iter().map(|i| done[i][w].2.clone()).collect() };
                let (t, today) = (pick(0), pick(2));
                let judged: Vec<Vec<u32>> = own.iter().map(|i| all.judged[*i].clone()).collect();
                let ids: Vec<String> = own.iter().map(|i| all.ids[*i].clone()).collect();
                for w in 1..done[&own[0]].len() {
                    let (way, k, _) = &done[&own[0]][w];
                    tell(&format!("{what}, datasets of {size}"), way, *k, &pick(w), &Facts { truth: &t, today: Some(&today), judged: &judged, ids: &ids, counts: &vec![true; own.len()] });
                }
            }
        }
        // drift NAME DIMS QUESTIONS FACTS 1 [OTHER VECTORS..]: the average taken from elsewhere
        "drift" => {
            let v = Rows::open("set0/v.f32", dims)?;
            let n = v.len();
            let (t, today) = (read_scores("lists/1 exact scores")?, read_scores("lists/1 today scores")?);
            let counts: Vec<bool> = all.home.iter().map(|h| *h == 0).collect();
            let judged: Vec<Vec<u32>> = all.judged.iter().map(|j| j.iter().copied().filter(|p| (*p as usize) < ROWS).collect()).collect();
            let mut centres: Vec<(String, Vec<f32>)> = vec![("all rows".into(), rq::Codec::mean(dims, (0..n).step_by(10).map(|i| v.row(i)))), ("first 1,000".into(), rq::Codec::mean(dims, (0..1000).map(|i| v.row(i)))), ("first 20,000".into(), rq::Codec::mean(dims, (0..20_000).map(|i| v.row(i))))];
            // One narrow subject: the 1,000 (20,000) rows nearest to one passage.
            for (k, seed) in [(1_000usize, 77_777usize), (20_000, 77_777), (1_000, 400_001)] {
                let one = v.row(seed % n).to_vec();
                let near = best((0..n).map(|i| (dot(&one, v.row(i)), i as u32)).collect(), k);
                centres.push((format!("one subject, {k} rows, no {seed}"), rq::Codec::mean(dims, near.iter().map(|x| v.row(x.1 as usize)))));
            }
            for p in a.iter().skip(6) {
                let o = Rows::open(p, dims)?;
                centres.push((format!("other data: {}", p.rsplit('/').next().unwrap()), rq::Codec::mean(dims, (0..o.len()).map(|i| o.row(i)))));
            }
            centres.push(("none".into(), vec![0.0; dims]));
            for (name, centre) in centres {
                let c = rq::Codec::new(centre);
                let b = make(&v, &c, 2, 0, n)?;
                let out: Vec<Mutex<Vec<(f32, u32)>>> = all.q.iter().map(|_| Mutex::default()).collect();
                each(all.q.len(), 4, |i| { *out[i].lock().unwrap() = twice(&b, &c.ask(&all.q[i]), 6000).into_iter().take(1000).map(|x| (dot(&all.q[i], v.row(x.1 as usize)), x.1)).collect(); Ok(()) })?;
                for k in [300usize, 500, 1000] {
                    let f: Found = out.iter().map(|x| best(x.lock().unwrap().iter().take(k).copied().collect(), 100)).collect();
                    tell(&format!("{what}, average from {name}"), "codes", k, &f, &Facts { truth: &t, today: Some(&today), judged: &judged, ids: &all.ids, counts: &counts });
                }
            }
        }
        // faults NAME DIMS QUESTIONS FACTS: mistakes made on purpose; each must show as a loss
        "faults" => {
            let (v, w) = (Rows::open("set0/v.f32", dims)?, Rows::open("set1/v.f32", dims)?);
            let n = v.len();
            let (t, today) = (read_scores("lists/1 exact scores")?, read_scores("lists/1 today scores")?);
            let counts: Vec<bool> = all.home.iter().map(|h| *h == 0).collect();
            let judged: Vec<Vec<u32>> = all.judged.iter().map(|j| j.iter().copied().filter(|p| (*p as usize) < ROWS).collect()).collect();
            let facts = Facts { truth: &t, today: Some(&today), judged: &judged, ids: &all.ids, counts: &counts };
            let c = rq::Codec::new(rq::Codec::mean(dims, (0..n).step_by(10).map(|i| v.row(i))));
            let wrong = rq::Codec::new(vec![0.0; dims]);
            let good = make(&v, &c, 2, 0, n)?;
            let other = make(&w, &c, 2, 0, n)?;
            let bits = good.words;
            let mut base = [0f64; 2];
            for fault in ["none", "codes of 1% of the rows exchanged", "1% of the codes dropped", "question without the average", "codes of another set", "names of the results shifted by one", "100 results shuffled among questions"] {
                let mut b = Bits { words: bits, bits: good.bits.clone(), f: good.f.clone() };
                match fault {
                    "codes of 1% of the rows exchanged" => for i in (0..n - 50).step_by(100) { for j in 0..bits { b.bits.swap(i * bits + j, (i + 37) * bits + j); } b.f.swap(i, i + 37); },
                    "1% of the codes dropped" => for i in (0..n).step_by(100) { for j in 0..bits { b.bits[i * bits + j] = !good.bits[i * bits + j]; } b.f[i] = [1e9, 0.0]; },
                    "codes of another set" => b = Bits { words: bits, bits: other.bits.clone(), f: other.f.clone() },
                    _ => {}
                }
                let out: Vec<Mutex<Vec<(f32, u32)>>> = all.q.iter().map(|_| Mutex::default()).collect();
                each(all.q.len(), 4, |i| {
                    let asked = if fault == "question without the average" { wrong.ask(&all.q[i]) } else { c.ask(&all.q[i]) };
                    let shift = u32::from(fault == "names of the results shifted by one");
                    *out[i].lock().unwrap() = best(twice(&b, &asked, 6000).into_iter().take(500).map(|x| (x.1 + shift) % n as u32).map(|p| (dot(&all.q[i], v.row(p as usize)), p)).collect(), 100);
                    Ok(())
                })?;
                let mut f: Found = out.into_iter().map(|x| x.into_inner().unwrap()).collect();
                if fault == "100 results shuffled among questions" { for i in 0..100 { f.swap(i * 14, i * 14 + 7); }
                    for (i, l) in f.iter_mut().enumerate() { l.iter_mut().for_each(|p| p.0 = dot(&all.q[i], v.row(p.1 as usize))); } }
                let s = tell(&format!("{what}, planted fault: {fault}"), "codes", 500, &f, &facts);
                write(&format!("lists/fault {fault}"), &f)?;
                if fault == "none" { base = s; } else { say(json!({"step": "fault", "data": what, "fault": fault, "share_down_by": [base[0] - s[0], base[1] - s[1]], "caught": base[0] - s[0] > 0.0005 && base[1] - s[1] > 0.0005})); }
            }
        }
        _ => return Err(anyhow!("unknown")),
    }
    Ok(())
}
