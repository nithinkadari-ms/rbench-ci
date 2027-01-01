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

/// One more than the 100: whether the 100th is a tie is seen from the 101st.
const KEEP: usize = 101;

/// The exact best 101 of every question among the rows `from..to` of one set.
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
                    *top = best(std::mem::take(top), KEEP);
                    *least = top[KEEP - 1].0;
                }
            }
        }
        *parts[t].lock().unwrap() = mine.into_iter().map(|x| best(x.1, KEEP)).collect();
        Ok(())
    })?;
    let mut parts: Vec<_> = parts.into_iter().map(|p| p.into_inner().unwrap()).collect();
    Ok((0..qs.len()).map(|i| best(parts.iter_mut().flat_map(|p| std::mem::take(&mut p[i])).collect(), KEEP)).collect())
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

/// What one way hands over from one set: (its own score, row, exact product, cosine of the 16-bit numbers as Postgres takes it,
/// the estimate from the 1-bit copy)
type Given = Vec<(f32, u32, f32, f32, f32)>;

struct Book { lists: Vec<HashMap<String, Given>> }

impl Book {
    fn put(&mut self, q: usize, way: &str, x: Given) { self.lists[q].entry(way.to_string()).or_default().extend(x); }
    /// After each set: only what can still be handed over is kept. The middle step reads the 1,000 best estimates of all sets
    /// together, not 1,000 of each.
    fn trim(&mut self) {
        for l in &mut self.lists {
            for (way, keep) in [("signs", 3000), ("average", 3000), ("codes", MIDDLE), ("codes g3000", 500)] {
                let Some(x) = l.get_mut(way) else { continue };
                x.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                x.truncate(keep);
            }
            let Some(last) = l.get("codes").filter(|x| x.len() == MIDDLE).map(|x| x[MIDDLE - 1].4) else { continue };
            for (way, x) in l.iter_mut().filter(|x| x.0.starts_with("then")) {
                let _ = way;
                x.retain(|p| p.4 <= last);
            }
        }
    }
}

const MIDDLE: usize = 1000;

fn give(v: &Rows, q: &[f32], set: usize, x: &[(f32, u32)], k: usize, half: bool) -> Given {
    let mut room = vec![f16::ZERO; v.dims];
    let mut back = vec![0f32; v.dims];
    // Postgres gets the question in 16-bit numbers too, and divides by the lengths of what it holds.
    room.convert_from_f32_slice(q);
    let mut q16 = vec![0f32; v.dims];
    room.convert_to_f32_slice(&mut q16);
    x.iter().take(k).map(|(s, i)| {
        let r = v.row(*i as usize);
        let h = if half { room.convert_from_f32_slice(r); room.convert_to_f32_slice(&mut back); dot(&q16, &back) / dot(&back, &back).sqrt() } else { 0.0 };
        (*s, (set * ROWS) as u32 + i, dot(q, r), h, *s)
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

/// group: 0 the half for choosing, 1 the half for reporting, 2 questions never used before
struct Facts<'a> { group: &'a [usize], truth: &'a Found, today: Option<&'a Found>, judged: &'a [Vec<u32>], ids: &'a [String], counts: &'a [bool] }

/// Is the passage at `rank` (from 0) inside the best `n` beyond doubt? Counted by rank; a tie only when the first one outside is
/// as near as the width of a tie.
fn inside(t: &[(f32, u32)], rank: usize, n: usize) -> bool { rank < n && t.get(n).is_none_or(|next| t[rank].0 - next.0 > TIE) }

/// What the last call counted: judged passages lost from the 100 and from the best 10, for the planted faults.
static LAST: Mutex<Option<(usize, usize)>> = Mutex::new(None);

/// Counts for the log, one number a group; the questions that lost something go to out/lost.jsonl.
/// The share: a handed-over passage is right when its exact product reaches the 100th best (the 10th best).
fn tell(what: &str, way: &str, k: usize, found: &Found, f: &Facts) -> [f64; 3] {
    let (mut n, mut share, mut worst, mut ten) = ([0f64; 3], [0f64; 3], [1f64; 3], [0f64; 3]);
    let (mut judged, mut lost, mut lost_today, mut outside, mut judged_ten, mut lost_ten, mut names) = ([0usize; 3], [0usize; 3], [0usize; 3], [0usize; 3], [0usize; 3], [0usize; 3], Vec::new());
    for i in 0..found.len() {
        let h = f.group[i];
        let t = &f.truth[i];
        let (full, least) = (t.len().min(100), t[t.len().min(100) - 1].0);
        let least_ten = t[t.len().min(10) - 1].0;
        let s = found[i].iter().filter(|p| p.0 >= least - TIE).count().min(full) as f64 / full as f64;
        n[h] += 1.0;
        share[h] += s;
        worst[h] = worst[h].min(s);
        ten[h] += found[i].iter().take(10).filter(|p| p.0 >= least_ten - TIE).count() as f64 / t.len().min(10) as f64;
        if !f.counts[i] { continue; }
        let mut gone = false;
        let in_list = |l: &[(f32, u32)], p: u32| l.iter().any(|x| x.1 == p);
        for p in &f.judged[i] {
            let rank = t.iter().position(|x| x.1 == *p);
            let sure = rank.is_some_and(|r| inside(t, r, 100));
            if rank.is_some_and(|r| r < 100) { judged[h] += 1; }
            if sure && !in_list(&found[i], *p) { lost[h] += 1; gone = true; }
            if rank.is_some_and(|r| r < 10) { judged_ten[h] += 1; }
            if rank.is_some_and(|r| inside(t, r, 10)) && !in_list(&found[i][..found[i].len().min(10)], *p) { lost_ten[h] += 1; gone = true; }
            if f.today.is_some_and(|x| in_list(&x[i], *p)) && !in_list(&found[i], *p) && (sure || rank.is_none_or(|r| r >= 100)) {
                lost_today[h] += 1;
                outside[h] += usize::from(!sure);
                gone = true;
            }
        }
        if gone { names.push(f.ids[i].clone()); }
    }
    *LAST.lock().unwrap() = Some((lost.iter().sum(), lost_ten.iter().sum()));
    let r = |x: f64| (x * 1e5).round() / 1e5;
    let part = |x: [f64; 3]| [0usize, 1, 2].map(|h| if n[h] > 0.0 { r(x[h] / n[h]) } else { 0.0 });
    say(json!({"step": "found", "data": what, "way": way, "k": k, "questions": n, "share": part(share), "worst": worst, "ten": part(ten), "judged": judged, "lost": lost, "lost_that_3000_finds": lost_today, "of_these_outside_the_exact_100": outside, "judged_ten": judged_ten, "lost_from_ten": lost_ten}));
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

fn read_scores(path: &str, width: usize) -> Result<Found> {
    let all: Vec<(f32, u32)> = std::fs::read(path)?.chunks_exact(8).map(|b| (f32::from_le_bytes(b[..4].try_into().unwrap()), u32::from_le_bytes(b[4..].try_into().unwrap()))).collect();
    Ok(all.chunks_exact(width).map(<[(f32, u32)]>::to_vec).collect())
}

struct Ask { group: Vec<usize>, q: Vec<Vec<f32>>, ids: Vec<String>, home: Vec<usize>, judged: Vec<Vec<u32>> }

/// QUESTIONS: a file of vectors in the order of FACTS (lines with id, home, judged [set, row]).
fn ask(q: &str, facts: &str, dims: usize) -> Result<Ask> {
    let v = Rows::open(q, dims)?;
    let mut a = Ask { group: vec![], q: (0..v.len()).map(|i| v.row(i).to_vec()).collect(), ids: vec![], home: vec![], judged: vec![] };
    for line in std::fs::read_to_string(facts)?.lines() {
        let x: Value = serde_json::from_str(line)?;
        a.group.push(x["group"].as_u64().map_or(a.ids.len() % 2, |g| g as usize));
        a.ids.push(x["id"].as_str().unwrap().to_string());
        a.home.push(x["home"].as_u64().unwrap() as usize);
        a.judged.push(x["judged"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as usize * ROWS + p[1].as_u64().unwrap() as usize) as u32).collect());
    }
    ensure!(a.q.len() == a.ids.len(), "questions and facts differ: {} {}", a.q.len(), a.ids.len());
    Ok(a)
}

const FINAL: [(&str, usize); 18] = [("signs", 1500), ("signs", 3000), ("average", 1000), ("average", 1500), ("average", 3000), ("codes", 300), ("codes", 500), ("codes", 700), ("codes", 1000), ("codes g3000", 500), ("then 2 bits", 100), ("then 2 bits", 150), ("then 2 bits", 300), ("then 4 bits", 100), ("then 4 bits", 150), ("then 4 bits", 200), ("then 5 bits", 150), ("then 8 bits", 100)];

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
                    *t = best(std::mem::take(t), KEEP);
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
                    let middle: Vec<(f32, u32)> = two.iter().take(MIDDLE).copied().collect();
                    let turned: Vec<Vec<f32>> = middle.iter().map(|p| c.turn(v.row(p.1 as usize))).collect();
                    for b in tiers {
                        let x: Vec<(f32, u32)> = middle.iter().zip(&turned).map(|(p, t)| { let f = c.more(t, b, &mut code); (rq::near_more(&asked, &code, b, f), p.1) }).collect();
                        let mut g = give(&v, q, s, &x, MIDDLE, b == 4);
                        g.iter_mut().zip(&middle).for_each(|(g, p)| g.4 = p.0);
                        // More than 450 of one set cannot be among the 300 handed over, unless other sets take their places in the middle step.
                        g.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        g.truncate(if sets == 1 { 300 } else { 600 });
                        out.push((format!("then {b} bits"), g));
                    }
                    new.lock().unwrap().push((i, out));
                    Ok(())
                })?;
                for (i, out) in new.into_inner().unwrap() { for (w, g) in out { book.put(i, &w, g); } }
                book.trim();
                say(json!({"step": "set done", "data": what, "set": s, "rows": n, "exact_and_codes_s": ready.round(), "seconds": start.elapsed().as_secs_f64().round(), "memory": memory()}));
                if s != 0 && s + 1 != sets { continue; }
                let so_far = s + 1;
                let name = format!("{what}, {so_far} set(s)");
                                let judged: Vec<Vec<u32>> = all.judged.iter().map(|j| j.iter().copied().filter(|p| (*p as usize) < so_far * ROWS).collect()).collect();
                let counts: Vec<bool> = judged.iter().map(|j| !j.is_empty()).collect();
                write(&format!("lists/{so_far} exact"), &truth)?;
                write_scores(&format!("lists/{so_far} exact scores"), &truth)?;
                let today = finish(&book, "signs", 3000, false).hundred;
                write_scores(&format!("lists/{so_far} today scores"), &today)?;
                let facts = Facts { group: &all.group, truth: &truth, today: Some(&today), judged: &judged, ids: &all.ids, counts: &counts };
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
                        let mut out = vec![("exact".to_string(), 0, best((from..to).map(|p| (dot(q, v.row(p)), p as u32)).collect(), KEEP))];
                        for k in [1500, 3000] { out.push(("signs".into(), k, last(rq::nearest(&kinds[0].bits, kinds[0].words, &sign(q), k).into_iter().map(|x| x.1).collect()))); }
                        let m = sign(&q.iter().zip(&c.centre).map(|(x, m)| x - m).collect::<Vec<_>>());
                        out.push(("average".into(), 1500, last(rq::nearest(&kinds[1].bits, kinds[1].words, &m, 1500).into_iter().map(|x| x.1).collect())));
                        let two = twice(&kinds[2], &c.ask(q), 6000);
                        for k in [300, 500, 1000] { out.push(("codes".into(), k, last(two.iter().take(k).map(|x| x.1).collect()))); }
                        let asked = c.ask(q);
                        let mut code = vec![0u8; dims];
                        let mut four: Vec<(f32, u32)> = two.iter().take(MIDDLE).map(|x| { let f = c.more(&c.turn(v.row(from + x.1 as usize)), 4, &mut code); (rq::near_more(&asked, &code, 4, f), x.1) }).collect();
                        four.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        out.push(("then 4 bits".into(), 150, last(four.iter().take(150).map(|x| x.1).collect())));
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
                    tell(&format!("{what}, datasets of {size}"), way, *k, &pick(w), &Facts { group: &own.iter().map(|i| all.group[*i]).collect::<Vec<_>>(), truth: &t, today: Some(&today), judged: &judged, ids: &ids, counts: &vec![true; own.len()] });
                }
            }
        }
        // drift NAME DIMS QUESTIONS FACTS 1 [OTHER VECTORS..]: the average taken from elsewhere
        "drift" => {
            let v = Rows::open("set0/v.f32", dims)?;
            let n = v.len();
            let (t, today) = (read_scores("lists/1 exact scores", KEEP)?, read_scores("lists/1 today scores", 100)?);
                        let judged: Vec<Vec<u32>> = all.judged.iter().map(|j| j.iter().copied().filter(|p| (*p as usize) < ROWS).collect()).collect();
                let counts: Vec<bool> = judged.iter().map(|j| !j.is_empty()).collect();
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
                    tell(&format!("{what}, average from {name}"), "codes", k, &f, &Facts { group: &all.group, truth: &t, today: Some(&today), judged: &judged, ids: &all.ids, counts: &counts });
                }
            }
        }
        // cross NAME DIMS QUESTIONS FACTS: questions that lie far from the rows (texts asked of pictures). The questions get an average of
        // their own, taken from the half for choosing; the part of the product that this leaves out is kept exactly, one number a row.
        "cross" => {
            let v = Rows::open("set0/v.f32", dims)?;
            let n = v.len();
            let (t, today) = (read_scores("lists/1 exact scores", KEEP)?, read_scores("lists/1 today scores", 100)?);
            let judged = all.judged.clone();
            let counts = vec![true; judged.len()];
            let facts = Facts { group: &all.group, truth: &t, today: Some(&today), judged: &judged, ids: &all.ids, counts: &counts };
            let c = rq::Codec::new(rq::Codec::mean(dims, (0..n).step_by(10).map(|i| v.row(i))));
            let asked = rq::Codec::mean(dims, all.q.iter().zip(&all.group).filter(|x| *x.1 == 0).map(|x| x.0.as_slice()));
            let far: f32 = asked.iter().zip(&c.centre).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
            say(json!({"step": "averages", "data": what, "between_questions_and_rows": far}));
            let plain = make(&v, &c, 2, 0, n)?;
            let ours = rq::Codec::new(asked.clone());
            let mut own = Bits { words: plain.words, bits: plain.bits.clone(), f: plain.f.clone() };
            for (i, f) in own.f.iter_mut().enumerate() { f[0] = -2.0 * (dot(v.row(i), &asked) - dot(&c.centre, &asked)); }
            for (name, b, codec, glance) in [("one average", &plain, &c, 6000), ("one average, all rows estimated", &plain, &c, n), ("an average for the questions", &own, &ours, 6000), ("an average for the questions, glance 12,000", &own, &ours, 12_000), ("an average for the questions, all rows estimated", &own, &ours, n)] {
                let out: Vec<Mutex<Vec<(f32, u32)>>> = all.q.iter().map(|_| Mutex::default()).collect();
                each(all.q.len(), 4, |i| { *out[i].lock().unwrap() = twice(b, &codec.ask(&all.q[i]), glance).into_iter().take(3000).map(|x| (dot(&all.q[i], v.row(x.1 as usize)), x.1)).collect(); Ok(()) })?;
                for k in [1000usize, 3000] {
                    let f: Found = out.iter().map(|x| best(x.lock().unwrap().iter().take(k).copied().collect(), 100)).collect();
                    tell(&format!("{what}, {name}"), "codes", k, &f, &facts);
                }
            }
        }
        // faults NAME DIMS QUESTIONS FACTS: mistakes made on purpose; each must show as a loss
        "faults" => {
            let (v, w) = (Rows::open("set0/v.f32", dims)?, Rows::open("set1/v.f32", dims)?);
            let n = v.len();
            let (t, today) = (read_scores("lists/1 exact scores", KEEP)?, read_scores("lists/1 today scores", 100)?);
                        let judged: Vec<Vec<u32>> = all.judged.iter().map(|j| j.iter().copied().filter(|p| (*p as usize) < ROWS).collect()).collect();
                let counts: Vec<bool> = judged.iter().map(|j| !j.is_empty()).collect();
            let facts = Facts { group: &all.group, truth: &t, today: Some(&today), judged: &judged, ids: &all.ids, counts: &counts };
            let c = rq::Codec::new(rq::Codec::mean(dims, (0..n).step_by(10).map(|i| v.row(i))));
            let wrong = rq::Codec::new(vec![0.0; dims]);
            let good = make(&v, &c, 2, 0, n)?;
            let other = make(&w, &c, 2, 0, n)?;
            let bits = good.words;
            // First the counters themselves: from the exact answer exactly five judged passages are taken out of the 100, one of them the
            // last that counts, and five out of the best 10.
            for (what_goes, places, expect) in [("5 judged passages taken out of the 100", 10..100usize, [5usize, 0]), ("5 judged passages taken out of the best 10", 0..10, [5, 5])] {
                let mut f: Found = t.iter().map(|x| x[..100].to_vec()).collect();
                let mut cases: Vec<(usize, usize)> = (0..f.len()).flat_map(|i| judged[i].iter().filter_map(|p| Some((i, t[i].iter().position(|x| x.1 == *p)?))).collect::<Vec<_>>()).filter(|(i, r)| places.contains(r) && inside(&t[*i], *r, if places.end == 10 { 10 } else { 100 })).collect();
                cases.sort_by_key(|c| std::cmp::Reverse(c.1));
                let mut seen = HashSet::new();
                cases.retain(|c| seen.insert(c.0));
                cases.truncate(5);
                for (i, r) in &cases { let gone = t[*i][*r].1; f[*i].retain(|x| x.1 != gone); }
                let name = format!("{what}, planted fault: {what_goes}");
                let (lost, ten) = { tell(&name, "exact", 100, &f, &facts); LAST.lock().unwrap().unwrap() };
                say(json!({"step": "fault", "data": what, "fault": what_goes, "ranks": cases.iter().map(|c| c.1 + 1).collect::<Vec<_>>(), "lost": lost, "lost_from_ten": ten, "caught": ([lost, ten] == expect)}));
                if places.end == 100 { write("lists/fault five removed", &f)?; }
            }
            let mut four = vec![vec![0u8; 0]; 0];
            let mut four_f = Vec::new();
            {
                let rows: Vec<Mutex<(Vec<u8>, [f32; 2])>> = (0..n).map(|_| Mutex::new((vec![], [0.0; 2]))).collect();
                each(n.div_ceil(1000), 4, |b| {
                    let mut code = vec![0u8; dims];
                    for i in b * 1000..((b + 1) * 1000).min(n) { let f = c.more(&c.turn(v.row(i)), 4, &mut code); *rows[i].lock().unwrap() = (rq::pack4(&code), f); }
                    Ok(())
                })?;
                for r in rows { let (x, f) = r.into_inner().unwrap(); four.push(x); four_f.push(f); }
            }
            let plain = make(&v, &c, 0, 0, n)?;
            for (path, k) in [("codes", 1000usize), ("signs", 3000), ("then 4 bits", 150)] {
                let mut base = [0f64; 3];
                for fault in ["none", "copies of 1% of the rows exchanged", "1% of the copies dropped", "question without the average", "copies of another set", "names of the results shifted by one", "100 results shuffled among questions"] {
                    if path != "codes" && !matches!(fault, "none" | "copies of 1% of the rows exchanged" | "names of the results shifted by one") { continue; }
                    let from = if path == "signs" { &plain } else { &good };
                    let mut b = Bits { words: bits, bits: from.bits.clone(), f: from.f.clone() };
                    let swap = fault == "copies of 1% of the rows exchanged";
                    match fault {
                        "copies of 1% of the rows exchanged" if path != "then 4 bits" => for i in (0..n - 50).step_by(100) { for j in 0..bits { b.bits.swap(i * bits + j, (i + 37) * bits + j); } b.f.swap(i, i + 37); },
                        "1% of the copies dropped" => for i in (0..n).step_by(100) { for j in 0..bits { b.bits[i * bits + j] = !from.bits[i * bits + j]; } b.f[i] = [1e9, 0.0]; },
                        "copies of another set" => b = Bits { words: bits, bits: other.bits.clone(), f: other.f.clone() },
                        _ => {}
                    }
                    // With 4 bits the fault sits in the 4-bit copies alone: two rows of every hundred carry each other's.
                    let place = |i: usize| if swap && i % 100 == 0 && i + 37 < n { i + 37 } else if swap && i % 100 == 37 { i - 37 } else { i };
                    let out: Vec<Mutex<Vec<(f32, u32)>>> = all.q.iter().map(|_| Mutex::default()).collect();
                    each(all.q.len(), 4, |i| {
                        let q = &all.q[i];
                        let asked = if fault == "question without the average" { wrong.ask(q) } else { c.ask(q) };
                        let shift = u32::from(fault == "names of the results shifted by one");
                        let handed: Vec<(f32, u32)> = match path {
                            "signs" => { let mut w = vec![0u64; bits]; c.one(q, &mut w); rq::nearest(&b.bits, bits, &w, k).into_iter().map(|x| (x.0 as f32, x.1)).collect() }
                            "codes" => twice(&b, &asked, 6000).into_iter().take(k).collect(),
                            _ => { let mut room = Vec::new(); let mut x: Vec<(f32, u32)> = twice(&b, &asked, 6000).into_iter().take(MIDDLE).map(|x| { let p = place(x.1 as usize); (rq::near_packed4(&asked, &four[p], four_f[p], &mut room), x.1) }).collect(); x.sort_unstable_by(|a, b| a.0.total_cmp(&b.0)); x.truncate(k); x }
                        };
                        *out[i].lock().unwrap() = best(handed.into_iter().map(|x| (x.1 + shift) % n as u32).map(|p| (dot(q, v.row(p as usize)), p)).collect(), 100);
                        Ok(())
                    })?;
                    let mut f: Found = out.into_iter().map(|x| x.into_inner().unwrap()).collect();
                    if fault == "100 results shuffled among questions" { for i in 0..100 { f.swap(i * 14, i * 14 + 7); }
                        for (i, l) in f.iter_mut().enumerate() { l.iter_mut().for_each(|p| p.0 = dot(&all.q[i], v.row(p.1 as usize))); } }
                    let s = tell(&format!("{what}, planted fault: {fault}"), path, k, &f, &facts);
                    if path == "codes" { write(&format!("lists/fault {fault}"), &f)?; }
                    if fault == "none" { base = s; } else { say(json!({"step": "fault", "data": what, "path": path, "fault": fault, "share_down_by": [base[0] - s[0], base[1] - s[1]], "caught": base[0] - s[0] > 0.0005 && base[1] - s[1] > 0.0005})); }
                }
            }
        }
        #[cfg(feature = "tq")]
        "tq" => tq::run(&what, dims, &all, sets)?,
        _ => return Err(anyhow!("unknown")),
    }
    Ok(())
}

#[cfg(feature = "tq")]
mod tq;
