//! Ways of running the same scan, taken from Qdrant as ideas (no line of its code): instructions chosen when the program runs; the scan of
//! one search divided over the free processors; all question vectors of a search in one pass over the copies; and, beyond Qdrant, one pass
//! for several waiting searches. The candidates must be the same to the last bit in every way.
use super::*;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

/// Rows looked at together for all questions of a pass: 196 KB of copies.
const CHUNK: usize = 1_024;
/// What one processor takes at a time.
const PART: usize = 16 * CHUNK;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kernel { Plain, V3, V4 }

#[inline(always)]
fn far_plain(codes: &[u64], own: &[u64; WORDS], out: &mut [u16]) {
    for (c, o) in codes.chunks_exact(WORDS).zip(out) {
        let c: &[u64; WORDS] = c.try_into().unwrap();
        let mut d = 0u32;
        for i in 0..WORDS { d += (c[i] ^ own[i]).count_ones(); }
        *o = d as u16;
    }
}

#[inline(always)]
fn near_plain(q: &rq::Asked, rows: &[(u16, u32)], h: &Held, out: &mut Vec<(f32, u32)>) {
    out.extend(rows.iter().map(|(_, p)| { let p = *p as usize; (rq::near_one(q, &h.bits[p * WORDS..(p + 1) * WORDS], h.f[p]), h.rows[p]) }));
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2,lzcnt,fma")]
    pub fn far_v3(codes: &[u64], own: &[u64; WORDS], out: &mut [u16]) { far_plain(codes, own, out) }
    #[target_feature(enable = "avx512f,avx512vpopcntdq")]
    pub fn far_v4(codes: &[u64], own: &[u64; WORDS], out: &mut [u16]) {
        let at = |p: &[u64], i: usize| unsafe { _mm512_loadu_si512(p[i * 8..i * 8 + 8].as_ptr().cast()) };
        let q = [at(own, 0), at(own, 1), at(own, 2)];
        for (c, o) in codes.chunks_exact(WORDS).zip(out) {
            let d = |i: usize| _mm512_popcnt_epi64(_mm512_xor_si512(at(c, i), q[i]));
            *o = _mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_add_epi64(d(0), d(1)), d(2))) as u16;
        }
    }

    /// The sum of the question's numbers whose bit is set, 16 numbers a step: in place of 192 look-ups in a table of 196 KB.
    #[target_feature(enable = "avx512f")]
    pub fn sum_v4(turned: &[f32], bits: &[u64]) -> f32 {
        let mut s = [_mm512_setzero_ps(); 4];
        for (w, q) in bits.iter().zip(turned.chunks_exact(64)) {
            for i in 0..4 {
                let x = unsafe { _mm512_loadu_ps(q[i * 16..i * 16 + 16].as_ptr()) };
                s[i] = _mm512_mask_add_ps(s[i], (w >> (16 * i)) as u16, s[i], x);
            }
        }
        _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])))
    }

    static LANES: [[u32; 8]; 256] = { let mut t = [[0u32; 8]; 256]; let mut i = 0; while i < 256 { let mut b = 0; while b < 8 { if i >> b & 1 == 1 { t[i][b] = u32::MAX; } b += 1; } i += 1; } t };

    #[target_feature(enable = "avx2")]
    pub fn sum_v3(turned: &[f32], bits: &[u64]) -> f32 {
        let mut s = [_mm256_setzero_ps(); 4];
        for (w, q) in bits.iter().zip(turned.chunks_exact(64)) {
            for (i, b) in w.to_le_bytes().into_iter().enumerate() {
                let (x, m) = unsafe { (_mm256_loadu_ps(q[i * 8..i * 8 + 8].as_ptr()), _mm256_loadu_ps(LANES[b as usize].as_ptr().cast())) };
                s[i & 3] = _mm256_add_ps(s[i & 3], _mm256_and_ps(x, m));
            }
        }
        let t = _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
        let mut o = [0f32; 8];
        unsafe { _mm256_storeu_ps(o.as_mut_ptr(), t) };
        o.iter().sum()
    }

    pub fn ahead(p: &[u64]) { for i in [0, 8, 16] { unsafe { _mm_prefetch::<_MM_HINT_T0>(p[i..].as_ptr().cast()) } } }
}

/// The same estimate as `near_one`, added up in another order: it may differ in the last bits.
fn near_fast(k: Kernel, q: &rq::Asked, rows: &[(u16, u32)], h: &Held, out: &mut Vec<(f32, u32)>) {
    #[cfg(target_arch = "x86_64")]
    if k != Kernel::Plain {
        let all: f32 = q.turned.iter().sum();
        let row = |p: u32| &h.bits[p as usize * WORDS..(p as usize + 1) * WORDS];
        for (i, (_, p)) in rows.iter().enumerate() {
            if let Some(n) = rows.get(i + 8) { x86::ahead(row(n.1)); }
            let s = unsafe { if k == Kernel::V4 { x86::sum_v4(&q.turned, row(*p)) } else { x86::sum_v3(&q.turned, row(*p)) } };
            let f = h.f[*p as usize];
            out.push((f[0] + q.far - 2.0 * f[1] * (2.0 * s - all), h.rows[*p as usize]));
        }
        return;
    }
    let _ = k;
    near_plain(q, rows, h, out);
}

fn kernel(name: &str) -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        let v3 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") && is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("lzcnt") && is_x86_feature_detected!("fma");
        let v4 = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vpopcntdq");
        match name { "best" if v4 => return Kernel::V4, "best" | "v3" if v3 => return Kernel::V3, _ => {} }
    }
    let _ = name;
    Kernel::Plain
}

fn far(k: Kernel, codes: &[u64], own: &[u64; WORDS], out: &mut [u16]) {
    match k {
        #[cfg(target_arch = "x86_64")]
        Kernel::V3 => unsafe { x86::far_v3(codes, own, out) },
        #[cfg(target_arch = "x86_64")]
        Kernel::V4 => unsafe { x86::far_v4(codes, own, out) },
        _ => far_plain(codes, own, out),
    }
}

/// The nearest `k` by bit distance, kept while the scan runs. Every row at or below `cut` has been counted, so the cut only falls and
/// the end is the same as sorting all rows by distance and place.
#[derive(Clone)]
struct Nearest { k: usize, cut: u16, count: Vec<u32>, kept: Vec<(u16, u32)> }

impl Nearest {
    fn new(k: usize, cut: u16) -> Self { Self { k, cut, count: vec![0; DIMS + 1], kept: Vec::new() } }
    #[inline]
    fn take(&mut self, from: u32, far: &[u16]) {
        for (at, block) in far.chunks(32).enumerate() {
            if !block.iter().fold(false, |any, d| any | (*d <= self.cut)) { continue; }
            for (i, d) in block.iter().enumerate() {
                if *d <= self.cut { self.count[*d as usize] += 1; self.kept.push((*d, from + (at * 32 + i) as u32)); }
            }
        }
        if self.kept.len() >= 3 * self.k { self.tighten(); }
    }
    fn tighten(&mut self) {
        let mut seen = 0usize;
        let cut = self.count.iter().position(|n| { seen += *n as usize; seen >= self.k }).unwrap_or(DIMS) as u16;
        let less = fault("cut") as u16;
        self.cut = self.cut.min(cut.saturating_sub(less));
        self.kept.retain(|x| x.0 <= self.cut);
    }
    fn join(&mut self, other: Nearest) {
        self.cut = self.cut.min(other.cut);
        self.count.iter_mut().zip(&other.count).for_each(|(a, b)| *a += b);
        self.kept.extend(other.kept);
        if self.kept.len() >= self.k + self.k / 2 { self.tighten(); }
    }
    fn done(mut self) -> Vec<(u16, u32)> {
        self.tighten();
        self.kept.sort_unstable();
        self.kept.truncate(self.k);
        self.kept
    }
}

/// Mistakes made on purpose (QD_FAULT), to see that the comparison finds them.
fn fault(name: &str) -> bool {
    static F: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var("QD_FAULT").unwrap_or_default()) == name
}

type Answer = Vec<Vec<Vec<(f32, u32)>>>;

/// One request to the scan: vectors x sets.
struct Req { asked: Vec<Vec<rq::Asked>>, out: Mutex<Option<Answer>>, ready: Condvar }

struct Lane { req: usize, vector: usize, set: usize, near: Mutex<Nearest>, found: Mutex<Vec<(f32, u32)>> }

/// One pass over the copies for one or more requests.
struct Pass { reqs: Vec<Arc<Req>>, lanes: Vec<Lane>, parts: Vec<(usize, usize, usize)>, owner: usize }

struct Running { pass: Arc<Pass>, part: usize, parts_left: usize, lane: usize, lanes_left: usize }

enum Item { Part(usize), Lane(usize) }

#[derive(Default)]
struct State { waiting: VecDeque<Arc<Req>>, running: Vec<Running>, over: bool }

/// split: a pass is divided over all free processors. share: so many waiting requests go into one pass.
#[derive(Clone, Copy)]
struct Plan { kernel: Kernel, glance: bool, split: bool, share: usize, keep: usize }

struct Scanner { all: Arc<Vec<Held>>, plan: Plan, state: Mutex<State>, wake: Condvar, passes: AtomicU64, asked: AtomicU64 }

impl Scanner {
    fn ask(&self, asked: Vec<Vec<rq::Asked>>) -> (Vec<Vec<rq::Asked>>, Answer) {
        let r = Arc::new(Req { asked, out: Mutex::new(None), ready: Condvar::new() });
        self.state.lock().unwrap().waiting.push_back(r.clone());
        self.wake.notify_one();
        let mut out = r.out.lock().unwrap();
        while out.is_none() { out = r.ready.wait(out).unwrap(); }
        let found = out.take().unwrap();
        drop(out);
        // The pass may hold its share for a moment longer.
        let mut r = r;
        let asked = loop { match Arc::try_unwrap(r) { Ok(x) => break x.asked, Err(x) => { r = x; std::thread::yield_now(); } } };
        (asked, found)
    }

    fn begin(&self, reqs: Vec<Arc<Req>>, owner: usize) -> Running {
        let mut lanes = Vec::new();
        for (i, r) in reqs.iter().enumerate() {
            for v in 0..r.asked.len() { for s in 0..self.all.len() { lanes.push(Lane { req: i, vector: v, set: s, near: Mutex::new(Nearest::new(GLANCE, DIMS as u16)), found: Mutex::default() }); } }
        }
        let parts: Vec<_> = self.all.iter().enumerate().flat_map(|(s, h)| (0..h.rows.len()).step_by(PART).map(move |a| (s, a, (a + PART).min(h.rows.len())))).collect();
        self.passes.fetch_add(1, Ordering::Relaxed);
        self.asked.fetch_add(reqs.len() as u64, Ordering::Relaxed);
        Running { part: 0, parts_left: parts.len(), lane: 0, lanes_left: lanes.len(), pass: Arc::new(Pass { reqs, lanes, parts, owner }) }
    }

    fn part(&self, p: &Pass, i: usize, far_room: &mut [u16]) {
        let (s, from, to) = p.parts[i];
        if fault("part") && i == 5 { return; }
        let h = &self.all[s];
        let lanes: Vec<&Lane> = p.lanes.iter().filter(|l| l.set == s).collect();
        let mut mine: Vec<(Nearest, &[u64; WORDS])> = lanes.iter().enumerate().map(|(n, l)| {
            let from = if fault("swap") { lanes[(n + 1) % lanes.len()] } else { *l };
            (Nearest::new(GLANCE, l.near.lock().unwrap().cut), p.reqs[from.req].asked[from.vector][s].bits.as_slice().try_into().unwrap())
        }).collect();
        for a in (from..to).step_by(CHUNK) {
            let z = (a + CHUNK).min(to);
            let codes = &h.bits[a * WORDS..z * WORDS];
            for (near, own) in &mut mine { far(self.plan.kernel, codes, own, &mut far_room[..z - a]); near.take(a as u32, &far_room[..z - a]); }
        }
        for (l, (near, _)) in lanes.iter().zip(mine) { l.near.lock().unwrap().join(near); }
    }

    fn lane(&self, p: &Pass, i: usize) {
        let l = &p.lanes[i];
        let near = std::mem::replace(&mut *l.near.lock().unwrap(), Nearest::new(0, 0)).done();
        let mut out = Vec::with_capacity(near.len());
        let asked = &p.reqs[l.req].asked[l.vector][l.set];
        if self.plan.glance { near_fast(self.plan.kernel, asked, &near, &self.all[l.set], &mut out) } else { near_plain(asked, &near, &self.all[l.set], &mut out) }
        cut_near(&mut out, self.plan.keep);
        *l.found.lock().unwrap() = out;
    }

    fn work(&self, me: usize) {
        let mut room = vec![0u16; CHUNK];
        let mut st = self.state.lock().unwrap();
        loop {
            let mut got = None;
            for r in &mut st.running {
                if !self.plan.split && r.pass.owner != me { continue; }
                if r.part < r.pass.parts.len() { got = Some((r.pass.clone(), Item::Part(r.part))); r.part += 1; break; }
                if r.parts_left == 0 && r.lane < r.pass.lanes.len() { got = Some((r.pass.clone(), Item::Lane(r.lane))); r.lane += 1; break; }
            }
            if let Some((p, item)) = got {
                drop(st);
                match item { Item::Part(i) => self.part(&p, i, &mut room), Item::Lane(i) => self.lane(&p, i) }
                st = self.state.lock().unwrap();
                let at = st.running.iter().position(|r| Arc::ptr_eq(&r.pass, &p)).unwrap();
                let r = &mut st.running[at];
                match item {
                    Item::Part(_) => { r.parts_left -= 1; if r.parts_left == 0 && self.plan.split { self.wake.notify_all(); } }
                    Item::Lane(_) => {
                        r.lanes_left -= 1;
                        if r.lanes_left == 0 {
                            st.running.swap_remove(at);
                            drop(st);
                            self.give_back(p);
                            st = self.state.lock().unwrap();
                        }
                    }
                }
            } else if let Some(first) = st.waiting.pop_front() {
                let mut reqs = vec![first];
                while reqs.len() < self.plan.share { let Some(r) = st.waiting.pop_front() else { break }; reqs.push(r); }
                let r = self.begin(reqs, me);
                st.running.push(r);
                if self.plan.split { self.wake.notify_all(); }
            } else if st.over { return; } else { st = self.wake.wait(st).unwrap(); }
        }
    }

    fn give_back(&self, p: Arc<Pass>) {
        let mut outs: Vec<Answer> = p.reqs.iter().map(|r| vec![vec![vec![]; self.all.len()]; r.asked.len()]).collect();
        for l in &p.lanes { outs[l.req][l.vector][l.set] = std::mem::take(&mut *l.found.lock().unwrap()); }
        let reqs = p.reqs.clone();
        drop(p);
        for (r, o) in reqs.into_iter().zip(outs) { *r.out.lock().unwrap() = Some(o); r.ready.notify_one(); }
    }
}

fn cut_near(x: &mut Vec<(f32, u32)>, k: usize) {
    let order = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    if x.len() > k { x.select_nth_unstable_by(k, order); x.truncate(k); }
}

/// The candidates of all sets together, as `search` makes them.
fn together(found: Vec<Vec<(f32, u32)>>, keep: usize) -> Vec<Near> {
    let order = |a: &Near, b: &Near| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2)));
    let mut near: Vec<Near> = found.into_iter().enumerate().flat_map(|(s, x)| x.into_iter().map(move |(d, r)| (d, s, r))).collect();
    if near.len() > keep { near.select_nth_unstable_by(keep, order); near.truncate(keep); }
    near
}

/// today: the scan of the program `step`, untouched, at most as many at once as there are processors.
struct Setup { all: Arc<Vec<Held>>, db: Places, way: Way, scanner: Option<Arc<Scanner>>, batch: bool, one_look: bool, gate: (Mutex<usize>, Condvar), spent: [AtomicU64; 3] }

impl Setup {
    fn keep(&self) -> usize { if self.way.home == Home::None { self.way.direct } else { self.way.middle } }

    fn candidates(&self, qs: &[Vec<f32>]) -> (Vec<Vec<rq::Asked>>, Vec<Vec<Near>>) {
        let keep = self.keep();
        match &self.scanner {
            None => {
                let mut free = self.gate.0.lock().unwrap();
                while *free == 0 { free = self.gate.1.wait(free).unwrap(); }
                *free -= 1;
                drop(free);
                let asked: Vec<Vec<rq::Asked>> = qs.iter().map(|q| self.all.iter().map(|h| h.codec.ask(q)).collect()).collect();
                let near = asked.iter().map(|a: &Vec<rq::Asked>| {
                    together(self.all.iter().zip(a).map(|(h, a)| {
                        let mut mine: Vec<(f32, u32)> = rq::nearest(&h.bits, WORDS, &a.bits, GLANCE).into_iter().map(|(_, p)| { let p = p as usize; (rq::near_one(a, &h.bits[p * WORDS..(p + 1) * WORDS], h.f[p]), h.rows[p]) }).collect();
                        cut_near(&mut mine, keep);
                        mine
                    }).collect(), keep)
                }).collect();
                *self.gate.0.lock().unwrap() += 1;
                self.gate.1.notify_one();
                (asked, near)
            }
            Some(s) => {
                let asked = qs.iter().map(|q| self.all.iter().map(|h| h.codec.ask(q)).collect()).collect();
                let (asked, found) = s.ask(asked);
                (asked, found.into_iter().map(|f| together(f, keep)).collect())
            }
        }
    }

    /// One search with one or more question vectors; the best `n` of each.
    fn search(&self, qs: &[Vec<f32>], n: usize) -> Result<Vec<Vec<u32>>> {
        let note = |i: usize, t: Instant| { self.spent[i].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed); };
        if !self.batch {
            return qs.iter().map(|q| {
                let t = Instant::now();
                let (asked, mut near) = self.candidates(std::slice::from_ref(q));
                note(0, t);
                let t = Instant::now();
                let out = after(&self.all, &self.db, &self.way, q, &asked[0], near.pop().unwrap(), n);
                note(1, t);
                out
            }).collect();
        }
        let t = Instant::now();
        let (asked, near) = self.candidates(qs);
        note(0, t);
        let t = Instant::now();
        let out = if self.one_look && qs.len() > 1 { ensure!(self.way.home == Home::None, "one look without the middle step only"); self.look_once(qs, near, n) } else {
            qs.iter().zip(&asked).zip(near).map(|((q, a), near)| after(&self.all, &self.db, &self.way, q, a, near, n)).collect()
        };
        note(1, t);
        out
    }

    /// The exact look for several question vectors in one statement: one bitmap scan over all candidates, each row compared only with the
    /// questions it is a candidate of.
    fn look_once(&self, qs: &[Vec<f32>], near: Vec<Vec<Near>>, n: usize) -> Result<Vec<Vec<u32>>> {
        let ids: Vec<Vec<i64>> = near.iter().map(|x| { let mut i: Vec<i64> = x.iter().map(|x| (x.1 * ROWS) as i64 + i64::from(x.2)).collect(); i.sort_unstable(); i }).collect();
        let mut any: Vec<i64> = ids.concat();
        any.sort_unstable();
        any.dedup();
        let v: Vec<pgvector::Vector> = qs.iter().map(|q| pgvector::Vector::from(q.clone())).collect();
        let m = qs.len();
        let sql = format!("WITH h AS MATERIALIZED (SELECT rid, file_id, {} FROM full_in WHERE rid = ANY($1::bigint[])) SELECT h.rid, {} FROM h JOIN files f ON f.id = h.file_id WHERE f.status = 'ready'",
            (0..m).map(|i| format!("CASE WHEN rid = ANY(${}::bigint[]) THEN v <=> ${} END AS d{i}", 2 * i + 2, 2 * i + 3)).collect::<Vec<_>>().join(", "), (0..m).map(|i| format!("h.d{i}")).collect::<Vec<_>>().join(", "));
        let mut with: Vec<&(dyn postgres::types::ToSql + Sync)> = vec![&any];
        for i in 0..m { with.push(&ids[i]); with.push(&v[i]); }
        let rows = self.db.with(|c| Ok(c.query(&sql, &with)?))?;
        Ok((0..m).map(|i| {
            let mut x: Vec<(f64, i64)> = rows.iter().filter_map(|r| Some((r.get::<_, Option<f64>>(i + 1)?, r.get(0)))).collect();
            x.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            x.into_iter().take(n).map(|x| x.1 as u32).collect()
        }).collect())
    }
}

/// WAY: today | words joined by "+": plain, v3, best (the instructions); glance (the second glance with them too); split; share<N>; batch; onelook.
fn setup(way: &str, h: Home, sets: usize) -> Result<Setup> {
    let all: Arc<Vec<Held>> = Arc::new((0..sets).map(|s| held(s, h)).collect::<Result<_>>()?);
    let words: Vec<&str> = way.split('+').collect();
    let has = |w: &str| words.contains(&w);
    let w = Way { home: h, direct: 1_000, middle: 1_000, last: 150 };
    let cpus = std::thread::available_parallelism()?.get();
    let mut s = Setup { all: all.clone(), db: Places::open()?, way: w, scanner: None, batch: has("batch"), one_look: has("onelook"), gate: (Mutex::new(cpus), Condvar::new()), spent: Default::default() };
    if !has("today") {
        let name = words.iter().find(|w| ["plain", "v3", "best"].contains(w)).copied().unwrap_or("best");
        let plan = Plan { kernel: kernel(name), glance: has("glance"), split: has("split"), share: words.iter().find_map(|w| w.strip_prefix("share")?.parse().ok()).unwrap_or(1), keep: s.keep() };
        let scanner = Arc::new(Scanner { all, plan, state: Mutex::default(), wake: Condvar::new(), passes: 0.into(), asked: 0.into() });
        for me in 0..cpus { let x = scanner.clone(); std::thread::spawn(move || x.work(me)); }
        s.scanner = Some(scanner);
    }
    Ok(s)
}

/// A search of `m` vectors as a user's search makes them: the question, and parts of it that lean to other questions.
fn questions(asked: &Asked, order: &[usize], at: usize, m: usize) -> Vec<Vec<f32>> {
    let n = order.len();
    let main = &asked.vectors[order[at % n]];
    (0..m).map(|j| {
        let (other, a) = (&asked.vectors[order[(at * 31 + j * 977 + 1) % n]], if j == 0 { 0.75 } else { 0.6 });
        let mut q: Vec<f32> = main.iter().zip(other).map(|(x, y)| a * x + (1.0 - a) * y).collect();
        let long = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        q.iter_mut().for_each(|x| *x /= long);
        q
    }).collect()
}

fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut dice = 7u64 + seed * 7919;
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() { dice = dice.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); order.swap(i, (dice >> 33) as usize % (i + 1)); }
    order
}

/// scan WAY HOME SETS VECTORS: speed for 1, 10 and 25 callers; with VB_DO=accuracy the judged questions in groups of VECTORS.
pub fn scan(a: &[String]) -> Result<()> {
    let (way, h, sets, m) = (a[1].clone(), home(&a[2]), num(a, 3, 1), num(a, 4, 1));
    let s = setup(&way, h, sets)?;
    let asked = asked(sets)?;
    let run: u64 = std::env::var("VB_RUN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let build = if cfg!(target_feature = "avx2") { "v3" } else { "base" };
    let name = json!({"way": way, "build": build, "home": a[2], "vectors": m, "tag": std::env::var("VB_TAG").unwrap_or_default()});
    if std::env::var("VB_DO").is_ok_and(|d| d == "accuracy") {
        let out: Vec<Mutex<Vec<u32>>> = asked.vectors.iter().map(|_| Mutex::default()).collect();
        each(asked.vectors.len().div_ceil(m), 8, |g| {
            let from = g * m;
            let to = (from + m).min(asked.vectors.len());
            for (i, x) in s.search(&asked.vectors[from..to], 100)?.into_iter().enumerate() { *out[from + i].lock().unwrap() = x; }
            Ok(())
        })?;
        let found: Vec<Vec<u32>> = out.into_iter().map(|x| x.into_inner().unwrap()).collect();
        let sum = found.iter().flatten().fold(0xcbf29ce484222325u64, |h, x| (h ^ u64::from(*x)).wrapping_mul(1099511628211));
        say(json!({"step": "answers", "name": name, "sets": sets, "sum": format!("{sum:x}"), "questions": found.len()}));
        score(&name, &asked, sets, &found);
        return Ok(());
    }
    let order = shuffled(asked.vectors.len(), run);
    let next = AtomicUsize::new(0);
    let secs: f64 = std::env::var("VB_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0);
    let go = |callers: usize, secs: f64| -> Result<(Vec<f64>, f64)> {
        let took = Mutex::new(Vec::new());
        let start = Instant::now();
        std::thread::scope(|t| {
            let hands: Vec<_> = (0..callers).map(|_| t.spawn(|| -> Result<()> {
                let mut mine = Vec::new();
                while start.elapsed().as_secs_f64() < secs {
                    let q = questions(&asked, &order, next.fetch_add(1, Ordering::Relaxed), m);
                    let t = Instant::now();
                    s.search(&q, 100)?;
                    mine.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                took.lock().unwrap().extend(mine);
                Ok(())
            })).collect();
            hands.into_iter().try_for_each(|h| h.join().map_err(|_| anyhow!("a caller panicked"))?)
        })?;
        Ok((took.into_inner().unwrap(), start.elapsed().as_secs_f64()))
    };
    go(4, 1.5)?;
    for callers in [1usize, 10, 25] {
        s.spent.iter().for_each(|x| x.store(0, Ordering::Relaxed));
        let before = s.scanner.as_ref().map(|x| (x.passes.load(Ordering::Relaxed), x.asked.load(Ordering::Relaxed)));
        let (mut ms, wall) = go(callers, secs)?;
        let n = ms.len() as f64;
        let of = |i: usize| (s.spent[i].load(Ordering::Relaxed) as f64 / n / 100.0).round() / 10.0;
        let shared = s.scanner.as_ref().zip(before).map(|(x, b)| ((x.asked.load(Ordering::Relaxed) - b.1) as f64 / (x.passes.load(Ordering::Relaxed) - b.0).max(1) as f64 * 10.0).round() / 10.0);
        say(json!({"step": "speed", "name": name, "sets": sets, "callers": callers, "ms": spread(&mut ms), "per_second": (n / wall * 10.0).round() / 10.0, "scan_ms": of(0), "rest_ms": of(1), "requests_a_pass": shared}));
    }
    say(json!({"step": "memory", "name": name, "sets": sets, "now": memory()}));
    Ok(())
}

/// same WAY SETS VECTORS: the candidates of every judged question, with their estimates, against those of today's scan, bit for bit.
pub fn same(a: &[String]) -> Result<()> {
    let (way, sets, m) = (a[1].clone(), num(a, 2, 1), num(a, 3, 1));
    let (old, new) = (setup("today", Home::None, sets)?, setup(&way, Home::None, sets)?);
    let asked = asked(sets)?;
    let n: usize = std::env::var("VB_ASK").ok().and_then(|v| v.parse().ok()).unwrap_or(asked.vectors.len());
    let (differ, seen, sets_differ, swapped) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    each(n.div_ceil(m), 12, |g| {
        let q = &asked.vectors[g * m..((g + 1) * m).min(n)];
        let sorted = |mut x: Vec<Near>| -> Vec<(u32, usize, u32)> { x.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2)))); x.into_iter().map(|x| (x.0.to_bits(), x.1, x.2)).collect() };
        for (x, y) in old.candidates(q).1.into_iter().zip(new.candidates(q).1) {
            let (x, y) = (sorted(x), sorted(y));
            seen.fetch_add(x.len(), Ordering::Relaxed);
            differ.fetch_add(usize::from(x != y), Ordering::Relaxed);
            let was: std::collections::HashSet<(usize, u32)> = x.iter().map(|x| (x.1, x.2)).collect();
            let gone = x.len() - y.iter().filter(|y| was.contains(&(y.1, y.2))).count();
            swapped.fetch_add(gone, Ordering::Relaxed);
            sets_differ.fetch_add(usize::from(gone > 0), Ordering::Relaxed);
        }
        Ok(())
    })?;
    let p = new.scanner.as_ref().unwrap();
    say(json!({"step": "same candidates", "way": way, "kernel": format!("{:?}", p.plan.kernel), "sets": sets, "vectors": m, "fault": std::env::var("QD_FAULT").unwrap_or_default(), "questions": n, "candidates": seen.load(Ordering::Relaxed), "questions_that_differ": differ.load(Ordering::Relaxed), "questions_with_other_candidates": sets_differ.load(Ordering::Relaxed), "candidates_exchanged": swapped.load(Ordering::Relaxed), "requests_a_pass": (p.asked.load(Ordering::Relaxed) as f64 / p.passes.load(Ordering::Relaxed).max(1) as f64 * 10.0).round() / 10.0}));
    Ok(())
}
