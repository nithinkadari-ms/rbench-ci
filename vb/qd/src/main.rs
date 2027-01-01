//! Both accepted pieces (better 1-bit copies; full vectors in a table of their own, read ahead), and on top of them the middle step
//! with 4 bits a number, kept either in a file of our own or in a Postgres table.
//!
//! The file needs no trust: a record stands at its passage's own number and carries a check over its content, its number and the
//! generation of the average it was made with. A candidate whose record is missing, torn, wrong or old goes to the exact look
//! unseen, so a bad file costs time and never an answer.
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, RwLock};
use std::time::Instant;

use memmap2::{Advice, Mmap};
use rq::Codec;
use vb::*;

const WORDS: usize = DIMS / 64;
/// 4 bits a number, and two factors.
const CODE: usize = DIMS / 2 + 8;
/// The same with the passage's number and the check.
const REC: usize = CODE + 8;
const HEAD: &[u8] = b"PGCOPY\n\xff\r\n\0\0\0\0\0\0\0\0\0";
const GLANCE: usize = 6_000;

/// Candidates that went to the exact look because their record was not usable, and records that could not be written.
static UNSEEN: AtomicUsize = AtomicUsize::new(0);
static UNWRITTEN: AtomicUsize = AtomicUsize::new(0);

fn put(out: &mut Vec<u8>, x: &[u8]) {
    out.extend((x.len() as i32).to_be_bytes());
    out.extend(x);
}

fn one_bit(codec: &Codec, turned: &[f32]) -> Vec<u8> {
    let mut bits = [0u64; WORDS];
    let f = codec.one(turned, &mut bits);
    bits.iter().flat_map(|w| w.to_le_bytes()).chain(f.iter().flat_map(|x| x.to_le_bytes())).collect()
}

fn four_bits(codec: &Codec, turned: &[f32]) -> Vec<u8> {
    let mut level = vec![0u8; DIMS];
    let f = codec.more(turned, 4, &mut level);
    let mut out = rq::pack4(&level);
    f.iter().for_each(|x| out.extend(x.to_le_bytes()));
    out
}

fn check_of(code: &[u8], row: u32, generation: i32) -> u32 {
    let mut h = crc32fast::Hasher::new();
    h.update(code);
    h.update(&row.to_le_bytes());
    h.update(&generation.to_le_bytes());
    h.finalize()
}

/// The file home.
struct Shelf { file: std::fs::File, map: RwLock<Option<Mmap>>, mapped: bool, generation: i32 }

impl Shelf {
    fn path(set: usize, generation: i32) -> String { format!("{}/four{set}.{generation}", std::env::var("SHELF").unwrap_or_else(|_| "ix".into())) }
    fn open(set: usize, generation: i32, mapped: bool) -> Result<Self> {
        let p = Self::path(set, generation);
        std::fs::create_dir_all(std::path::Path::new(&p).parent().unwrap())?;
        let s = Self { file: std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(p)?, map: RwLock::new(None), mapped, generation };
        s.look_again()?;
        Ok(s)
    }
    /// The mapped view is made again after the file has grown.
    fn look_again(&self) -> Result<()> {
        if self.mapped && self.file.metadata()?.len() > 0 {
            let m = unsafe { Mmap::map(&self.file)? };
            m.advise(Advice::Random)?;
            *self.map.write().unwrap() = Some(m);
        }
        Ok(())
    }
    /// A record that cannot be written (a full disk) is a record that is missing.
    fn write(&self, row: u32, code: &[u8]) {
        let mut r = Vec::with_capacity(REC);
        r.extend(code);
        r.extend(row.to_le_bytes());
        r.extend(check_of(code, row, self.generation).to_le_bytes());
        if self.file.write_all_at(&r, u64::from(row) * REC as u64).is_err() { UNWRITTEN.fetch_add(1, Ordering::Relaxed); }
    }
    fn good<'a>(&self, r: &'a [u8], row: u32) -> Option<&'a [u8]> {
        (r[CODE..CODE + 4] == row.to_le_bytes() && r[CODE + 4..REC] == check_of(&r[..CODE], row, self.generation).to_le_bytes()).then_some(&r[..CODE])
    }
    /// Hands every wanted row's code to `each`, or `None`.
    fn read(&self, rows: &[u32], mut each: impl FnMut(usize, Option<&[u8]>)) {
        if self.mapped {
            let map = self.map.read().unwrap();
            let Some(m) = map.as_ref() else { return rows.iter().enumerate().for_each(|(i, _)| each(i, None)) };
            let at = |row: u32| row as usize * REC;
            for r in rows { if at(*r) + REC <= m.len() { let _ = m.advise_range(Advice::WillNeed, at(*r), REC); } }
            for (i, r) in rows.iter().enumerate() { each(i, m.get(at(*r)..at(*r) + REC).and_then(|x| self.good(x, *r))); }
        } else {
            use std::os::fd::AsRawFd;
            for r in rows { unsafe { libc::posix_fadvise(self.file.as_raw_fd(), i64::from(*r) * REC as i64, REC as i64, libc::POSIX_FADV_WILLNEED); } }
            let mut b = [0u8; REC];
            for (i, r) in rows.iter().enumerate() { each(i, self.file.read_exact_at(&mut b, u64::from(*r) * REC as u64).ok().and_then(|()| self.good(&b, *r))); }
        }
    }
}

mod more;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Home { None, Mapped, Read, Table }

fn home(s: &str) -> Home { match s { "mapped" => Home::Mapped, "read" => Home::Read, "table" => Home::Table, _ => Home::None } }

struct Held { bits: Vec<u64>, f: Vec<[f32; 2]>, rows: Vec<u32>, codec: Codec, generation: i32, shelf: Option<Shelf> }

fn centre(c: &mut postgres::Client, set: usize) -> Result<(i32, Codec)> {
    let r = c.query_one("SELECT generation, centre FROM centres WHERE set_no = $1", &[&(set as i32)])?;
    Ok((r.get(0), Codec::new(r.get::<_, Vec<u8>>(1).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())))
}

fn held(set: usize, h: Home) -> Result<Held> {
    let mut c = pg()?;
    let (generation, codec) = centre(&mut c, set)?;
    let mut out = Held { bits: Vec::with_capacity(ROWS * WORDS), f: Vec::with_capacity(ROWS), rows: Vec::with_capacity(ROWS), codec, generation, shelf: None };
    let from = (set * ROWS) as i64;
    let mut r = std::io::BufReader::with_capacity(1 << 20, c.copy_out(&format!("COPY (SELECT c.rid, c.code FROM copies c JOIN files f ON f.id = c.file_id WHERE c.rid >= {from} AND c.rid < {} AND f.status = 'ready' ORDER BY c.rid) TO STDOUT (FORMAT binary)", from + ROWS as i64))?);
    let mut head = [0u8; 19];
    r.read_exact(&mut head)?;
    let (mut two, mut lead, mut body) = ([0u8; 2], [0u8; 16], [0u8; DIMS / 8 + 8]);
    loop {
        r.read_exact(&mut two)?;
        if i16::from_be_bytes(two) != 2 { break; }
        r.read_exact(&mut lead)?;
        r.read_exact(&mut body)?;
        out.push((i64::from_be_bytes(lead[4..12].try_into()?) - from) as u32, &body);
    }
    if matches!(h, Home::Mapped | Home::Read) { out.shelf = Some(Shelf::open(set, generation, h == Home::Mapped)?); }
    Ok(out)
}

impl Held {
    fn push(&mut self, row: u32, code: &[u8]) {
        self.rows.push(row);
        self.bits.extend(code[..DIMS / 8].chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())));
        self.f.push(std::array::from_fn(|i| f32::from_le_bytes(code[DIMS / 8 + 4 * i..DIMS / 8 + 4 * i + 4].try_into().unwrap())));
    }
    fn drop_files(&mut self, gone: &std::collections::HashSet<u32>) {
        let mut to = 0;
        for i in 0..self.rows.len() {
            if gone.contains(&(self.rows[i] / PER_FILE as u32)) { continue; }
            self.bits.copy_within(i * WORDS..(i + 1) * WORDS, to * WORDS);
            self.f[to] = self.f[i];
            self.rows[to] = self.rows[i];
            to += 1;
        }
        self.bits.truncate(to * WORDS);
        self.f.truncate(to);
        self.rows.truncate(to);
    }
}

/// Four places at the database, as in the design.
struct Places { hands: Mutex<Vec<postgres::Client>>, free: Condvar }

const LOOK: &str = "WITH h AS MATERIALIZED (SELECT rid, file_id, v <=> $1 AS d FROM full_in WHERE rid = ANY($2::bigint[])) SELECT h.rid FROM h JOIN files f ON f.id = h.file_id WHERE f.status = 'ready' ORDER BY h.d, h.rid LIMIT $3";

fn place() -> Result<postgres::Client> {
    let mut c = pg()?;
    // One bitmap scan, which reads ahead; Postgres does not choose it by itself on large tables.
    c.batch_execute("SET effective_io_concurrency = 16; SET enable_indexscan = off; SET enable_seqscan = off; SET enable_hashjoin = off; SET enable_mergejoin = off")?;
    Ok(c)
}

impl Places {
    fn open() -> Result<Self> { Ok(Self { hands: Mutex::new((0..4).map(|_| place()).collect::<Result<_>>()?), free: Condvar::new() }) }
    fn with<T>(&self, work: impl FnOnce(&mut postgres::Client) -> Result<T>) -> Result<T> {
        let mut hands = self.hands.lock().unwrap();
        let mut c = loop {
            match hands.pop() {
                Some(c) => break c,
                None => hands = self.free.wait(hands).unwrap(),
            }
        };
        drop(hands);
        let out = work(&mut c);
        self.hands.lock().unwrap().push(c);
        self.free.notify_one();
        out
    }
}

type Near = (f32, usize, u32);

/// `direct` candidates to the exact look without the middle step; with it `middle` are read in 4 bits and `last` go on.
struct Way { home: Home, direct: usize, middle: usize, last: usize }

fn search(all: &[Held], db: &Places, w: &Way, q: &[f32], n: usize) -> Result<Vec<u32>> {
    let order = |a: &Near, b: &Near| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2)));
    let cut = |x: &mut Vec<Near>, k: usize| if x.len() > k { x.select_nth_unstable_by(k, order); x.truncate(k); };
    let keep = if w.home == Home::None { w.direct } else { w.middle };
    let asked: Vec<_> = all.iter().map(|h| h.codec.ask(q)).collect();
    // (estimate, set, row): the 1,000 best estimates of all sets together.
    let mut near: Vec<Near> = Vec::new();
    for (s, (h, a)) in all.iter().zip(&asked).enumerate() {
        let mut mine: Vec<Near> = rq::nearest(&h.bits, WORDS, &a.bits, GLANCE).into_iter().map(|(_, p)| { let p = p as usize; (rq::near_one(a, &h.bits[p * WORDS..(p + 1) * WORDS], h.f[p]), s, h.rows[p]) }).collect();
        cut(&mut mine, keep);
        near.extend(mine);
    }
    cut(&mut near, keep);
    after(all, db, w, q, &asked, near, n)
}

/// From the candidates on: the middle step and the exact look.
fn after(all: &[Held], db: &Places, w: &Way, q: &[f32], asked: &[rq::Asked], mut near: Vec<Near>, n: usize) -> Result<Vec<u32>> {
    let order = |a: &Near, b: &Near| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2)));
    let cut = |x: &mut Vec<Near>, k: usize| if x.len() > k { x.select_nth_unstable_by(k, order); x.truncate(k); };
    near.sort_unstable_by_key(|x| (x.1, x.2));
    let rid = |x: &Near| (x.1 * ROWS) as i64 + i64::from(x.2);
    db_or_not(db, w, n, q, near, rid, |near, codes| {
        // The best by 4 bits, and everything whose record could not be used.
        let mut room = Vec::with_capacity(DIMS);
        let mut known: Vec<Near> = Vec::with_capacity(near.len());
        let mut unseen: Vec<Near> = Vec::new();
        let mut score = |x: &Near, code: Option<&[u8]>| match code {
            Some(c) => {
                let f = std::array::from_fn(|i| f32::from_le_bytes(c[DIMS / 2 + 4 * i..DIMS / 2 + 4 * i + 4].try_into().unwrap()));
                known.push((rq::near_packed4(&asked[x.1], &c[..DIMS / 2], f, &mut room), x.1, x.2));
            }
            None => unseen.push(*x),
        };
        match codes {
            Some(rows) => {
                let mut by: Vec<(i64, &[u8])> = rows.iter().map(|r| (r.get(0), r.get(1))).collect();
                by.sort_unstable_by_key(|x| x.0);
                for x in &near { score(x, by.binary_search_by_key(&rid(x), |y| y.0).ok().map(|i| by[i].1).filter(|c| c.len() == CODE)); }
            }
            None => {
                let mut at = 0;
                while at < near.len() {
                    let s = near[at].1;
                    let to = at + near[at..].iter().take_while(|x| x.1 == s).count();
                    let rows: Vec<u32> = near[at..to].iter().map(|x| x.2).collect();
                    all[s].shelf.as_ref().unwrap().read(&rows, |i, code| score(&near[at + i], code));
                    at = to;
                }
            }
        }
        UNSEEN.fetch_add(unseen.len(), Ordering::Relaxed);
        cut(&mut known, w.last);
        known.extend(unseen);
        known
    })
}

fn db_or_not(db: &Places, w: &Way, n: usize, q: &[f32], near: Vec<Near>, rid: impl Fn(&Near) -> i64, middle: impl FnOnce(Vec<Near>, Option<Vec<postgres::Row>>) -> Vec<Near>) -> Result<Vec<u32>> {
    let v = pgvector::Vector::from(q.to_vec());
    let last = |c: &mut postgres::Client, near: Vec<Near>| -> Result<Vec<u32>> {
        let mut ids: Vec<i64> = near.iter().map(&rid).collect();
        ids.sort_unstable();
        Ok(c.query(LOOK, &[&v, &ids, &(n as i64)])?.iter().map(|r| r.get::<_, i64>(0) as u32).collect())
    };
    match w.home {
        Home::None => db.with(|c| last(c, near)),
        Home::Table => db.with(|c| {
            let ids: Vec<i64> = near.iter().map(&rid).collect();
            let rows = c.query("SELECT rid, code FROM four WHERE rid = ANY($1::bigint[])", &[&ids])?;
            let near = middle(near, Some(rows));
            last(c, near)
        }),
        _ => { let near = middle(near, None); db.with(|c| last(c, near)) }
    }
}

/// Loads set k from its vectors. WHAT: any of table, file.
fn load(set: usize, what: &str) -> Result<()> {
    let v = Vectors::set(set)?;
    let n = rows();
    let mut c = pg()?;
    c.batch_execute(&format!("CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE IF NOT EXISTS files (id uuid PRIMARY KEY, set_no integer NOT NULL, number integer NOT NULL, status text NOT NULL);
        CREATE TABLE IF NOT EXISTS centres (set_no integer PRIMARY KEY, generation integer NOT NULL, centre bytea NOT NULL);
        CREATE TABLE IF NOT EXISTS copies (rid bigint PRIMARY KEY, file_id uuid NOT NULL, code bytea NOT NULL);
        CREATE TABLE IF NOT EXISTS full_in (rid bigint PRIMARY KEY, file_id uuid NOT NULL, v vector({DIMS}) NOT NULL);
        CREATE TABLE IF NOT EXISTS four (rid bigint PRIMARY KEY, code bytea NOT NULL);
        ALTER TABLE full_in ALTER COLUMN v SET STORAGE PLAIN; ALTER TABLE four ALTER COLUMN code SET STORAGE PLAIN; ALTER TABLE copies ALTER COLUMN code SET STORAGE PLAIN;"))?;
    let start = Instant::now();
    c.batch_execute(&format!("INSERT INTO files SELECT * FROM (VALUES {}) AS t(id, a, b, c)", (0..n / PER_FILE).map(|f| format!("('{}'::uuid, {set}, {f}, 'ready')", file_id(set, f))).collect::<Vec<_>>().join(",")))?;
    // The average of the first 20,000 passages: a dataset gets its copies when it reaches that size.
    let codec = Codec::new(Codec::mean(DIMS, (0..20_000.min(n)).map(|i| v.row(i))));
    c.execute("INSERT INTO centres VALUES ($1, 1, $2)", &[&(set as i32), &codec.centre.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()])?;
    let shelf = if what.contains("file") { Some(Shelf::open(set, 1, false)?) } else { None };
    each(n.div_ceil(6_000), 4, |b| {
        let rows = b * 6_000..((b + 1) * 6_000).min(n);
        let turned: Vec<Vec<f32>> = rows.clone().map(|i| codec.turn(v.row(i))).collect();
        let deep: Vec<Vec<u8>> = if what.is_empty() { vec![] } else { turned.iter().map(|t| four_bits(&codec, t)).collect() };
        let mut send = |table: &str, fields: i16, one: &dyn Fn(usize, &mut Vec<u8>)| -> Result<()> {
            let mut c = pg()?;
            let mut w = c.copy_in(&format!("COPY {table} FROM STDIN (FORMAT binary)"))?;
            let mut out = HEAD.to_vec();
            for i in rows.clone() {
                out.extend(fields.to_be_bytes());
                put(&mut out, &((set * ROWS + i) as i64).to_be_bytes());
                one(i, &mut out);
            }
            out.extend((-1i16).to_be_bytes());
            w.write_all(&out)?;
            w.finish()?;
            Ok(())
        };
        send("copies", 3, &|i, out| { put(out, file_id(set, i / PER_FILE).as_bytes()); put(out, &one_bit(&codec, &turned[i - rows.start])); })?;
        send("full_in", 3, &|i, out| {
            put(out, file_id(set, i / PER_FILE).as_bytes());
            out.extend((4 + 4 * DIMS as i32).to_be_bytes());
            out.extend((DIMS as i16).to_be_bytes());
            out.extend(0i16.to_be_bytes());
            v.row(i).iter().for_each(|x| out.extend(x.to_be_bytes()));
        })?;
        if what.contains("table") { send("four", 2, &|i, out| put(out, &deep[i - rows.start]))?; }
        if let Some(s) = &shelf { rows.clone().for_each(|i| s.write(i as u32, &deep[i - rows.start])); }
        Ok(())
    })?;
    if let Some(s) = &shelf { s.file.sync_all()?; }
    c.batch_execute("VACUUM ANALYZE copies; ")?;
    c.batch_execute("VACUUM ANALYZE full_in")?;
    c.batch_execute("VACUUM ANALYZE four")?;
    c.batch_execute("ANALYZE files")?;
    let mb = |c: &mut postgres::Client, t: &str| -> Result<i64> { Ok(c.query_one("SELECT pg_total_relation_size($1::text::regclass) / 1000000", &[&t])?.get(0)) };
    say(json!({"step": "loaded", "set": set, "rows": n, "what": what, "seconds": start.elapsed().as_secs_f64().round(), "copies_mb": mb(&mut c, "copies")?, "vectors_mb": mb(&mut c, "full_in")?, "four_table_mb": mb(&mut c, "four")?, "four_file_mb": disk_mb(&Shelf::path(set, 1))}));
    Ok(())
}

/// One file of 60 passages, in one transaction; the file home is written after the commit, so a stop between the two leaves a gap that is seen.
fn add_file(c: &mut postgres::Client, codec: &Codec, table: bool, shelf: Option<&Shelf>, from: usize, v: &Vectors) -> Result<Vec<(u32, Vec<u8>)>> {
    let id = file_id(0, from / PER_FILE);
    let mut t = c.transaction()?;
    t.execute("INSERT INTO files VALUES ($1, 0, $2, 'ready') ON CONFLICT (id) DO UPDATE SET status = 'ready'", &[&id, &((from / PER_FILE) as i32)])?;
    let (mut out, mut deep) = (Vec::new(), Vec::new());
    let full = t.prepare("INSERT INTO full_in VALUES ($1, $2, $3)")?;
    let copy = t.prepare("INSERT INTO copies VALUES ($1, $2, $3)")?;
    let four = t.prepare("INSERT INTO four VALUES ($1, $2)")?;
    for i in from..from + PER_FILE {
        let turned = codec.turn(v.row(i));
        let (one, more) = (one_bit(codec, &turned), four_bits(codec, &turned));
        t.execute(&full, &[&(i as i64), &id, &pgvector::Vector::from(v.row(i).to_vec())])?;
        t.execute(&copy, &[&(i as i64), &id, &one])?;
        if table { t.execute(&four, &[&(i as i64), &more])?; }
        out.push((i as u32, one));
        deep.push(more);
    }
    t.commit()?;
    if let Some(s) = shelf {
        out.iter().zip(&deep).for_each(|(o, d)| s.write(o.0, d));
        s.look_again()?;
    }
    Ok(out)
}

fn delete_files(c: &mut postgres::Client, files: &[usize]) -> Result<()> {
    let ids: Vec<uuid::Uuid> = files.iter().map(|f| file_id(0, *f)).collect();
    let rids: Vec<i64> = files.iter().flat_map(|f| f * PER_FILE..(f + 1) * PER_FILE).map(|i| i as i64).collect();
    let mut t = c.transaction()?;
    t.execute("UPDATE files SET status = 'deleted' WHERE id = ANY($1)", &[&ids])?;
    for table in ["full_in", "copies", "four"] { t.execute(&format!("DELETE FROM {table} WHERE rid = ANY($1)"), &[&rids])?; }
    t.commit()?;
    Ok(())
}

struct Living { held: RwLock<Vec<Held>>, db: Places, way: Way, hand: Mutex<postgres::Client> }

impl Live for Living {
    fn search(&self, q: &[f32], k: usize) -> Result<Vec<u32>> { search(&self.held.read().unwrap(), &self.db, &self.way, q, k) }
    fn add(&self, from: usize, _: usize, v: &Vectors) -> Result<()> {
        let new = {
            let held = self.held.read().unwrap();
            add_file(&mut self.hand.lock().unwrap(), &held[0].codec, self.way.home == Home::Table, held[0].shelf.as_ref(), from, v)?
        };
        let mut held = self.held.write().unwrap();
        new.iter().for_each(|(row, code)| held[0].push(*row, code));
        Ok(())
    }
    fn delete(&self, files: &[usize]) -> Result<()> {
        delete_files(&mut self.hand.lock().unwrap(), files)?;
        self.held.write().unwrap()[0].drop_files(&files.iter().map(|f| *f as u32).collect());
        Ok(())
    }
    fn tidy(&self) -> Result<()> {
        let mut c = pg()?;
        for t in ["full_in", "copies", "four"] {
            let start = Instant::now();
            c.batch_execute(&format!("VACUUM {t}"))?;
            say(json!({"step": "vacuum", "tag": std::env::var("VB_TAG").unwrap_or_default(), "table": t, "seconds": (start.elapsed().as_secs_f64() * 100.0).round() / 100.0}));
        }
        Ok(())
    }
}

/// Looks at every record of a set against the database, and makes the bad ones again from the full vectors.
fn check(set: usize, repair: bool) -> Result<()> {
    let start = Instant::now();
    let h = held(set, Home::Read)?;
    let loaded = start.elapsed().as_secs_f64();
    let shelf = h.shelf.as_ref().unwrap();
    let mut bad: Vec<i64> = Vec::new();
    for part in h.rows.chunks(5_000) { shelf.read(part, |i, code| if code.is_none() { bad.push((set * ROWS) as i64 + i64::from(part[i])); }); }
    let looked = start.elapsed().as_secs_f64() - loaded;
    let again = Instant::now();
    if repair {
        let parts: Vec<&[i64]> = bad.chunks(3_000).collect();
        each(parts.len(), 4, |p| {
            let mut c = place()?;
            for r in c.query("SELECT rid, v FROM full_in WHERE rid = ANY($1)", &[&parts[p]])? {
                let v: pgvector::Vector = r.get(1);
                shelf.write((r.get::<_, i64>(0) - (set * ROWS) as i64) as u32, &four_bits(&h.codec, &h.codec.turn(v.as_slice())));
            }
            Ok(())
        })?;
        shelf.file.sync_all().ok();
    }
    say(json!({"step": "file against database", "set": set, "rows": h.rows.len(), "bad": bad.len(), "look_s": (looked * 10.0).round() / 10.0, "repair_s": if repair { (again.elapsed().as_secs_f64() * 10.0).round() / 10.0 } else { 0.0 }, "unwritten": UNWRITTEN.load(Ordering::Relaxed)}));
    Ok(())
}

fn main() -> Result<()> {
    let a = args();
    match a[0].as_str() {
        "load" => load(num(&a, 1, 0), a.get(2).map_or("", String::as_str))?,
        // run HOME SETS [DIRECT] [MIDDLE] [LAST]
        "run" => {
            let w = Way { home: home(&a[1]), direct: num(&a, 3, 1_000), middle: num(&a, 4, 1_000), last: num(&a, 5, 150) };
            let start = Instant::now();
            let all: Vec<Held> = (0..num(&a, 2, 1)).map(|s| held(s, w.home)).collect::<Result<_>>()?;
            let db = Places::open()?;
            let with = w.home != Home::None;
            measure(json!({"lib": "codes", "k": if with { w.last } else { w.direct }, "four_bits_for": if with { w.middle } else { 0 }, "last": format!("{:?}", w.home).to_lowercase(), "ahead": 16}), all.len(), 100, start, &|q, n| search(&all, &db, &w, q, n))?;
            if with { say(json!({"step": "unseen", "home": a[1], "candidates_without_a_record": UNSEEN.load(Ordering::Relaxed), "generation": all[0].generation})); }
        }
        "check" => check(num(&a, 1, 0), a.iter().any(|x| x == "repair"))?,
        // life HOME QUESTIONS: the last 1,020 passages are taken out first
        "life" => {
            let n = num(&a, 2, 1_000);
            let way = Way { home: home(&a[1]), direct: 1_000, middle: 1_000, last: 150 };
            let mut c = pg()?;
            delete_files(&mut c, &((rows() - 1_020) / PER_FILE..rows() / PER_FILE).collect::<Vec<_>>())?;
            let l = Living { held: RwLock::new(vec![held(0, way.home)?]), db: Places::open()?, way, hand: Mutex::new(c) };
            life(json!({"lib": "codes", "cfg": a[1], "tag": std::env::var("VB_TAG").unwrap_or_default()}), &l, &exact_by_file(n), n)?;
            say(json!({"step": "unseen", "home": a[1], "candidates_without_a_record": UNSEEN.load(Ordering::Relaxed)}));
        }
        // grow HOME: takes a file away and puts it back, again and again, until it is killed from outside
        "grow" => {
            let (h, v) = (home(&a[1]), Vectors::set(0)?);
            let mut c = pg()?;
            let (generation, codec) = centre(&mut c, 0)?;
            let shelf = if h == Home::Table { None } else { Some(Shelf::open(0, generation, false)?) };
            for i in 0.. {
                let f = rows() / PER_FILE - 1 - i % 100;
                delete_files(&mut c, &[f])?;
                // What a new file finds at its place: nothing. The old records are wiped, as if its numbers had never been used.
                if let Some(s) = &shelf { let _ = s.file.write_all_at(&vec![0u8; REC * PER_FILE], (f * PER_FILE * REC) as u64); }
                println!("saving");
                // Both homes stand in the database of this test, so the table is always kept up.
                add_file(&mut c, &codec, true, shelf.as_ref(), f * PER_FILE, &v)?;
            }
        }
        // settle HOME: after a kill; files the stop left out are put back, so that the same questions have the same answers
        "settle" => {
            let v = Vectors::set(0)?;
            let mut c = pg()?;
            let (_, codec) = centre(&mut c, 0)?;
            let half: i64 = c.query_one("SELECT count(*) FROM (SELECT f.id FROM files f LEFT JOIN full_in x ON x.file_id = f.id WHERE f.set_no = 0 AND f.status = 'ready' GROUP BY f.id HAVING count(x.rid) <> 60) t", &[])?.get(0);
            let gone: Vec<i32> = c.query("SELECT number FROM files WHERE set_no = 0 AND status = 'deleted' ORDER BY number", &[])?.iter().map(|r| r.get(0)).collect();
            let differ: i64 = { c.query_one("SELECT count(*) FROM (SELECT rid FROM full_in WHERE rid < 600000) x FULL JOIN (SELECT rid FROM four WHERE rid < 600000) y USING (rid) WHERE x.rid IS NULL OR y.rid IS NULL", &[])?.get(0) };
            for f in &gone { add_file(&mut c, &codec, true, None, *f as usize * PER_FILE, &v)?; }
            say(json!({"step": "after a kill", "home": a[1], "files_half_there": half, "files_put_back": gone.len(), "rows_in_one_table_only": differ}));
        }
        // older: the database has a newer average than the file
        "older" => { pg()?.execute("UPDATE centres SET generation = generation + 1 WHERE set_no = 0", &[])?; }
        // spoil TABLE: two rows of every hundred carry each other's code or vector
        "spoil" => {
            let col = if a[1] == "full_in" { "v" } else { "code" };
            let n = pg()?.execute(&format!("WITH s AS (SELECT a.rid, b.{col} FROM {0} a JOIN {0} b ON b.rid = CASE WHEN a.rid % 100 = 0 THEN a.rid + 37 ELSE a.rid - 37 END WHERE a.rid < {ROWS} AND a.rid % 100 IN (0, 37)) UPDATE {0} t SET {col} = s.{col} FROM s WHERE t.rid = s.rid", a[1]), &[])?;
            say(json!({"step": "spoiled", "what": a[1], "rows": n}));
        }
        "scan" => more::scan(&a)?,
        "same" => more::same(&a)?,
        "plan" => {
            let mut c = place()?;
            let ids: Vec<i64> = (0..1_000).map(|i| i * 571 % rows() as i64).collect();
            for (t, sql) in [("four", "EXPLAIN SELECT rid, code FROM four WHERE rid = ANY($1::bigint[])"), ("full_in", "EXPLAIN SELECT rid, v FROM full_in WHERE rid = ANY($1::bigint[])")] {
                say(json!({"step": "plan", "last": t, "candidates": 1_000, "steps": c.query(sql, &[&ids])?.iter().map(|r| r.get::<_, String>(0).split("  (").next().unwrap_or("").trim().to_string()).filter(|s| s.contains("Scan")).collect::<Vec<_>>(), "pages": ""}));
            }
        }
        _ => return Err(anyhow!("unknown")),
    }
    Ok(())
}
