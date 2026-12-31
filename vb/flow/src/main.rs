//! The whole vector step with exchangeable pieces: first glance in memory, a middle step from a mapped file, the last look in Postgres.
use std::io::{Read, Write};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

use half::f16;
use memmap2::{Advice, Mmap};
use rq::Codec;
use vb::*;

const WORDS: usize = DIMS / 64;
const MORE: usize = DIMS / 2 + 8;
const HEAD: &[u8] = b"PGCOPY\n\xff\r\n\0\0\0\0\0\0\0\0\0";

fn put(out: &mut Vec<u8>, x: &[u8]) {
    out.extend((x.len() as i32).to_be_bytes());
    out.extend(x);
}

/// Set k's codes, made in this program and stored in Postgres, 200 bytes each; its 4-bit codes in a file; its vectors in other tables.
fn prepare(set: usize, what: &str) -> Result<()> {
    let v = Vectors::set(set)?;
    let n = rows();
    let mut c = pg()?;
    if what.contains("codes") {
        let start = Instant::now();
        // The average of the first 20,000 passages: a dataset gets its codes when it reaches that size.
        let codec = Codec::new(Codec::mean(DIMS, (0..20_000.min(n)).map(|i| v.row(i))));
        c.batch_execute(&format!("CREATE TABLE IF NOT EXISTS centres (set_no integer PRIMARY KEY, centre bytea NOT NULL);
            CREATE TABLE rq{set} (file_id uuid, ordinal integer, kind smallint NOT NULL, row_no integer NOT NULL, code bytea NOT NULL, PRIMARY KEY (file_id, ordinal, kind))"))?;
        c.execute("INSERT INTO centres VALUES ($1, $2)", &[&(set as i32), &codec.centre.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()])?;
        let more: Vec<Mutex<Vec<u8>>> = (0..n.div_ceil(6_000)).map(|_| Mutex::default()).collect();
        let deep = what.contains("deep");
        each(more.len(), 4, |b| {
            let mut c = pg()?;
            let mut w = c.copy_in(&format!("COPY rq{set} FROM STDIN (FORMAT binary)"))?;
            let mut out = HEAD.to_vec();
            let (mut bits, mut level, mut file) = ([0u64; WORDS], vec![0u8; DIMS], Vec::new());
            for i in b * 6_000..((b + 1) * 6_000).min(n) {
                let t = codec.turn(v.row(i));
                let f = codec.one(&t, &mut bits);
                out.extend(5i16.to_be_bytes());
                put(&mut out, file_id(set, i / PER_FILE).as_bytes());
                put(&mut out, &((i % PER_FILE) as i32).to_be_bytes());
                put(&mut out, &0i16.to_be_bytes());
                put(&mut out, &(i as i32).to_be_bytes());
                put(&mut out, &bits.iter().flat_map(|w| w.to_le_bytes()).chain(f.iter().flat_map(|x| x.to_le_bytes())).collect::<Vec<u8>>());
                if deep {
                    let f = codec.more(&t, 4, &mut level);
                    file.extend(rq::pack4(&level));
                    f.iter().for_each(|x| file.extend(x.to_le_bytes()));
                }
            }
            out.extend((-1i16).to_be_bytes());
            w.write_all(&out)?;
            w.finish()?;
            *more[b].lock().unwrap() = file;
            Ok(())
        })?;
        c.batch_execute(&format!("VACUUM ANALYZE rq{set}"))?;
        std::fs::create_dir_all("ix")?;
        if deep {
            let mut f = std::io::BufWriter::new(std::fs::File::create(format!("ix/four{set}"))?);
            more.into_iter().try_for_each(|m| f.write_all(&m.into_inner().unwrap()))?;
        }
        let mb: i64 = c.query_one("SELECT pg_total_relation_size($1::text::regclass) / 1000000", &[&format!("rq{set}")])?.get(0);
        say(json!({"step": "codes made and stored", "set": set, "deep": deep, "seconds": start.elapsed().as_secs_f64().round(), "table_mb": mb, "file_mb": disk_mb(&format!("ix/four{set}"))}));
    }
    // half_out: 16-bit numbers, stored aside as today. half_in, full_in: in the row itself, one page read for each candidate.
    for (table, kind, storage) in [("half_out", "halfvec", "EXTERNAL"), ("half_in", "halfvec", "PLAIN"), ("full_in", "vector", "PLAIN")] {
        if !what.contains(table) { continue; }
        let start = Instant::now();
        c.batch_execute(&format!("CREATE TABLE IF NOT EXISTS {table} (rid bigint PRIMARY KEY, file_id uuid NOT NULL, v {kind}({DIMS}) NOT NULL);
            ALTER TABLE {table} ALTER COLUMN v SET STORAGE {storage}; ALTER TABLE {table} ALTER COLUMN rid SET STATISTICS 0;"))?;
        each(n.div_ceil(6_000), 4, |b| {
            let mut c = pg()?;
            let mut w = c.copy_in(&format!("COPY {table} FROM STDIN (FORMAT binary)"))?;
            let mut out = HEAD.to_vec();
            for i in b * 6_000..((b + 1) * 6_000).min(n) {
                out.extend(3i16.to_be_bytes());
                put(&mut out, &((set * ROWS + i) as i64).to_be_bytes());
                put(&mut out, file_id(set, i / PER_FILE).as_bytes());
                let wide = if kind == "vector" { 4 } else { 2 };
                out.extend((4 + wide * DIMS as i32).to_be_bytes());
                out.extend((DIMS as i16).to_be_bytes());
                out.extend(0i16.to_be_bytes());
                for x in v.row(i) {
                    if wide == 4 { out.extend(x.to_be_bytes()) } else { out.extend(f16::from_f32(*x).to_be_bytes()) }
                }
            }
            out.extend((-1i16).to_be_bytes());
            w.write_all(&out)?;
            w.finish()?;
            Ok(())
        })?;
        c.batch_execute(&format!("VACUUM ANALYZE {table}"))?;
        let mb: i64 = c.query_one("SELECT pg_total_relation_size($1::text::regclass) / 1000000", &[&table])?.get(0);
        say(json!({"step": "stored", "table": table, "sets_so_far": set + 1, "seconds": start.elapsed().as_secs_f64().round(), "table_mb": mb}));
    }
    Ok(())
}

struct Held { bits: Vec<u64>, f: Vec<[f32; 2]>, rows: Vec<u32>, codec: Option<Codec>, four: Option<Mmap> }

fn held(set: usize, signs: bool, middle: bool) -> Result<Held> {
    let mut c = pg()?;
    let mut h = Held { bits: Vec::with_capacity(ROWS * WORDS), f: Vec::with_capacity(if signs { 0 } else { ROWS }), rows: Vec::with_capacity(ROWS), codec: None, four: None };
    let (table, code) = if signs { (format!("codes{set}"), "bit_send(c.code)") } else { (format!("rq{set}"), "c.code") };
    // Read piece by piece, so that loading needs no second copy of everything.
    let mut from = std::io::BufReader::with_capacity(1 << 20, c.copy_out(&format!("COPY (SELECT c.row_no, {code} FROM {table} c JOIN files f ON f.id = c.file_id WHERE f.status = 'ready' ORDER BY c.row_no) TO STDOUT (FORMAT binary)"))?);
    let mut head = [0u8; 19];
    from.read_exact(&mut head)?;
    let (mut two, mut lead, mut body) = ([0u8; 2], [0u8; 12], Vec::new());
    loop {
        from.read_exact(&mut two)?;
        if i16::from_be_bytes(two) != 2 { break; }
        from.read_exact(&mut lead)?;
        h.rows.push(i32::from_be_bytes(lead[4..8].try_into()?) as u32);
        body.resize(i32::from_be_bytes(lead[8..12].try_into()?) as usize, 0);
        from.read_exact(&mut body)?;
        if signs {
            // Postgres puts the first number into the highest bit of the first byte.
            h.bits.extend(body[4..].chunks_exact(8).map(|b| u64::from_le_bytes(std::array::from_fn(|i| b[i].reverse_bits()))));
        } else {
            h.bits.extend(body[..DIMS / 8].chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())));
            h.f.push(std::array::from_fn(|i| f32::from_le_bytes(body[DIMS / 8 + 4 * i..DIMS / 8 + 4 * i + 4].try_into().unwrap())));
        }
    }
    drop(from);
    if !signs {
        let centre: Vec<u8> = c.query_one("SELECT centre FROM centres WHERE set_no = $1", &[&(set as i32)])?.get(0);
        h.codec = Some(Codec::new(centre.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()));
    }
    if middle {
        let m = unsafe { Mmap::map(&std::fs::File::open(format!("ix/four{set}"))?)? };
        m.advise(Advice::Random)?;
        h.four = Some(m);
    }
    Ok(h)
}

/// The last look, in different forms. Four places at the database, as in the design.
struct Last { hands: Mutex<Vec<postgres::Client>>, free: Condvar, kind: String }

impl Last {
    fn open(kind: &str, ahead: usize) -> Result<Self> {
        let hands = (0..4).map(|_| -> Result<_> {
            let mut c = pg()?;
            if ahead > 0 { c.batch_execute(&format!("SET effective_io_concurrency = {ahead}"))?; }
            // The narrow table of vectors stored aside looks so small to Postgres that it would read all of it: one look-up a candidate is wanted.
            if !matches!(kind, "today" | "sorted") { c.batch_execute("SET enable_hashjoin = off; SET enable_mergejoin = off")?; }
            // ".bitmap": Postgres 17 reads ahead only in this kind of scan, and does not choose it by itself on large tables.
            if kind.ends_with(".bitmap") { c.batch_execute("SET enable_indexscan = off; SET enable_seqscan = off")?; }
            Ok(c)
        }).collect::<Result<_>>()?;
        Ok(Self { hands: Mutex::new(hands), free: Condvar::new(), kind: kind.to_string() })
    }
    fn best(&self, q: &[f32], ids: &[u32], k: usize) -> Result<Vec<u32>> {
        let mut ids = ids.to_vec();
        if self.kind != "today" { ids.sort_unstable(); }
        let table = self.kind.split('.').next().unwrap();
        let v = pgvector::Vector::from(q.to_vec());
        let h = pgvector::HalfVector::from(q.iter().map(|x| f16::from_f32(*x)).collect::<Vec<_>>());
        let q: &(dyn postgres::types::ToSql + Sync) = if table.starts_with("half") { &h } else { &v };
        let mut hands = self.hands.lock().unwrap();
        let mut c = loop {
            match hands.pop() {
                Some(c) => break c,
                None => hands = self.free.wait(hands).unwrap(),
            }
        };
        drop(hands);
        let k = k as i64;
        let out = if matches!(table, "today" | "sorted") {
            let files: Vec<uuid::Uuid> = ids.iter().map(|i| file_id(*i as usize / ROWS, *i as usize % ROWS / PER_FILE)).collect();
            let ords: Vec<i32> = ids.iter().map(|i| (*i as usize % ROWS % PER_FILE) as i32).collect();
            c.query("WITH c AS MATERIALIZED (SELECT * FROM unnest($2::uuid[], $3::integer[]) AS t(file_id, ordinal))
                SELECT f.set_no::bigint * 600000 + f.number * 60 + l.ordinal FROM c JOIN leaves l ON l.file_id = c.file_id AND l.version = 1 AND l.ordinal = c.ordinal
                JOIN files f ON f.id = l.file_id AND f.version = l.version WHERE f.status = 'ready' ORDER BY l.embedding <=> $1, l.file_id, l.ordinal LIMIT $4", &[q, &files, &ords, &k])
        } else {
            let ids: Vec<i64> = ids.iter().map(|i| i64::from(*i)).collect();
            // ".ahead": all rows in one bitmap scan, which reads ahead; otherwise one index look-up a candidate.
            let sql = if self.kind.ends_with(".ahead") || self.kind.ends_with(".bitmap") {
                format!("WITH h AS MATERIALIZED (SELECT rid, file_id, v <=> $1 AS d FROM {table} WHERE rid = ANY($2::bigint[])) SELECT h.rid FROM h JOIN files f ON f.id = h.file_id WHERE f.status = 'ready' ORDER BY h.d, h.rid LIMIT $3")
            } else {
                format!("WITH c AS MATERIALIZED (SELECT unnest($2::bigint[]) AS rid) SELECT h.rid FROM c JOIN {table} h ON h.rid = c.rid JOIN files f ON f.id = h.file_id WHERE f.status = 'ready' ORDER BY h.v <=> $1, h.rid LIMIT $3")
            };
            c.query(sql.as_str(), &[q, &ids, &k])
        };
        self.hands.lock().unwrap().push(c);
        self.free.notify_one();
        Ok(out?.iter().map(|r| r.get::<_, i64>(0) as u32).collect())
    }
}

/// (score, set and row) of the `k` best places of one set.
fn first(h: &Held, set: usize, q: &[f32], glance: usize, middle: usize, k: usize) -> Vec<(f32, u32)> {
    let id = |p: u32| (set * ROWS) as u32 + h.rows[p as usize];
    let Some(codec) = &h.codec else {
        let own: Vec<u64> = q.chunks(64).map(|c| c.iter().enumerate().fold(0, |w, (i, x)| w | u64::from(*x > 0.0) << i)).collect();
        return rq::nearest(&h.bits, WORDS, &own, k).into_iter().map(|x| (x.0 as f32, id(x.1))).collect();
    };
    let a = codec.ask(q);
    let order = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    let mut near: Vec<(f32, u32)> = rq::nearest(&h.bits, WORDS, &a.bits, glance).into_iter().map(|(_, p)| (rq::near_one(&a, &h.bits[p as usize * WORDS..(p as usize + 1) * WORDS], h.f[p as usize]), p)).collect();
    let keep = if h.four.is_some() { middle } else { k };
    if near.len() > keep {
        near.select_nth_unstable_by(keep, order);
        near.truncate(keep);
    }
    if let Some(file) = &h.four {
        near.sort_unstable_by_key(|x| x.1);
        for x in &near {
            let _ = file.advise_range(Advice::WillNeed, h.rows[x.1 as usize] as usize * MORE, MORE);
        }
        let mut room = Vec::with_capacity(DIMS);
        for x in &mut near {
            let at = h.rows[x.1 as usize] as usize * MORE;
            let c = &file[at..at + MORE];
            let f = std::array::from_fn(|i| f32::from_le_bytes(c[DIMS / 2 + 4 * i..DIMS / 2 + 4 * i + 4].try_into().unwrap()));
            x.0 = rq::near_packed4(&a, &c[..DIMS / 2], f, &mut room);
        }
        if near.len() > k {
            near.select_nth_unstable_by(k, order);
            near.truncate(k);
        }
    }
    near.into_iter().map(|x| (x.0, id(x.1))).collect()
}

fn main() -> Result<()> {
    let a = args();
    match a[0].as_str() {
        "prepare" => prepare(num(&a, 1, 0), &a[2])?,
        // run signs|codes SETS GLANCE MIDDLE K LAST [READ AHEAD]     MIDDLE 0: no 4-bit step
        "run" => {
            let (signs, sets, glance, middle, k, last) = (a[1] == "signs", num(&a, 2, 1), num(&a, 3, 6000), num(&a, 4, 0), num(&a, 5, 500), a[6].as_str());
            let start = Instant::now();
            let all: Vec<Held> = (0..sets).map(|s| held(s, signs, middle > 0)).collect::<Result<_>>()?;
            let db = Last::open(last, num(&a, 7, 0))?;
            let name = json!({"lib": a[1], "glance": if signs { 0 } else { glance }, "four_bits_for": middle, "k": k, "last": last, "ahead": num(&a, 7, 0)});
            measure(name, sets, 100, start, &|q, n| {
                let mut near = Vec::new();
                for (s, h) in all.iter().enumerate() {
                    near.extend(first(h, s, q, glance, middle, k));
                }
                db.best(q, &merge(near, k), n)
            })?;
        }
        // plan: which way Postgres takes for the reading ahead, by the names of its steps
        "plan" => {
            let mut c = pg()?;
            let ids: Vec<i64> = (0..500).map(|i| i * 1_171 % rows() as i64).collect();
            let v = pgvector::Vector::from(vec![1.0f32; DIMS]);
            for off in [false, true] {
                if off { c.batch_execute("SET enable_indexscan = off; SET enable_seqscan = off")?; }
                let rows = c.query("EXPLAIN SELECT rid, v <=> $1 FROM full_in WHERE rid = ANY($2::bigint[])", &[&v, &ids])?;
                say(json!({"step": "plan", "bitmap_asked": off, "steps": rows.iter().map(|r| r.get::<_, String>(0).split("  (").next().unwrap_or("").split(" on ").next().unwrap_or("").trim().to_string()).filter(|s| !s.contains("Cond")).collect::<Vec<_>>()}));
            }
        }
        _ => return Err(anyhow!("unknown")),
    }
    Ok(())
}
