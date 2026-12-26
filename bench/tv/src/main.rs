use common::*;
use serde_json::json;
use std::{path::Path, sync::Arc, time::Instant};
use tantivy::{collector::{Count, TopDocs}, query::{BooleanQuery, ConstScoreQuery, Occur, Query as TQ, TermQuery}, schema::*, Index, IndexReader, IndexWriter, TantivyDocument, Term};

fn schema(stored: bool) -> Schema {
    let mut b = Schema::builder();
    b.add_u64_field("id", FAST | STORED); b.add_u64_field("file", INDEXED); b.add_u64_field("base", INDEXED);
    let ix = TextFieldIndexing::default().set_tokenizer("whitespace").set_index_option(IndexRecordOption::WithFreqs);
    let mut t = TextOptions::default().set_indexing_options(ix); if stored { t = t.set_stored(); }
    b.add_text_field("text", t); b.build()
}
fn doc(s: &Schema, x: &Row) -> TantivyDocument {
    let f = |n| s.get_field(n).unwrap(); let mut d = TantivyDocument::default();
    d.add_u64(f("id"), x.id); d.add_u64(f("file"), x.file); d.add_u64(f("base"), x.base); d.add_text(f("text"), &x.text); d
}
fn text_q(s: &Schema, q: &str) -> Box<dyn TQ> {
    let f = s.get_field("text").unwrap();
    Box::new(BooleanQuery::new(q.split_whitespace().map(|w| (Occur::Should, Box::new(TermQuery::new(Term::from_field_text(f, w), IndexRecordOption::WithFreqs)) as Box<dyn TQ>)).collect()))
}
fn searcher(ix: &Index, rd: &IndexReader) -> SearchFn {
    let (s, rd) = (ix.schema(), rd.clone());
    Arc::new(move |q, bases| {
        let mut query = text_q(&s, q);
        if let Some(b) = bases {
            let f = s.get_field("base").unwrap();
            let inb = BooleanQuery::new(b.iter().map(|b| (Occur::Should, Box::new(TermQuery::new(Term::from_field_u64(f, *b), IndexRecordOption::Basic)) as Box<dyn TQ>)).collect());
            query = Box::new(BooleanQuery::new(vec![(Occur::Must, query), (Occur::Must, Box::new(ConstScoreQuery::new(Box::new(inb), 0.0)))]));
        }
        let se = rd.searcher(); let hits = se.search(&query, &TopDocs::with_limit(150).order_by_score()).unwrap();
        let cols: Vec<_> = se.segment_readers().iter().map(|r| r.fast_fields().u64("id").unwrap()).collect();
        hits.iter().map(|(_, a)| cols[a.segment_ord as usize].first(a.doc_id).unwrap()).collect()
    })
}
fn count(ix: &Index, rd: &IndexReader, w: &str) -> usize { rd.searcher().search(&text_q(&ix.schema(), w), &Count).unwrap() }
fn build(dir: &str, rows: impl Iterator<Item = Row>, stored: bool, threads: usize, budget: usize) -> Index {
    let _ = std::fs::remove_dir_all(dir); std::fs::create_dir_all(dir).unwrap(); let s = schema(stored); let ix = Index::create_in_dir(dir, s.clone()).unwrap();
    let mut w: IndexWriter = ix.writer_with_num_threads(threads, budget).unwrap(); for x in rows { w.add_document(doc(&s, &x)).unwrap(); }
    w.commit().unwrap(); w.wait_merging_threads().unwrap(); ix
}
fn main() {
    let a: Vec<String> = std::env::args().collect(); let (cmd, data, dir) = (a[1].as_str(), a[2].as_str(), a[3].as_str());
    let open = || { let ix = Index::open_in_dir(dir).unwrap(); let rd = ix.reader().unwrap(); (ix, rd) };
    match cmd {
        "build" => {
            let t = Instant::now(); let ix = build(dir, rows(&format!("{data}/corpus.jsonl")), false, 2, 256_000_000); let s = secs(t); let rd = ix.reader().unwrap();
            emit("build", json!({"seconds": s, "memory": mem(), "docs": rd.searcher().num_docs(), "segments": rd.searcher().segment_readers().len(), "disk_bytes": disk(Path::new(dir))}));
        }
        "search" | "cold" => {
            let qs = queries(data); let t = Instant::now(); let (ix, rd) = open(); let f = searcher(&ix, &rd); f(&qs[0].text, None); let o = secs(t); let m = mem();
            if cmd == "cold" { emit(&a[4], json!({"open_s": o, "cold": cold(&f, &qs)})); return; }
            emit(&a[5], json!({"open_s": o, "idle": m, "search": bench(&f, &qs, &a[4])}));
        }
        "delete" => {
            let (ix, rd) = open(); let s = ix.schema(); let before = [count(&ix, &rd, "marker000123"), count(&ix, &rd, "marker000222"), rd.searcher().num_docs() as usize]; let mut out = json!({"before": before});
            for n in [1u64, 100] {
                let t = Instant::now(); let mut w: IndexWriter = ix.writer_with_num_threads(1, 64_000_000).unwrap();
                for f in 123..123 + n { w.delete_term(Term::from_field_u64(s.get_field("file").unwrap(), f)); }
                w.commit().unwrap(); rd.reload().unwrap(); let hid = secs(t); let t = Instant::now();
                let ids = ix.searchable_segment_ids().unwrap(); w.merge(&ids).wait().unwrap(); w.garbage_collect_files().wait().unwrap(); w.wait_merging_threads().unwrap(); rd.reload().unwrap();
                out[format!("delete_{n}")] = json!({"hidden_s": hid, "full_rewrite_s": secs(t), "marker123": count(&ix, &rd, "marker000123"), "marker222": count(&ix, &rd, "marker000222"), "docs": rd.searcher().num_docs(), "max_docs": rd.searcher().segment_readers().iter().map(|r| r.max_doc()).sum::<u32>()});
            }
            emit("delete", out);
        }
        "fresh" => {
            let (ix, rd) = open(); let s = ix.schema(); let qs = queries(data); let f = searcher(&ix, &rd); let new: Vec<Row> = rows(&format!("{data}/new_file.jsonl")).collect(); let marker = format!("marker{:06}", new[0].file);
            let v = under_load(&f, &qs, || { let t = Instant::now(); let mut w: IndexWriter = ix.writer_with_num_threads(1, 64_000_000).unwrap(); for x in &new { w.add_document(doc(&s, x)).unwrap(); } w.commit().unwrap(); rd.reload().unwrap(); let n = count(&ix, &rd, &marker); let found = secs(t); w.wait_merging_threads().unwrap(); json!({"found": n, "found_s": found}) });
            emit("fresh", v);
        }
        "crashwrite" => {
            let (ix, _) = open(); let s = ix.schema(); let new: Vec<Row> = rows(&format!("{data}/new_file.jsonl")).collect(); let mut w: IndexWriter = ix.writer_with_num_threads(1, 64_000_000).unwrap();
            for n in 0..100000u64 { for x in &new { let mut y = x.clone(); y.text = format!("{} crash{n:06}", x.text); w.add_document(doc(&s, &y)).unwrap(); } w.commit().unwrap(); emit("committed", json!(n)); }
        }
        "crashcheck" => {
            let (ix, rd) = open(); let last: i64 = a[4].parse().unwrap(); let lost = (0..=last).filter(|n| count(&ix, &rd, &format!("crash{n:06}")) != 40).count();
            let qs = queries(data); let f = searcher(&ix, &rd); let hits: usize = qs[..100].iter().map(|q| f(&q.text, None).len()).sum();
            emit("crashcheck", json!({"docs": rd.searcher().num_docs(), "committed_files": last + 1, "lost_files": lost, "marker123": count(&ix, &rd, "marker000123"), "hits100": hits}));
        }
        "bases" => {
            let qs = queries(data); let all: Vec<Row> = rows(&format!("{data}/corpus.jsonl")).collect(); let t = Instant::now();
            for b in 0..20u64 { build(&format!("{dir}/{b}"), all.iter().filter(|x| x.base == b).cloned(), false, 1, 64_000_000); }
            emit("bases_build", json!({"seconds": secs(t), "disk_bytes": disk(Path::new(dir))}));
            let _ = qs;
        }
        "basesearch" => {
            let qs: Vec<Query> = queries(data).into_iter().filter(|q| q.bases.len() == 1).collect(); let t = Instant::now();
            let fs: Vec<SearchFn> = (0..20).map(|b| { let ix = Index::open_in_dir(format!("{dir}/{b}")).unwrap(); let rd = ix.reader().unwrap(); searcher(&ix, &rd) }).collect(); let o = secs(t); let m = mem();
            let f: SearchFn = Arc::new(move |q, b| fs[b.unwrap()[0] as usize](q, None)); load(&f, &qs, true, 1); let x = load(&f, &qs, true, 1); let y = load(&f, &qs, true, 8);
            emit("bases_search", json!({"open_all_s": o, "idle": m, "one": pct(&x.0), "eight": pct(&y.0), "qps8": y.1, "memory": mem()}));
        }
        "many" => {
            let n: usize = a[4].parse().unwrap(); let some: Vec<Row> = rows(&format!("{data}/corpus.jsonl")).take(40).collect(); let mut keep = Vec::new(); let t = Instant::now();
            for i in 0..n { build(&format!("{dir}/{i}"), some.iter().cloned(), false, 1, 15_000_000); } let b = secs(t); let t = Instant::now();
            for i in 0..n { let ix = Index::open_in_dir(format!("{dir}/{i}")).unwrap(); let rd = ix.reader().unwrap(); let f = searcher(&ix, &rd); f(&some[0].text, None); keep.push(f); }
            emit("many", json!({"indexes": n, "build_s": b, "open_s": secs(t), "disk_bytes": disk(Path::new(dir)), "memory_all_open": mem()}));
        }
        "canary" => {
            let mut some: Vec<Row> = rows(&format!("{data}/corpus.jsonl")).take(2000).collect(); some[500].text.push(' '); some[500].text.push_str(canary()); some[500].file = 999999;
            let ix = build(dir, some.into_iter(), true, 1, 64_000_000); let rd = ix.reader().unwrap(); let p = Path::new(dir); let before = (count(&ix, &rd, canary()), files_with(p, canary().as_bytes()));
            let mut w: IndexWriter = ix.writer_with_num_threads(1, 64_000_000).unwrap(); w.delete_term(Term::from_field_u64(ix.schema().get_field("file").unwrap(), 999999)); w.commit().unwrap(); rd.reload().unwrap(); let hidden = (count(&ix, &rd, canary()), files_with(p, canary().as_bytes()));
            let ids = ix.searchable_segment_ids().unwrap(); w.merge(&ids).wait().unwrap(); w.garbage_collect_files().wait().unwrap(); w.wait_merging_threads().unwrap(); rd.reload().unwrap();
            drop(rd); let ix = Index::open_in_dir(dir).unwrap(); let mut w: IndexWriter = ix.writer_with_num_threads(1, 64_000_000).unwrap(); w.commit().unwrap(); w.garbage_collect_files().wait().unwrap(); let rd = ix.reader().unwrap();
            emit("canary", json!({"before_count_files": before, "after_delete": hidden, "after_rewrite": (count(&ix, &rd, canary()), files_with(p, canary().as_bytes())), "docs": rd.searcher().num_docs()}));
        }
        _ => panic!("command"),
    }
}
