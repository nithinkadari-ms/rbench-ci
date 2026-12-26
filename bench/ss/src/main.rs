use common::*;
use seekstorm::prelude::*;
use serde_json::{Value, json};
use std::{path::Path, sync::Arc, time::Instant};
use tokio::runtime::Handle;

fn schema(stored: bool) -> Vec<SchemaField> {
    vec![
        SchemaField::new("text").field_type(FieldType::Text).store(stored).index_lexical(true).longest(true),
        SchemaField::new("base").field_type(FieldType::String16).store(false).index_lexical(false).facet(true),
        SchemaField::new("file").field_type(FieldType::U32).store(false).index_lexical(false).facet(true),
    ]
}
fn doc(x: &Row) -> Document {
    let mut d = Document::new(); d.insert("text".into(), json!(x.text)); d.insert("base".into(), json!(x.base.to_string())); d.insert("file".into(), json!(x.file)); d
}
async fn create(dir: &str, stored: bool, shards: usize) -> IndexArc {
    let _ = std::fs::remove_dir_all(dir); std::fs::create_dir_all(dir).unwrap();
    let c = IndexConfig { name: "test".into(), tokenizer: TokenizerType::Whitespace, stemmer: StemmerType::None, stop_words: StopwordType::None, frequent_words: FrequentwordType::None,
        ngram_indexing: NgramSet::SingleTerm as u8, access_type: AccessType::Mmap, ..Default::default() };
    let s = schema(stored); let b = create_index(Path::new(dir), c, &s, &[]).mute(true);
    if shards > 0 { b.force_shard_number(shards).await.unwrap() } else { b.await.unwrap() }
}
fn request<'a>(q: &'a str, bases: Option<&[u64]>, k: usize, fresh: bool, count: bool) -> SearchRequest<'a> {
    SearchRequest { query_string: q, length: k, query_type_default: QueryType::Union, result_type: if count { ResultType::TopkCount } else { ResultType::Topk }, include_uncommitted: fresh, return_documents: None,
        facet_filter: bases.map(|b| vec![FacetFilter::String16 { field: "base".into(), filter: b.iter().map(|x| x.to_string()).collect() }]).unwrap_or_default(), ..Default::default() }
}
fn searcher(ix: &IndexArc, fresh: bool) -> SearchFn {
    let (ix, h) = (ix.clone(), Handle::current());
    Arc::new(move |q, bases| h.block_on(ix.search(request(q, bases, 150, fresh, false))).results.iter().map(|r| r.doc_id as u64).collect())
}
async fn count(ix: &IndexArc, w: &str) -> usize { ix.search(request(w, None, 150, true, true)).await.count_total }
async fn file_ids(ix: &IndexArc, from: u32, to: u32) -> Vec<u64> {
    let r = ix.search(SearchRequest { query_string: "", enable_empty_query: true, length: 100_000, result_type: ResultType::TopkCount, include_uncommitted: true, return_documents: None, facet_filter: vec![FacetFilter::U32 { field: "file".into(), filter: from..to }], ..Default::default() }).await;
    r.results.iter().map(|r| r.doc_id as u64).collect()
}
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T { tokio::task::spawn_blocking(f).await.unwrap() }

#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect(); let (cmd, data, dir) = (a[1].as_str(), a[2].clone(), a[3].clone()); let p = Path::new(&dir);
    let opt = |i: usize| a.get(i).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
    match cmd {
        "build" => {
            let t = Instant::now(); let ix = create(&dir, a.get(5).is_some_and(|x| x == "stored"), opt(4)).await;
            for x in rows(&format!("{data}/corpus.jsonl")) { ix.index_document(doc(&x), FileType::None).await; }
            ix.commit().await; let s = secs(t); let m = mem(); let shards = ix.read().await.shard_count().await; let docs = ix.read().await.current_doc_count().await; ix.close().await;
            emit("build", json!({"seconds": s, "memory": m, "docs": docs, "shards": shards, "disk_bytes": disk(p), "disk_allocated": disk_blocks(p), "access": "mmap"}));
        }
        "search" | "cold" => {
            let qs = queries(&data); let t = Instant::now(); let ix = open_index(p).await.unwrap(); ix.search(request(&qs[0].text, None, 150, false, false)).await; let o = secs(t); let m = mem(); let f = searcher(&ix, false);
            if cmd == "cold" { emit(&a[4], json!({"open_s": o, "cold": blocking(move || cold(&f, &qs)).await})); return; }
            let unknown = ix.search(request(&qs[0].text, Some(&[777]), 150, false, true)).await.count_total; let docs = ix.read().await.current_doc_count().await;
            let ans = a[4].clone(); let v = blocking(move || bench(&f, &qs, &ans)).await; emit(&a[5], json!({"open_s": o, "idle": m, "docs": docs, "hits_for_unknown_base": unknown, "search": v}));
        }
        "delete" => {
            let ix = open_index(p).await.unwrap(); let docs = |ix: IndexArc| async move { ix.read().await.current_doc_count().await };
            let mut out = json!({"before": [count(&ix, "marker000123").await, count(&ix, "marker000222").await, docs(ix.clone()).await], "disk_before": disk(p)});
            for n in [1u32, 100] {
                let t = Instant::now(); let ids = file_ids(&ix, 123, 123 + n).await; let look = secs(t); let t = Instant::now(); let found = ids.len(); ix.delete_documents(ids).await; let hid = secs(t);
                out[format!("delete_{n}")] = json!({"lookup_s": look, "ids_found": found, "delete_s": hid, "marker123": count(&ix, "marker000123").await, "marker222": count(&ix, "marker000222").await, "docs": docs(ix.clone()).await});
            }
            ix.commit().await; ix.close().await; drop(ix); let ix = open_index(p).await.unwrap();
            out["after_reopen"] = json!({"marker123": count(&ix, "marker000123").await, "docs": docs(ix.clone()).await, "indexed": ix.read().await.indexed_doc_count().await, "disk": disk(p)}); emit("delete", out);
        }
        "fresh" => {
            let ix = open_index(p).await.unwrap(); let qs = queries(&data); let new: Vec<Row> = rows(&format!("{data}/new_file.jsonl")).collect(); let marker = format!("marker{:06}", new[0].file); let f = searcher(&ix, true); let h = Handle::current(); let i2 = ix.clone();
            let v = blocking(move || { let ix = i2;
                let a = under_load(&f, &qs, || h.block_on(async { let t = Instant::now(); for x in &new { ix.index_document(doc(x), FileType::None).await; } let mut n = 0; while n < 4 && t.elapsed().as_secs() < 20 { n = count(&ix, &marker).await; } json!({"found": n, "found_s": secs(t)}) }));
                let b = under_load(&f, &qs, || h.block_on(async { let t = Instant::now(); ix.commit().await; json!({"commit_s": secs(t), "found": count(&ix, &marker).await}) }));
                json!({"uncommitted": a, "commit": b}) }).await;
            emit("fresh", v);
        }
        "crashwrite" => {
            let ix = open_index(p).await.unwrap(); let new: Vec<Row> = rows(&format!("{data}/new_file.jsonl")).collect();
            for n in 0..100000u64 { for x in &new { let mut y = x.clone(); y.text = format!("{} crash{n:06}", x.text); ix.index_document(doc(&y), FileType::None).await; } ix.commit().await; emit("committed", json!(n)); }
        }
        "crashcheck" => {
            let ix = open_index(p).await.unwrap(); let last: i64 = a[4].parse().unwrap(); let mut lost = 0; for n in 0..=last { if count(&ix, &format!("crash{n:06}")).await != 40 { lost += 1; } }
            let qs = queries(&data); let mut hits = 0; for q in &qs[..100] { hits += ix.search(request(&q.text, None, 150, true, false)).await.results.len(); }
            let docs = ix.read().await.current_doc_count().await; emit("crashcheck", json!({"docs": docs, "committed_files": last + 1, "lost_files": lost, "marker123": count(&ix, "marker000123").await, "hits100": hits}));
        }
        "bases" => {
            let all: Vec<Row> = rows(&format!("{data}/corpus.jsonl")).collect(); let t = Instant::now(); let mut m = Value::Null;
            for b in 0..20u64 { let ix = create(&format!("{dir}/{b}"), false, opt(4)).await; for x in all.iter().filter(|x| x.base == b) { ix.index_document(doc(x), FileType::None).await; } ix.commit().await; if b == 19 { m = mem(); } ix.close().await; }
            emit("bases_build", json!({"seconds": secs(t), "disk_bytes": disk(p), "disk_allocated": disk_blocks(p), "memory": m}));
        }
        "basesearch" => {
            let qs: Vec<Query> = queries(&data).into_iter().filter(|q| q.bases.len() == 1).collect(); let t = Instant::now(); let mut fs = Vec::new();
            for b in 0..20 { fs.push(searcher(&open_index(Path::new(&format!("{dir}/{b}"))).await.unwrap(), false)); } let o = secs(t); let m = mem();
            let f: SearchFn = Arc::new(move |q, b| fs[b.unwrap()[0] as usize](q, None)); let v = blocking(move || { load(&f, &qs, true, 1); let x = load(&f, &qs, true, 1); let y = load(&f, &qs, true, 8); json!({"one": pct(&x.0), "eight": pct(&y.0), "qps8": y.1}) }).await;
            emit("bases_search", json!({"open_all_s": o, "idle": m, "result": v, "memory": mem()}));
        }
        "many" => {
            let n = opt(4); let some: Vec<Row> = rows(&format!("{data}/corpus.jsonl")).take(40).collect(); let mut keep = Vec::new(); let t = Instant::now();
            for i in 0..n { let ix = create(&format!("{dir}/{i}"), false, opt(5)).await; for x in &some { ix.index_document(doc(x), FileType::None).await; } ix.commit().await; ix.close().await; } let b = secs(t); let t = Instant::now();
            for i in 0..n { let ix = open_index(Path::new(&format!("{dir}/{i}"))).await.unwrap(); ix.search(request(&some[0].text, None, 150, false, false)).await; keep.push(ix); }
            emit("many", json!({"indexes": n, "shards_each": opt(5), "build_s": b, "open_s": secs(t), "disk_bytes": disk(p), "disk_allocated": disk_blocks(p), "memory_all_open": mem()}));
        }
        "canary" => {
            let mut some: Vec<Row> = rows(&format!("{data}/corpus.jsonl")).take(2000).collect(); some[500].text.push(' '); some[500].text.push_str(canary()); some[500].file = 999999; let c = canary().as_bytes();
            let ix = create(&dir, true, 1).await; for x in &some { ix.index_document(doc(x), FileType::None).await; } ix.commit().await; let before = (count(&ix, canary()).await, files_with(p, c));
            let ids = file_ids(&ix, 999999, 1000000).await; ix.delete_documents(ids.clone()).await; let hidden = (count(&ix, canary()).await, files_with(p, c));
            for x in &some[..80] { ix.index_document(doc(x), FileType::None).await; } ix.commit().await; ix.close().await; drop(ix); let ix = open_index(p).await.unwrap(); let after = (count(&ix, canary()).await, files_with(p, c)); ix.close().await; drop(ix);
            let mut undo = 0; for f in walk(p) { if f.ends_with("delete.bin") { std::fs::File::create(&f).unwrap(); undo += 1; } } let ix = open_index(p).await.unwrap();
            emit("canary", json!({"ids": ids, "before_count_files": before, "after_delete": hidden, "after_commit_close_reopen": after, "delete_files_emptied": undo, "count_after_emptying_delete_bin": count(&ix, canary()).await}));
        }
        "vecbuild" => {
            let dim = 1024usize; let bytes = std::fs::read(format!("{data}/vec.f32")).unwrap(); let _ = std::fs::remove_dir_all(p); std::fs::create_dir_all(p).unwrap();
            let q = match a[4].as_str() { "i8" => Quantization::ScalarQuantizationI8, "turbo" => Quantization::TurboQuantI8, _ => Quantization::None };
            let c = IndexConfig { name: "test".into(), clustering: if a[5] == "auto" { Clustering::Auto } else { Clustering::None }, inference: Inference::External { dimensions: dim, precision: Precision::F32, quantization: q, similarity: if a.get(6).is_some_and(|x| x == "cosine") { VectorSimilarity::Cosine } else { VectorSimilarity::Dot } }, ..Default::default() };
            let s = vec![SchemaField::new("vector").field_type(FieldType::Json).store(false).index_lexical(false).index_vector(true), SchemaField::new("n").field_type(FieldType::Text).store(false).index_lexical(true)];
            let ix = create_index(p, c, &s, &[]).mute(true).await.unwrap(); let t = Instant::now();
            for (i, v) in bytes.chunks_exact(dim * 4).enumerate() { let v: Vec<f32> = v.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(); let mut d = Document::new(); d.insert("vector".into(), json!(v)); d.insert("n".into(), json!(format!("n{}", i % 10))); ix.index_document(d, FileType::None).await; }
            ix.commit().await; let s = secs(t); let m = mem(); let n = ix.read().await.indexed_vector_count().await; ix.close().await; emit("vecbuild", json!({"kind": format!("{}-{}", a[4], a[5]), "seconds": s, "vectors": n, "memory": m, "disk_bytes": disk(p)}));
        }
        "vecsearch" => {
            let dim = 1024usize; let fl = |f: &str| std::fs::read(format!("{data}/{f}")).unwrap(); let q: Vec<Vec<f32>> = fl("q.f32").chunks_exact(dim * 4).map(|v| v.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()).collect();
            let truth: Vec<Vec<u64>> = fl("truth.u32").chunks_exact(150 * 4).map(|v| v.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as u64).collect()).collect();
            let t = Instant::now(); let ix = open_index(p).await.unwrap(); let o = secs(t); let idle = mem(); let mut out = Vec::new(); let probes: Vec<usize> = a[4].split(',').map(|x| x.parse().unwrap()).collect();
            for np in probes { let mut ms = Vec::new(); let mut hit = 0; let mut seen = 0; let mut returned = 0; for pass in 0..2 { for (i, v) in q.iter().enumerate() {
                let r = SearchRequest { query_string: "", query_vector: Some(QueryVector::VecF32(v.clone())), length: 150, result_type: ResultType::Topk, return_documents: None, search_mode: SearchMode::Vector { similarity_threshold: None, ann_mode: if np == 0 { AnnMode::All } else { AnnMode::Nprobe(np) } }, ..Default::default() };
                let t = Instant::now(); let r = ix.search(r).await; if pass == 1 { ms.push(t.elapsed().as_secs_f64() * 1000.0); seen += r.observed_vector_count; returned += r.results.len(); hit += r.results.iter().filter(|x| truth[i].contains(&(x.doc_id as u64))).count(); }
            } } out.push(json!({"nprobe": np, "recall150": hit as f64 / (150 * q.len()) as f64, "ms": pct(&ms), "vectors_seen": seen / q.len(), "returned": returned / q.len()})); }
            emit("vecsearch", json!({"index": dir, "open_s": o, "idle": idle, "runs": out, "memory": mem()}));
        }
        _ => panic!("command"),
    }
}
fn walk(p: &Path) -> Vec<std::path::PathBuf> { let mut v = Vec::new(); for e in std::fs::read_dir(p).unwrap().flatten() { if e.path().is_dir() { v.extend(walk(&e.path())) } else { v.push(e.path()) } } v }
