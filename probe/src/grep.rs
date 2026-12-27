//! Finding a pattern in every passage: reading all the text against a three-letter index and a check of its candidates.
use std::time::Instant;

use regex::RegexBuilder;
use serde_json::json;
use tantivy::collector::DocSetCollector;
use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
use tantivy::schema::{IndexRecordOption, STORED, Schema, TextFieldIndexing, TextOptions, Value};
use tantivy::tokenizer::{LowerCaser, NgramTokenizer, TextAnalyzer};
use tantivy::{Index, TantivyDocument, Term};

use crate::pct;

pub fn run(dir: &str) -> anyhow::Result<()> {
    let docs = crate::read(&format!("{dir}/corpus.jsonl"))?;
    let bytes: usize = docs.iter().map(|d| d.1.len()).sum();
    let mut b = Schema::builder();
    let o = TextOptions::default().set_indexing_options(
        TextFieldIndexing::default().set_tokenizer("tri").set_index_option(IndexRecordOption::Basic).set_fieldnorms(false));
    let f = b.add_text_field("tri", o);
    let stored = b.add_text_field("stored", TextOptions::default() | STORED);
    let schema = b.build();
    let mut sizes = Vec::new();
    let mut kept = None;
    for with_text in [false, true] {
        let d = format!("{dir}/grep_{with_text}");
        std::fs::create_dir_all(&d)?;
        let index = Index::create_in_dir(&d, schema.clone())?;
        index.tokenizers().register("tri", TextAnalyzer::builder(NgramTokenizer::new(3, 3, false)?).filter(LowerCaser).build());
        let t = Instant::now();
        let mut w = index.writer_with_num_threads::<TantivyDocument>(1, 1_500_000_000)?;
        for (_, text, _) in &docs {
            let mut x = TantivyDocument::default();
            if with_text { x.add_text(stored, text) } else { x.add_text(f, text) }
            w.add_document(x)?;
        }
        w.commit()?;
        let ids = index.searchable_segment_ids()?;
        if ids.len() > 1 { w.merge(&ids).wait()?; }
        w.garbage_collect_files().wait()?;
        w.wait_merging_threads()?;
        let size: u64 = std::fs::read_dir(&d)?.filter_map(|e| e.ok()?.metadata().ok()).map(|m| m.len()).sum();
        sizes.push(json!({"text_only": with_text, "mb": size / 1_000_000, "build_s": (t.elapsed().as_secs_f64() * 10.0).round() / 10.0}));
        if with_text { kept.as_mut().map(|k: &mut Vec<Index>| k.push(index)); } else { kept = Some(vec![index]) }
    }
    let kept = kept.unwrap_or_default();
    let tri = kept[0].reader()?.searcher();
    let store = kept[1].reader()?.searcher();
    anyhow::ensure!(tri.segment_readers().len() == 1 && store.segment_readers().len() == 1);
    // substrings that occur: slices of 6 to 14 letters out of passages; some that do not occur; some common words
    let mut needles: Vec<(String, &str)> = Vec::new();
    for i in 0..40usize {
        let text: Vec<char> = docs[(i * 7919 + 13) % docs.len()].1.chars().collect();
        let n = 6 + i % 9;
        if text.len() > n + 20 { needles.push((text[(i * 31) % (text.len() - n)..][..n].iter().collect(), "slice")); }
    }
    for w in ["qzxvw-77", "invoice no. 88123", "xylqqr", "zzyzx-9912", "ref:4471-b"] { needles.push((w.into(), "absent")); }
    for w in ["president", "the city of", "in 1998", "percent", "ing"] { needles.push((w.into(), "common")); }
    let mut rows: Vec<(String, [Vec<f64>; 4], usize, usize)> = Vec::new();
    for (needle, kind) in &needles {
        let re = RegexBuilder::new(&regex::escape(needle)).case_insensitive(true).build()?;
        let t = Instant::now();
        let one = docs.iter().filter(|d| re.is_match(&d.1)).count();
        let a = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let four: usize = std::thread::scope(|s| {
            let hs: Vec<_> = docs.chunks(docs.len().div_ceil(4)).map(|c| { let re = re.clone(); s.spawn(move || c.iter().filter(|d| re.is_match(&d.1)).count()) }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        let b = t.elapsed().as_secs_f64() * 1000.0;
        // the stored text of a keyword part, unpacked while reading, 4 threads
        let t = Instant::now();
        let max = store.segment_reader(0).max_doc();
        let from_store: usize = std::thread::scope(|s| {
            let hs: Vec<_> = (0..4u32).map(|p| { let re = re.clone(); let store = &store; s.spawn(move || {
                let r = store.segment_reader(0).get_store_reader(2).unwrap();
                let mut n = 0;
                for id in (max / 4 + 1) * p..((max / 4 + 1) * (p + 1)).min(max) {
                    let d: TantivyDocument = r.get(id).unwrap();
                    if d.get_first(stored).and_then(|v| v.as_str()).is_some_and(|t| re.is_match(t)) { n += 1 }
                }
                n
            }) }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        let c = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let low: Vec<char> = needle.to_lowercase().chars().collect();
        let mut grams: Vec<String> = low.windows(3).map(|g| g.iter().collect()).collect();
        grams.sort(); grams.dedup();
        let clauses: Vec<(Occur, Box<dyn Query>)> = grams.iter().map(|g| (Occur::Must, Box::new(TermQuery::new(Term::from_field_text(f, g), IndexRecordOption::Basic)) as Box<dyn Query>)).collect();
        let candidates = tri.search(&BooleanQuery::new(clauses), &DocSetCollector)?;
        let found = candidates.iter().filter(|a| re.is_match(&docs[a.doc_id as usize].1)).count();
        let d = t.elapsed().as_secs_f64() * 1000.0;
        anyhow::ensure!(one == four && one == from_store, "{needle}: {one} {four} {from_store}");
        if found != one { println!("{}", json!({"test": "grep", "differs": needle, "index": found, "truth": one})); }
        match rows.iter_mut().find(|r| r.0 == *kind) {
            Some(r) => { for (v, x) in r.1.iter_mut().zip([a, b, c, d]) { v.push(x) } r.2 += candidates.len(); r.3 += found }
            None => rows.push((kind.to_string(), [vec![a], vec![b], vec![c], vec![d]], candidates.len(), found)),
        }
    }
    for (kind, mut v, cand, found) in rows {
        let n = v[0].len();
        println!("{}", json!({"test": "grep", "passages": docs.len(), "text_mb": bytes / 1_000_000, "needles": kind, "count": n, "candidates": cand, "matches": found,
            "ms_read_all_1_thread": pct(&mut v[0]), "ms_read_all_4": pct(&mut v[1]), "ms_unpack_store_4": pct(&mut v[2]), "ms_three_letter_index_1": pct(&mut v[3])}));
    }
    println!("{}", json!({"test": "grep_size", "parts": sizes}));
    Ok(())
}
