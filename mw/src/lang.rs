//! mw lang DIR: keyword lists for a language with our own cutting (today), our cutting on folded characters, charabia's words,
//! and both together; and the words of each text, for the "no file contains" check.
use contextual_index::stemmed_terms;
use contextual_retrieve::router::keywords;
use serde_json::{Value, json};
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
use tantivy::schema::{IndexRecordOption, STORED, Schema, TextFieldIndexing, TextOptions, Value as _};
use tantivy::{Index, IndexWriter, TantivyDocument, Term};

pub fn lang(dir: &str) -> anyhow::Result<()> {
    let (docs, qs, tok) = (crate::read(&format!("{dir}/corpus.jsonl"))?, crate::read(&format!("{dir}/queries.jsonl"))?, crate::read(&format!("{dir}/tok.jsonl"))?);
    let g = |v: &Value, k: &str| v[k].as_str().unwrap_or("").to_string();
    let long = |t: Vec<String>| t.into_iter().filter(|w| w.len() <= 200).collect::<Vec<_>>();
    // Three ways to cut: [title, text] each.
    let cut = |v: &Value, t: &Value| -> [[Vec<String>; 2]; 3] {
        let w = |x: String| x.split(' ').filter(|w| !w.is_empty()).map(String::from).collect::<Vec<_>>();
        [[long(stemmed_terms(&g(v, "title"))), long(stemmed_terms(&g(v, "text")))], [long(stemmed_terms(&g(t, "tf"))), long(stemmed_terms(&g(t, "f")))], [long(w(g(t, "tw"))), long(w(g(t, "w")))]]
    };
    let mut b = Schema::builder();
    let number = b.add_u64_field("n", STORED);
    let plain = TextOptions::default().set_indexing_options(TextFieldIndexing::default().set_tokenizer("whitespace").set_index_option(IndexRecordOption::WithFreqs));
    let fields: Vec<[_; 2]> = (0..3).map(|i| [b.add_text_field(&format!("t{i}"), plain.clone()), b.add_text_field(&format!("b{i}"), plain.clone())]).collect();
    let index = Index::create_in_ram(b.build());
    let mut w: IndexWriter = index.writer_with_num_threads(1, 200_000_000)?;
    let mut terms = Vec::new();
    for (i, d) in docs.iter().enumerate() {
        let c = cut(d, &tok[i]);
        let mut doc = TantivyDocument::default();
        doc.add_u64(number, i as u64);
        for (f, x) in fields.iter().zip(&c) { for k in 0..2 { doc.add_text(f[k], x[k].join(" ")) } }
        w.add_document(doc)?;
        terms.push(json!(c.map(|x| x.concat())));
    }
    w.commit()?;
    let s = index.reader()?.searcher();
    let ways: [(&str, &[usize]); 5] = [("today", &[0]), ("folded", &[1]), ("charabia words", &[2]), ("today + charabia", &[0, 2]), ("folded + charabia", &[1, 2])];
    let (mut runs, mut asked) = (serde_json::Map::new(), Vec::new());
    for (name, _) in &ways { runs.insert((*name).into(), json!([])); }
    for (i, q) in qs.iter().enumerate() {
        let t = &tok[docs.len() + i];
        let c = cut(q, t);
        for (name, use_) in &ways {
            let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            for k in *use_ {
                let mut seen = std::collections::HashSet::new();
                for x in &c[*k][1] { if seen.insert(x) { for f in fields[*k] { clauses.push((Occur::Should, Box::new(TermQuery::new(Term::from_field_text(f, x), IndexRecordOption::WithFreqs)))) } } }
            }
            let l: Vec<u64> = s.search(&BooleanQuery::new(clauses), &TopDocs::with_limit(100).order_by_score())?.into_iter().map(|(_, a)| { let d: TantivyDocument = s.doc(a).unwrap(); d.get_first(number).and_then(|v| v.as_u64()).unwrap() }).collect();
            runs.get_mut(*name).unwrap().as_array_mut().unwrap().push(json!(l));
        }
        let of = |x: &str| keywords(x).iter().map(|k| json!([k, stemmed_terms(k)])).collect::<Vec<_>>();
        asked.push(json!({"today": of(&g(q, "text")), "folded": of(&g(t, "f")), "words": g(t, "w").split(' ').filter(|x| !x.is_empty()).map(|k| json!([k, stemmed_terms(k)])).collect::<Vec<_>>()}));
    }
    std::fs::write(format!("{dir}/runs.json"), json!(runs).to_string())?;
    std::fs::write(format!("{dir}/terms.json"), json!({"docs": terms, "asked": asked}).to_string())?;
    Ok(())
}
