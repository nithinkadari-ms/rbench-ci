//! Keyword lists for one language under several ways of cutting and stemming words.
//! Writes OUT: {variant: {query id: {"main": [passage ids], "body": [passage ids]}}}.
use std::collections::{HashMap, HashSet};

use rust_stemmers::{Algorithm, Stemmer};
use serde_json::json;
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
use tantivy::schema::{Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions};
use tantivy::tokenizer::{AsciiFoldingFilter, TextAnalyzer, TokenStream, WhitespaceTokenizer};
use tantivy::{Index, TantivyDocument, Term};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

const STOP: &str = "the and for are was were with that this from what which who whom how why when where does did has have had not all any can could should would will into about there their them they you your our its his her list show tell give find";

fn unspaced(c: char) -> bool {
    matches!(u32::from(c), 0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1100..=0x11FF | 0x1780..=0x17FF | 0x3040..=0x30FF
        | 0x3130..=0x318F | 0x31F0..=0x31FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7FF | 0xF900..=0xFAFF)
}

/// Runs of letters and digits; pairs of characters in scripts without spaces.
fn cut(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    let mut run: Vec<char> = Vec::new();
    let flush = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.len() == 1 {
            out.push(run[0].to_string());
        }
        out.extend(run.windows(2).map(|p| p.iter().collect::<String>()));
        run.clear();
    };
    for c in text.chars() {
        if c.is_alphanumeric() && !unspaced(c) {
            flush(&mut run, &mut out);
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            out.push(std::mem::take(&mut word));
        }
        if unspaced(c) { run.push(c) } else { flush(&mut run, &mut out) }
    }
    if !word.is_empty() {
        out.push(word);
    }
    flush(&mut run, &mut out);
    out
}

fn algorithm(lang: &str) -> Option<Algorithm> {
    Some(match lang {
        "ar" => Algorithm::Arabic, "de" => Algorithm::German, "el" => Algorithm::Greek, "en" => Algorithm::English,
        "es" => Algorithm::Spanish, "fi" => Algorithm::Finnish, "fr" => Algorithm::French, "ro" => Algorithm::Romanian,
        "ru" => Algorithm::Russian, "tr" => Algorithm::Turkish, _ => return None,
    })
}

/// Arabic letter forms, vowel marks and tatweel; decimal digits of any script to 0-9.
fn normal(word: &str) -> String {
    word.chars().filter_map(|c| match c {
        '\u{0622}' | '\u{0623}' | '\u{0625}' => Some('\u{0627}'),
        '\u{0629}' => Some('\u{0647}'),
        '\u{0649}' => Some('\u{064A}'),
        '\u{0640}' | '\u{064B}'..='\u{065F}' => None,
        '\u{0660}'..='\u{0669}' => char::from_digit(c as u32 - 0x0660, 10),
        '\u{06F0}'..='\u{06F9}' => char::from_digit(c as u32 - 0x06F0, 10),
        '\u{0966}'..='\u{096F}' => char::from_digit(c as u32 - 0x0966, 10),
        '\u{09E6}'..='\u{09EF}' => char::from_digit(c as u32 - 0x09E6, 10),
        '\u{0E50}'..='\u{0E59}' => char::from_digit(c as u32 - 0x0E50, 10),
        '\u{FF10}'..='\u{FF19}' => char::from_digit(c as u32 - 0xFF10, 10),
        c => Some(c),
    }).collect()
}

struct Tools {
    fold: TextAnalyzer,
    english: Stemmer,
    own: Option<Stemmer>,
}

impl Tools {
    fn fold(&mut self, words: &[String]) -> Vec<String> {
        let joined = words.join(" ");
        let mut s = self.fold.token_stream(&joined);
        let mut out = Vec::new();
        while s.advance() {
            out.push(s.token().text.clone());
        }
        out
    }

    fn terms(&mut self, how: &str, text: &str) -> Vec<String> {
        let text: String = text.nfc().collect();
        let lower = |w: Vec<String>| -> Vec<String> { w.into_iter().map(|w| w.to_lowercase()).collect() };
        let stem = |s: &Option<Stemmer>, w: Vec<String>| -> Vec<String> {
            match s { Some(s) => w.iter().map(|w| s.stem(w).into_owned()).collect(), None => w }
        };
        let out = match how {
            // as the engine does today: fold, then the English stemmer whatever the language
            "english" => { let w = self.fold(&lower(cut(&text))); w.iter().map(|w| self.english.stem(w).into_owned()).collect() }
            "none" => self.fold(&lower(cut(&text))),
            "own" => { let w = stem(&self.own, lower(cut(&text))); self.fold(&w) }
            "own_normal" => { let w = lower(cut(&text)).iter().map(|w| normal(w)).collect(); let w = stem(&self.own, w); self.fold(&w) }
            // Unicode word boundaries (keeps Indic words whole), then as own_normal; pairs in unspaced scripts
            "uax_normal" => {
                let mut w = Vec::new();
                for piece in text.unicode_words() {
                    if piece.chars().any(unspaced) { w.extend(cut(piece)) } else { w.push(normal(&piece.to_lowercase())) }
                }
                let w = stem(&self.own, w);
                self.fold(&w)
            }
            // dictionary words (what jieba, lindera and the Thai tokenizer do) in place of pairs
            "dictionary" => {
                let seg = icu_segmenter::WordSegmenter::new_auto(Default::default());
                let mut from = 0;
                let mut w = Vec::new();
                for at in seg.segment_str(&text) {
                    let piece = &text[from..at];
                    from = at;
                    if piece.chars().any(char::is_alphanumeric) { w.push(normal(&piece.to_lowercase())) }
                }
                let w = stem(&self.own, w);
                self.fold(&w)
            }
            other => panic!("{other}"),
        };
        out.into_iter().filter(|w| !w.is_empty() && w.len() <= 200).collect()
    }
}

fn raw(text: &str) -> Vec<String> {
    text.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).filter(|w| !w.is_empty()).collect()
}

fn content(query: &str) -> String {
    let stop: HashSet<&str> = STOP.split(' ').collect();
    query.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| { let n = w.chars().count(); (n >= 3 || (n >= 2 && w.chars().any(unspaced))) && !stop.contains(w.to_lowercase().as_str()) })
        .collect::<Vec<_>>().join(" ")
}

pub fn run(dir: &str, lang: &str, out: &str) -> anyhow::Result<()> {
    let docs = crate::read(&format!("{dir}/corpus.jsonl"))?;
    let qs = crate::read(&format!("{dir}/queries.jsonl"))?;
    let mut tools = Tools {
        fold: TextAnalyzer::builder(WhitespaceTokenizer::default()).filter(AsciiFoldingFilter).build(),
        english: Stemmer::create(Algorithm::English),
        own: algorithm(lang).map(Stemmer::create),
    };
    // Can the language be told from a file (here 20 passages) and from a question?
    let name = |t: &str| whatlang::detect(t).map_or("?", |i| i.lang().code());
    let mut files: HashMap<&str, usize> = HashMap::new();
    for chunk in docs.chunks(20) {
        *files.entry(name(&chunk.iter().map(|d| d.1.as_str()).collect::<Vec<_>>().join("\n"))).or_default() += 1;
    }
    let mut asked: HashMap<&str, usize> = HashMap::new();
    for q in &qs {
        *asked.entry(name(&q.1)).or_default() += 1;
    }
    println!("{}", json!({"test": "detect", "lang": lang, "files": files, "questions": asked}));

    let mut result = serde_json::Map::new();
    let single = ["english", "none", "own", "own_normal", "uax_normal", "dictionary"];
    for variant in single.iter().copied().chain(["both"]) {
        let hows: Vec<&str> = if variant == "both" { vec!["english", "uax_normal"] } else { vec![variant] };
        let mut b = Schema::builder();
        let o = || TextOptions::default().set_indexing_options(TextFieldIndexing::default().set_tokenizer("whitespace").set_index_option(IndexRecordOption::WithFreqs));
        let ident = b.add_text_field("ident", o());
        let fields: Vec<(Field, Field)> = hows.iter().map(|h| (b.add_text_field(&format!("text_{h}"), o()), b.add_text_field(&format!("title_{h}"), o()))).collect();
        let index = Index::create_in_ram(b.build());
        let mut w = index.writer_with_num_threads::<TantivyDocument>(1, 1_000_000_000)?;
        let t = std::time::Instant::now();
        for (_, text, title) in &docs {
            let mut d = TantivyDocument::default();
            d.add_text(ident, raw(text).join(" "));
            for (h, (a, c)) in hows.iter().zip(&fields) {
                d.add_text(*a, tools.terms(h, text).join(" "));
                d.add_text(*c, tools.terms(h, title).join(" "));
            }
            w.add_document(d)?;
        }
        w.commit()?;
        let ids = index.searchable_segment_ids()?;
        if ids.len() > 1 { w.merge(&ids).wait()?; }
        w.wait_merging_threads()?;
        let s = index.reader()?.searcher();
        anyhow::ensure!(s.segment_readers().len() == 1);
        let bytes: u64 = s.space_usage()?.total().get_bytes();
        eprintln!("{lang} {variant}: {:.1} s, {} MB", t.elapsed().as_secs_f64(), bytes / 1_000_000);
        let find = |wanted: Vec<(Field, Vec<String>)>| -> anyhow::Result<Vec<String>> {
            let mut seen = HashSet::new();
            let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            for (f, terms) in wanted {
                for t in terms {
                    if seen.insert((f, t.clone())) {
                        clauses.push((Occur::Should, Box::new(TermQuery::new(Term::from_field_text(f, &t), IndexRecordOption::WithFreqs))));
                    }
                }
            }
            if clauses.is_empty() { return Ok(Vec::new()) }
            Ok(s.search(&BooleanQuery::new(clauses), &TopDocs::with_limit(100).order_by_score())?.into_iter().map(|(_, a)| docs[a.doc_id as usize].0.clone()).collect())
        };
        let mut lists = serde_json::Map::new();
        for (id, q, _) in &qs {
            let mut main = vec![(ident, raw(q))];
            let mut body = Vec::new();
            let c = content(q);
            for (h, (a, t)) in hows.iter().zip(&fields) {
                let terms = tools.terms(h, q);
                main.push((*a, terms.clone()));
                main.push((*t, terms));
                body.push((*a, tools.terms(h, &c)));
            }
            lists.insert(id.clone(), json!({"main": find(main)?, "body": find(body)?}));
        }
        result.insert(variant.to_string(), lists.into());
    }
    std::fs::write(out, serde_json::to_string(&result)?)?;
    Ok(())
}
