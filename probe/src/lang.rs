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

/// The stemmer of a language told from a text; English when it has none.
fn told(text: &str) -> Algorithm {
    match whatlang::detect(text).map(|i| i.lang().code()) {
        Some("ara") => Algorithm::Arabic, Some("deu") => Algorithm::German, Some("ell") => Algorithm::Greek,
        Some("spa") => Algorithm::Spanish, Some("fin") => Algorithm::Finnish, Some("fra") => Algorithm::French,
        Some("ron") => Algorithm::Romanian, Some("rus") => Algorithm::Russian, Some("tur") => Algorithm::Turkish,
        Some("ita") => Algorithm::Italian, Some("por") => Algorithm::Portuguese, Some("nld") => Algorithm::Dutch,
        Some("swe") => Algorithm::Swedish, Some("dan") => Algorithm::Danish, Some("nob") => Algorithm::Norwegian,
        Some("hun") => Algorithm::Hungarian, Some("tam") => Algorithm::Tamil, _ => Algorithm::English,
    }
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
    // "by_file": the stemmer follows the language told from each file (20 passages); a question is cut with every
    // stemmer used by at least 2% of the files.
    let of_file: Vec<Algorithm> = docs.chunks(20).map(|c| told(&c.iter().map(|d| d.1.as_str()).collect::<Vec<_>>().join("\n"))).collect();
    let mut used: Vec<Algorithm> = Vec::new();
    for a in &of_file {
        if !used.contains(a) && of_file.iter().filter(|b| *b == a).count() * 50 >= of_file.len() { used.push(*a) }
    }
    // A small chat: a question's judged passages and 60 others (about two files). Which question words does the engine
    // say no file contains, though another form of the word is there?
    let qrels: HashMap<String, HashMap<String, i64>> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/qrels.json"))?)?;
    let place: HashMap<&str, usize> = docs.iter().enumerate().map(|(i, d)| (d.0.as_str(), i)).collect();
    let mut count = [[0usize; 3]; 2];
    for (at, (id, q, _)) in qs.iter().enumerate() {
        let mut chat: Vec<usize> = qrels[id].iter().filter(|x| *x.1 > 0).filter_map(|x| place.get(x.0.as_str()).copied()).collect();
        chat.extend((0..60).map(|i| (at * 7919 + i * 104729 + 17) % docs.len()));
        for (side, how) in ["english", "own_normal"].into_iter().enumerate() {
            let have: HashSet<String> = chat.iter().flat_map(|i| tools.terms(how, &format!("{} \n {}", docs[*i].2, docs[*i].1))).collect();
            let words: Vec<bool> = content(q).split_whitespace().map(|w| { let t = tools.terms(how, w); !t.is_empty() && t.iter().all(|t| have.contains(t)) }).collect();
            count[side][0] += words.len();
            count[side][1] += words.iter().filter(|w| !**w).count();
            count[side][2] += usize::from(words.iter().any(|w| !*w));
        }
    }
    println!("{}", json!({"test": "small chat", "lang": lang, "questions": qs.len(), "question_words": count[0][0],
        "said_absent_english_stemmer": count[0][1], "said_absent_own_stemmer": count[1][1], "questions_marked_low_english": count[0][2], "questions_marked_low_own": count[1][2]}));

    let single = ["english", "none", "own", "own_normal", "uax_normal", "dictionary"];
    for variant in single.iter().copied().chain(["both", "by_file"]) {
        let hows: Vec<&str> = match variant { "both" => vec!["english", "own_normal"], "by_file" => vec!["own_normal"], v => vec![v] };
        let mut b = Schema::builder();
        let o = || TextOptions::default().set_indexing_options(TextFieldIndexing::default().set_tokenizer("whitespace").set_index_option(IndexRecordOption::WithFreqs));
        let ident = b.add_text_field("ident", o());
        let fields: Vec<(Field, Field)> = hows.iter().map(|h| (b.add_text_field(&format!("text_{h}"), o()), b.add_text_field(&format!("title_{h}"), o()))).collect();
        let index = Index::create_in_ram(b.build());
        let mut w = index.writer_with_num_threads::<TantivyDocument>(1, 1_000_000_000)?;
        let t = std::time::Instant::now();
        for (at, (_, text, title)) in docs.iter().enumerate() {
            if variant == "by_file" { tools.own = Some(Stemmer::create(of_file[at / 20])) }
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
        let mut asked_terms = |h: &str, q: &str| -> Vec<Vec<String>> {
            if variant != "by_file" { return vec![tools.terms(h, q)] }
            used.iter().map(|a| { tools.own = Some(Stemmer::create(*a)); tools.terms(h, q) }).collect()
        };
        // Question words the engine would report as "in no file": none of a word's terms occurs in any passage text or title.
        let (mut asked, mut absent, mut hit) = (0usize, 0usize, 0usize);
        for (_, q, _) in &qs {
            let mut any = false;
            for word in content(q).split_whitespace() {
                asked += 1;
                let mut found = false;
                for (h, (a, t)) in hows.iter().zip(&fields) {
                    for terms in asked_terms(h, word) {
                        for f in [a, t] {
                            let mut all = !terms.is_empty();
                            for x in &terms { all &= s.doc_freq(&Term::from_field_text(*f, x))? > 0 }
                            found |= all;
                        }
                    }
                }
                if !found { absent += 1; any = true }
            }
            hit += usize::from(any);
        }
        println!("{}", json!({"test": "words in no file", "lang": lang, "way": variant, "question_words": asked, "reported_absent": absent, "questions_with_one": hit, "of": qs.len(), "index_mb": bytes / 1_000_000}));
        let mut lists = serde_json::Map::new();
        for (id, q, _) in &qs {
            let mut main = vec![(ident, raw(q))];
            let mut body = Vec::new();
            let c = content(q);
            for (h, (a, t)) in hows.iter().zip(&fields) {
                for terms in asked_terms(h, q) {
                    main.push((*a, terms.clone()));
                    main.push((*t, terms));
                }
                for terms in asked_terms(h, &c) { body.push((*a, terms)) }
            }
            lists.insert(id.clone(), json!({"main": find(main)?, "body": find(body)?}));
        }
        tools.own = algorithm(lang).map(Stemmer::create);
        result.insert(variant.to_string(), lists.into());
    }
    std::fs::write(out, serde_json::to_string(&result)?)?;
    Ok(())
}

const ASKING: [(&str, &str); 5] = [
    ("de", "wer wem wen wessen was wann wo woher wohin warum wieso weshalb wie wieviel wieviele welche welcher welches welchen welchem wozu womit wofür"),
    ("es", "quién quiénes qué cuál cuáles cuándo dónde adónde cómo cuánto cuánta cuántos cuántas"),
    ("fr", "qui que quoi quand où comment pourquoi combien quel quelle quels quelles lequel laquelle"),
    ("ru", "кто кого кому кем что чего чему чем когда где куда откуда как почему зачем сколько какой какая какое какие каком какую каких чей чья"),
    ("fi", "kuka kenen ketä ketkä mikä minkä mitä mitkä milloin missä mistä mihin miten kuinka miksi paljonko monta montako kumpi onko oliko"),
];

/// A question's content words: runs of letters, digits and marks; with `dictionary`, a run in a script without spaces is
/// cut into dictionary words first.
fn asked_words(query: &str, stop: &HashSet<String>, dictionary: bool) -> Vec<String> {
    let mark = unicode_normalization::char::is_combining_mark;
    let mut out: Vec<String> = Vec::new();
    for run in query.split(|c: char| !(c.is_alphanumeric() || mark(c))) {
        let run = run.to_lowercase();
        let mut pieces: Vec<String> = Vec::new();
        if dictionary && run.chars().any(unspaced) {
            let mut from = 0;
            for at in icu_segmenter::WordSegmenter::new_auto(Default::default()).segment_str(&run) {
                pieces.push(run[from..at].to_string());
                from = at;
            }
        } else {
            pieces.push(run);
        }
        for w in pieces {
            let n = w.chars().count();
            if (n >= 3 || (n >= 2 && w.chars().any(unspaced))) && !stop.contains(&w) && !out.contains(&w) { out.push(w) }
        }
    }
    out
}

/// A small chat (a question's judged passages and 60 others): how often the engine says "no file contains <word>", and how
/// often more than a quarter of the question's words count as absent, though the answer is in the files.
pub fn chat(dir: &str, lang: &str) -> anyhow::Result<()> {
    use tantivy::tokenizer::{Language, StopWordFilter};
    let docs = crate::read(&format!("{dir}/corpus.jsonl"))?;
    let qs = crate::read(&format!("{dir}/queries.jsonl"))?;
    let qrels: HashMap<String, HashMap<String, i64>> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/qrels.json"))?)?;
    let place: HashMap<&str, usize> = docs.iter().enumerate().map(|(i, d)| (d.0.as_str(), i)).collect();
    let mut tools = Tools {
        fold: TextAnalyzer::builder(WhitespaceTokenizer::default()).filter(AsciiFoldingFilter).build(),
        english: Stemmer::create(Algorithm::English),
        own: algorithm(lang).map(Stemmer::create),
    };
    let english: HashSet<String> = STOP.split(' ').map(String::from).collect();
    let list = match lang {
        "de" => Some(Language::German), "es" => Some(Language::Spanish), "fi" => Some(Language::Finnish), "fr" => Some(Language::French),
        "ru" => Some(Language::Russian), _ => None,
    }.and_then(StopWordFilter::new);
    let mut full = english.clone();
    if let Some(f) = list {
        let mut a = TextAnalyzer::builder(WhitespaceTokenizer::default()).filter(f).build();
        for q in &qs {
            for w in asked_words(&q.1, &english, false) { let mut t = a.token_stream(&w); if !t.advance() { full.insert(w.clone()); } }
        }
    }
    let mut asking = full.clone();
    asking.extend(ASKING.iter().filter(|x| x.0 == lang).flat_map(|x| x.1.split(' ').map(String::from)));
    let names = ["today", "own stemmer", "own stemmer, stop words", "own stemmer, stop and question words", "today, dictionary words"];
    let (mut words, mut absent, mut low, mut weak) = ([0usize; 5], [0usize; 5], [0usize; 5], [0usize; 5]);
    for (at, (id, q, _)) in qs.iter().enumerate() {
        let mut chat: Vec<usize> = qrels[id].iter().filter(|x| *x.1 > 0).filter_map(|x| place.get(x.0.as_str()).copied()).collect();
        chat.extend((0..60).map(|i| (at * 7919 + i * 104729 + 17) % docs.len()));
        let have: Vec<HashSet<String>> = ["english", "own"].iter().map(|how| chat.iter().flat_map(|i| tools.terms(how, &format!("{} \n {}", docs[*i].2, docs[*i].1))).collect()).collect();
        for (side, (how, stop, dictionary)) in [("english", &english, false), ("own", &english, false), ("own", &full, false), ("own", &asking, false), ("english", &english, true)].into_iter().enumerate() {
            let have = &have[usize::from(how == "own")];
            let (mut gone, mut firsts, mut first_gone) = (0usize, Vec::<String>::new(), 0usize);
            for w in asked_words(q, stop, dictionary) {
                let t = tools.terms(how, &w);
                words[side] += 1;
                if t.is_empty() || !t.iter().all(|t| have.contains(t)) { gone += 1 }
                if let Some(f) = t.first() && !firsts.contains(f) { firsts.push(f.clone()); first_gone += usize::from(!have.contains(f)) }
            }
            absent[side] += gone;
            low[side] += usize::from(gone > 0);
            weak[side] += usize::from(!firsts.is_empty() && first_gone * 4 > firsts.len());
        }
    }
    println!("{}", json!({"test": "chat", "lang": lang, "questions": qs.len(), "ways": names, "words": words, "said_absent": absent, "low_no_file_contains": low, "over_a_quarter_absent": weak}));
    Ok(())
}
