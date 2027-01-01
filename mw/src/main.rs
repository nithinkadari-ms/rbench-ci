//! mw DIR SET OUT: for every question of a judged set, the candidates our own ranker sends to the
//! reranker (the engine's `rank`, run as it is), the same list rebuilt here (must be equal), and the
//! lists with one idea changed. Passages are numbered by their line in corpus.jsonl.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::time::Instant;

use contextual_core::config::RetrievalConfig;
use contextual_core::model::{Leaf, LeafKind};
use contextual_core::{DocumentTree, FileId, TokenCounter};
use contextual_index::{Bm25Index, Embedder, FieldBoosts, IndexError, LeafFields, SharedStats, ident_words, stemmed_terms};
use contextual_parse::ParsedDocument;
use contextual_retrieve::{DenseHit, FileView, RankDeps, Reranker, RetrieveError, VectorSearch, rank, route};
use serde_json::{Value, json};
use tantivy::collector::{Count, TopDocs};
use tantivy::query::{BooleanQuery, BoostQuery, DisjunctionMaxQuery, FuzzyTermQuery, Occur, PhraseQuery, Query, TermQuery};
use tantivy::schema::{Field, IndexRecordOption, Value as _};
use tantivy::{Searcher, TantivyDocument, Term};

mod lang;

const TOP: usize = 100;
const POOL: usize = 150;
const STOP: &str = " the and for are was were with that this from what which who whom how why when where does did has have had not all any can could should would will into about there their them they you your our its his her list show tell give find ";

struct Asked(usize);
impl Embedder for Asked {
    fn model(&self) -> &str { "given" }
    fn dimensions(&self) -> usize { 1 }
    fn embed_documents(&self, t: &[String]) -> Result<Vec<Vec<f32>>, IndexError> { Ok(vec![vec![0.0]; t.len()]) }
    fn embed_query(&self, _: &str) -> Result<Vec<f32>, IndexError> { Ok(vec![self.0 as f32]) }
}
struct Given<'a> { lists: &'a [Vec<(u32, f64)>], file: FileId }
impl VectorSearch for Given<'_> {
    fn search(&mut self, _: &[FileId], q: &[f32], limit: usize) -> Result<Vec<DenseHit>, RetrieveError> {
        Ok(self.lists[q[0] as usize].iter().take(limit).map(|(o, s)| DenseHit { file: self.file, ordinal: *o, score: *s }).collect())
    }
}
/// Gives the candidates falling scores in the order they come, so the result keeps that order.
struct InOrder(Mutex<usize>);
impl Reranker for InOrder {
    fn model(&self) -> &str { "order" }
    fn rerank(&self, _: &str, d: &[String]) -> Result<Vec<f32>, RetrieveError> {
        *self.0.lock().unwrap() = d.len();
        Ok(d.iter().enumerate().map(|(i, t)| if t == "corpus.txt" { 0.0 } else { 1.0 - i as f32 * 0.001 }).collect())
    }
}

type Clause = (Occur, Box<dyn Query>);

struct Index<'a> {
    bm25: &'a Bm25Index,
    stats: SharedStats,
    s: Searcher,
    body: Field,
    stemmed: Vec<Field>,
    ordinal: Field,
    n: f64,
}

/// A query word and the forms that may stand for it.
#[derive(Clone, Default)]
struct Group { words: Vec<String>, phrase: Option<(String, String)> }

impl Index<'_> {
    fn df(&self, t: &str) -> u64 { self.s.doc_freq(&Term::from_field_text(self.body, t)).unwrap() }
    fn idf(&self, df: f64) -> f64 { (1.0 + (self.n - df + 0.5) / (df + 0.5)).ln() }
    fn run(&self, c: Vec<Clause>, limit: usize) -> Vec<(u32, f32)> {
        if c.is_empty() { return Vec::new() }
        self.s.search(&BooleanQuery::new(c), &TopDocs::with_limit(limit).order_by_score()).unwrap().into_iter().map(|(x, a)| {
            let d: TantivyDocument = self.s.doc(a).unwrap();
            (d.get_first(self.ordinal).and_then(|v| v.as_u64()).unwrap() as u32, x)
        }).collect()
    }
    fn ours(&self, q: &str, body_only: bool, fuzzy: bool) -> Vec<(u32, f32)> {
        let w = if body_only { 0.0 } else { 1.0 };
        let b = FieldBoosts { separate: true, heading: w, title: w, path: w, caption: w, meta: w, ident: w, subtokens: 0.0 };
        let mut l: Vec<(u32, f32)> = self.bm25.search_fields(q, TOP, &b, fuzzy, Some(&self.stats)).unwrap().into_iter().map(|h| (h.ordinal, h.score)).collect();
        l.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))); // as the engine merges the lists of its files
        l
    }
    /// The clauses our keyword list has for `q` (all fields, or the body alone), and the groups on top.
    fn clauses(&self, q: &str, groups: &[Group], body_only: bool) -> Vec<Clause> {
        let mut out: Vec<Clause> = Vec::new();
        let term = |f: Field, t: &str| -> Box<dyn Query> { Box::new(TermQuery::new(Term::from_field_text(f, t), IndexRecordOption::WithFreqs)) };
        let mut seen = HashSet::new();
        let words: Vec<String> = stemmed_terms(q).into_iter().filter(|t| seen.insert(t.clone())).collect();
        let fields: Vec<Field> = if body_only { vec![self.body] } else { self.stemmed.clone() };
        for f in &fields { for t in &words { out.push((Occur::Should, term(*f, t))) } }
        if !body_only {
            let ident = self.s.schema().get_field("ident").unwrap();
            let mut seen = HashSet::new();
            for t in contextual_index::ident_text(q).split_whitespace().map(str::to_lowercase) { if seen.insert(t.clone()) { out.push((Occur::Should, term(ident, &t))) } }
        }
        for g in groups {
            let most = g.words.iter().map(|w| self.df(w)).max().unwrap_or(0) as f64;
            for f in fields.iter().take(2) {
                let mut any: Vec<Box<dyn Query>> = Vec::new();
                for w in &g.words { any.push(Box::new(BoostQuery::new(term(*f, w), (self.idf(most) / self.idf(self.df(w) as f64)) as f32))) }
                if let Some((l, r)) = &g.phrase && l != r { any.push(Box::new(PhraseQuery::new(vec![Term::from_field_text(*f, l), Term::from_field_text(*f, r)]))) }
                if !any.is_empty() { out.push((Occur::Should, Box::new(DisjunctionMaxQuery::new(any)))) }
            }
        }
        out
    }
    /// Words of the index one (or two) letters from the stem of `w`, most frequent first.
    fn near(&self, w: &str, far: u8, first_letter: bool) -> Vec<(String, u64)> {
        let Some(stem) = stemmed_terms(w).into_iter().next() else { return Vec::new() };
        let dfa = FuzzyTermQuery::new(Term::from_field_text(self.body, &stem), far, true);
        let mut found: HashMap<String, u64> = HashMap::new();
        for r in self.s.segment_readers() {
            let inv = r.inverted_index(self.body).unwrap();
            let auto = dfa.automaton().unwrap();
            let mut it = inv.terms().search(auto).into_stream().unwrap();
            while it.advance() {
                let t = std::str::from_utf8(it.key()).unwrap();
                if t != stem && (!first_letter || t.chars().next() == stem.chars().next()) { *found.entry(t.to_string()).or_default() += u64::from(it.value().doc_freq) }
            }
        }
        let mut v: Vec<_> = found.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(50);
        v
    }
    /// The cut of `w` into two words that stand side by side most often.
    fn split(&self, w: &str, least: usize) -> Option<(String, String, usize)> {
        let at: Vec<usize> = w.char_indices().map(|c| c.0).collect();
        let mut best: Option<(String, String, usize)> = None;
        for i in least..at.len().saturating_sub(least - 1) {
            let (l, r) = w.split_at(at[i]);
            let (Some(l), Some(r)) = (stemmed_terms(l).into_iter().next(), stemmed_terms(r).into_iter().next()) else { continue };
            if l == r || self.df(&l) == 0 || self.df(&r) == 0 { continue }
            let c = self.s.search(&PhraseQuery::new(vec![Term::from_field_text(self.body, &l), Term::from_field_text(self.body, &r)]), &Count).unwrap();
            if c > 0 && best.as_ref().is_none_or(|b| c > b.2) { best = Some((l, r, c)) }
        }
        best
    }
}

fn plain(w: &str) -> bool { w.chars().all(char::is_alphabetic) }

/// Our fusion (rank.rs, reciprocal ranks): the keyword lists are one voice, the vectors one; `more` are voices of their own.
fn fuse(voice: &[&[u32]], dense: &[u32], more: &[&[u32]]) -> Vec<u32> {
    let order = |s: HashMap<u32, f64>| { let mut v: Vec<_> = s.into_iter().collect(); v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))); v.into_iter().map(|x| x.0).collect::<Vec<u32>>() };
    let add = |s: &mut HashMap<u32, f64>, l: &[u32]| for (r, k) in l.iter().enumerate() { *s.entry(*k).or_default() += 1.0 / (60.0 + r as f64 + 1.0) };
    let mut lexical = HashMap::new();
    for l in voice { add(&mut lexical, l) }
    let one = order(lexical);
    let mut all = HashMap::new();
    add(&mut all, &one); add(&mut all, dense);
    for l in more { add(&mut all, l) }
    order(all)
}

fn ids(l: &[(u32, f32)]) -> Vec<u32> { l.iter().map(|x| x.0).collect() }

fn literal(word: &str) -> bool {
    let word = word.trim_matches(|c: char| !c.is_alphanumeric());
    if word.chars().count() < 2 { return false }
    let digits = word.chars().any(|c| c.is_ascii_digit());
    let letters = word.chars().any(char::is_alphabetic);
    let joined = word.char_indices().any(|(i, c)| matches!(c, '-' | '_' | '/' | '.' | ':') && i > 0 && i + c.len_utf8() < word.len());
    let capitals = word.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()) && word.chars().filter(char::is_ascii_uppercase).count() >= 2;
    let numeric = word.chars().filter(char::is_ascii_digit).count() >= 2 && word.chars().all(|c| c.is_ascii_digit() || matches!(c, ',' | '.'));
    (digits && letters) || (joined && (digits || letters)) || capitals || numeric
}

fn read(path: &str) -> anyhow::Result<Vec<Value>> { Ok(std::fs::read_to_string(path)?.lines().map(serde_json::from_str).collect::<Result<_, _>>()?) }
fn s(v: &Value, k: &str) -> String { v[k].as_str().unwrap_or("").to_string() }

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "lang" { return lang::lang(&a[2]) }
    let (dir, set, out) = (&a[1], &a[2], &a[3]);
    let docs = read(&format!("{dir}/corpus.jsonl"))?;
    let qs: Vec<String> = read(&format!("{dir}/q-{set}.jsonl"))?.iter().map(|q| s(q, "text")).collect();
    let dense: Vec<Vec<(u32, f64)>> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/dense-{set}.json"))?)?;
    let meili: Option<Vec<Vec<u32>>> = std::fs::read_to_string(format!("{dir}/meili-{set}.json")).ok().map(|t| serde_json::from_str(&t)).transpose()?;
    let file = FileId(uuid::Uuid::from_u128(7));
    let leaves: Vec<Leaf> = docs.iter().enumerate().map(|(i, d)| Leaf { file, version: 1, ordinal: i as u32, kind: LeafKind::Text, nodes: vec![], range: None, rows: None, prefix: s(d, "title"), text: s(d, "text"), token_count: 100, duplicate_of: None, near_duplicate_of: None }).collect();
    let fields: Vec<LeafFields> = docs.iter().map(|d| LeafFields { title: s(d, "title"), ..Default::default() }).collect();
    let store = std::path::PathBuf::from(format!("{dir}/index"));
    let bm25 = if store.exists() { Bm25Index::open(&store)? } else { std::fs::create_dir_all(&store)?; Bm25Index::create_with(&store, &leaves, Some(&fields))? };
    let t = tantivy::Index::open_in_dir(&store)?;
    let schema = t.schema();
    let f = |n: &str| schema.get_field(n).unwrap();
    let searcher = t.reader()?.searcher();
    let ix = Index { bm25: &bm25, stats: SharedStats::new(&[&bm25]), n: searcher.num_docs() as f64, s: searcher, body: f("text"), stemmed: vec![f("text"), f("title"), f("path"), f("caption"), f("meta")], ordinal: f("ordinal") };
    let parsed = ParsedDocument { tree: DocumentTree::new(file, 1, "corpus.txt"), tables: vec![], pictures: vec![], images: vec![], pages: vec![], format: "txt".into(), parser: "x".into(), partial: false, failed_pages: vec![], warnings: vec![], search_context: vec![], textcode: None };
    let acronyms = BTreeMap::new();
    let views = [FileView { number: 1, name: "corpus.txt", parsed: &parsed, leaves: &leaves, links: &[], bm25: &bm25, acronyms: &acronyms, header_rows: contextual_retrieve::flagged_header_rows, cards: Default::default() }];
    let config = RetrievalConfig::default();
    let tokens = TokenCounter::new("o200k_base")?;
    // Word numbers of every passage, for the nearness of words.
    let mut number: HashMap<String, u32> = HashMap::new();
    let texts: Vec<Vec<u32>> = docs.iter().map(|d| stemmed_terms(&format!("{} {}", s(d, "title"), s(d, "text"))).into_iter().map(|w| { let n = number.len() as u32; *number.entry(w).or_insert(n) }).collect()).collect();
    let lower: Vec<String> = leaves.iter().map(|l| l.text.to_lowercase()).collect();
    let mut same = 0usize;
    let mut count: BTreeMap<&str, usize> = BTreeMap::new();
    let mut time: BTreeMap<&str, f64> = BTreeMap::new();
    let mut result: Vec<Value> = Vec::new();
    for (i, q) in qs.iter().enumerate() {
        let order = InOrder(Mutex::new(0));
        let mut vectors = Given { lists: &dense, file };
        let mut deps = RankDeps { embedder: &Asked(i), vectors: &mut vectors, reranker: &order, tokens, heading_boost: 1.0, rerank_max_tokens: 1_000_000 };
        let (ranked, _) = rank(&views, q, &mut deps, &config)?;
        let today: Vec<u32> = ranked.iter().map(|r| r.key.ordinal).collect();
        // The same by hand.
        let r = route(q, &acronyms);
        let mut content: Vec<String> = r.keywords.clone();
        for w in ident_words(&r.full) { if literal(w) && !content[r.keywords.len()..].iter().any(|x| x == w) { content.push(w.to_string()) } }
        for v in &r.variants { if !content[r.keywords.len()..].contains(v) { content.push(v.clone()) } }
        let content = content.join(" ");
        let keyword = ids(&ix.ours(&r.keyword_query, false, false));
        let chunk = ids(&ix.ours(&content, true, false));
        let vec: Vec<u32> = dense[i].iter().take(TOP).map(|x| x.0).collect();
        let absent: Vec<&String> = r.keywords.iter().filter(|w| !bm25.contains_word(w).unwrap_or(true)).collect();
        let gone: Vec<&String> = absent.iter().copied().filter(|w| w.chars().count() >= 5 && !lower.iter().any(|t| t.contains(&w[..]))).collect();
        let fuzzy = if gone.is_empty() || keyword.is_empty() { Vec::new() } else { ids(&ix.ours(&gone.iter().map(|w| &w[..]).collect::<Vec<_>>().join(" "), false, true)) };
        let all = fuse(&[&keyword, &chunk, &fuzzy], &vec, &[]);
        let mine: Vec<u32> = all.iter().take(POOL).copied().collect();
        let held: Vec<u32> = today.iter().skip(POOL.min(all.len())).copied().collect();
        let equal = today.len() >= mine.len() && today[..mine.len()] == mine[..];
        same += usize::from(equal);
        if !equal && *count.entry("unequal shown").or_default() < 3 { *count.get_mut("unequal shown").unwrap() += 1; println!("unequal: question {i}, {} against {}, first difference at {:?}", today.len(), mine.len(), today.iter().zip(&mine).position(|(a, b)| a != b)) }
        *count.entry("a word in no file").or_default() += usize::from(!absent.is_empty());
        *count.entry("spelling rule at work").or_default() += usize::from(!gone.is_empty());
        let mut v = serde_json::Map::new();
        // A list of 150, or (`whole`) today's and some more on top.
        let mut put = |name: &str, l: Vec<u32>, whole: bool| {
            let mut p: Vec<u32> = if whole { l } else { l.into_iter().take(POOL).collect() };
            for x in &held { if !p.contains(x) { p.push(*x) } }
            if p != today { v.insert(name.to_string(), json!(p)); }
        };
        put("0 today, 20 more of our own", all.iter().take(POOL + 20).copied().collect(), true); // the yardstick for every "+"
        put("today without spelling", fuse(&[&keyword, &chunk], &vec, &[]), false);
        // Lists with groups: as the spelling list (a), or in place of all keyword lists (b).
        let mut with = |name: &str, groups: &[Group], put: &mut dyn FnMut(&str, Vec<u32>, bool)| {
            if groups.is_empty() { return }
            let full = ids(&ix.run(ix.clauses(&r.keyword_query, groups, false), TOP));
            let body = ids(&ix.run(ix.clauses(&content, groups, true), TOP));
            put(&format!("{name} a"), fuse(&[&keyword, &chunk, &full], &vec, &[]), false);
            put(&format!("{name} b"), fuse(&[&full, &body], &vec, &[]), false);
            let mut plus = all.iter().take(POOL).copied().collect::<Vec<u32>>();
            let extra: Vec<u32> = fuse(&[&full, &body], &[], &[]).into_iter().filter(|x| !plus.contains(x)).take(20).collect();
            plus.extend(extra);
            put(&format!("{name} +"), plus, true)
        };
        // 1. The misspelled word as a part of the whole question.
        if !gone.is_empty() && !keyword.is_empty() {
            let group = |far2: bool, first: bool, best: usize, cut: bool| -> Vec<Group> {
                gone.iter().map(|w| {
                    let mut n = ix.near(w, 1, first);
                    if n.is_empty() && far2 && w.chars().count() >= 9 { n = ix.near(w, 2, first) }
                    n.truncate(best);
                    let split = if cut && plain(w) { ix.split(w, 2) } else { None };
                    Group { words: n.into_iter().map(|x| x.0).collect(), phrase: split.map(|x| (x.0, x.1)) }
                }).filter(|g| !g.words.is_empty() || g.phrase.is_some()).collect()
            };
            let t = Instant::now();
            let g = group(false, true, 50, false);
            *time.entry("near words, ms").or_default() += t.elapsed().as_secs_f64() * 1e3;
            with("1 any letter", &group(false, false, 50, false), &mut put);
            with("1 same first letter", &g, &mut put);
            with("1 most frequent", &group(false, true, 1, false), &mut put);
            with("1 two letters", &group(true, true, 50, false), &mut put);
            with("1 two letters, most frequent", &group(true, true, 1, false), &mut put);
            let t = Instant::now();
            let g = group(true, true, 50, true);
            *time.entry("near words and cuts, ms").or_default() += t.elapsed().as_secs_f64() * 1e3;
            *count.entry("cut into two words").or_default() += usize::from(g.iter().any(|g| g.phrase.is_some()));
            with("1+2 near and cut", &g, &mut put);
        }
        // 2. A word no file holds as two words; two words as one.
        let cuts: Vec<Group> = absent.iter().filter(|w| plain(w) && w.len() >= 5).filter_map(|w| ix.split(w, 2).map(|x| Group { words: vec![], phrase: Some((x.0, x.1)) })).collect();
        *count.entry("absent word found as two").or_default() += usize::from(!cuts.is_empty());
        with("2 cut", &cuts, &mut put);
        let words: Vec<String> = ident_words(&r.full).into_iter().map(str::to_lowercase).collect();
        let join: Vec<Group> = words.windows(2).filter(|p| p.iter().all(|w| plain(w) && w.chars().count() >= 3 && !STOP.contains(&format!(" {w} ")))).filter_map(|p| {
            let t = stemmed_terms(&format!("{}{}", p[0], p[1])).into_iter().next()?;
            (ix.df(&t) > 0).then(|| Group { words: vec![t], phrase: None })
        }).collect();
        *count.entry("two words found as one").or_default() += usize::from(!join.is_empty());
        with("2 join", &join, &mut put);
        // 3. A rare word beside a far more frequent one of nearly the same spelling.
        for times in [50u64, 500] {
            let rare: Vec<Group> = r.keywords.iter().filter(|w| plain(w) && w.chars().count() >= 5 && !gone.contains(w)).filter_map(|w| {
                let stem = stemmed_terms(w).into_iter().next()?;
                let own = ix.df(&stem);
                if own == 0 || own as f64 > (ix.n / 1000.0).max(5.0) { return None }
                let n: Vec<String> = ix.near(w, 1, true).into_iter().filter(|x| x.1 >= own * times).map(|x| x.0).collect();
                (!n.is_empty()).then_some(Group { words: n, phrase: None })
            }).collect();
            *count.entry(if times == 50 { "rare word, near one 50 times" } else { "rare word, near one 500 times" }).or_default() += usize::from(!rare.is_empty());
            with(&format!("3 rare {times}"), &rare, &mut put);
        }
        // 4. Words near each other.
        let mut seen = HashSet::new();
        let asked: Vec<(u32, f64)> = stemmed_terms(&content).into_iter().filter(|t| seen.insert(t.clone())).filter_map(|t| Some((*number.get(&t)?, ix.idf(ix.df(&t) as f64)))).collect();
        if asked.len() > 1 {
            let t = Instant::now();
            let first = ix.run(ix.clauses(&content, &[], true), 1000);
            let mut scored: Vec<(u32, f32, usize, u32, f64)> = first.iter().map(|(d, x)| {
                let text = &texts[*d as usize];
                let places: Vec<Vec<i64>> = asked.iter().map(|(w, _)| text.iter().enumerate().filter(|y| y.1 == w).map(|y| y.0 as i64).collect()).collect();
                let mut cost = 0u32; let mut gain = 0.0;
                for (k, p) in places.windows(2).enumerate() {
                    let mut near = 8i64;
                    for a in &p[0] { for b in &p[1] { let d = if b > a { b - a } else { a - b + 1 }; near = near.min(d) } }
                    cost += near as u32;
                    if near < 8 { gain += asked[k].1.min(asked[k + 1].1) / (near * near) as f64 }
                }
                (*d, *x, places.iter().filter(|p| !p.is_empty()).count(), cost, gain)
            }).collect();
            scored.sort_by(|a, b| b.2.cmp(&a.2).then(a.3.cmp(&b.3)).then(b.1.total_cmp(&a.1)).then(a.0.cmp(&b.0)));
            let rule: Vec<u32> = scored.iter().take(TOP).map(|x| x.0).collect();
            scored.sort_by(|a, b| (f64::from(b.1) + b.4).total_cmp(&(f64::from(a.1) + a.4)).then(a.0.cmp(&b.0)));
            let sum: Vec<u32> = scored.iter().take(TOP).map(|x| x.0).collect();
            *time.entry("nearness, ms").or_default() += t.elapsed().as_secs_f64() * 1e3;
            put("4 near rule, in the keyword voice", fuse(&[&keyword, &chunk, &fuzzy, &rule], &vec, &[]), false);
            put("4 near rule, own voice", fuse(&[&keyword, &chunk, &fuzzy], &vec, &[&rule]), false);
            put("4 near sum, in the keyword voice", fuse(&[&keyword, &chunk, &fuzzy, &sum], &vec, &[]), false);
            put("4 near sum for the body list", fuse(&[&keyword, &sum, &fuzzy], &vec, &[]), false);
        }
        // 5. The list of the real Meilisearch.
        if let Some(m) = &meili {
            put("5 meilisearch, in the keyword voice", fuse(&[&keyword, &chunk, &fuzzy, &m[i]], &vec, &[]), false);
            put("5 meilisearch, own voice", fuse(&[&keyword, &chunk, &fuzzy], &vec, &[&m[i]]), false);
            put("5 meilisearch for ours", fuse(&[&m[i]], &vec, &[]), false);
            let mut p: Vec<u32> = all.iter().take(POOL).copied().collect();
            let extra: Vec<u32> = m[i].iter().copied().filter(|x| !p.contains(x)).take(20).collect();
            p.extend(extra);
            put("5 meilisearch +", p, true);
        }
        v.insert("today".into(), json!(today));
        result.push(v.into());
    }
    println!("{}", json!({"set": set, "questions": qs.len(), "passages": docs.len(), "rebuilt list equal to the engine's": same, "count": count, "total time": time}));
    std::fs::write(out, serde_json::to_string(&result)?)?;
    Ok(())
}
