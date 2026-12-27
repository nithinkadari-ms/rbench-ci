//! Stock top-k against exhaustive scoring with rounded and exact passage lengths.
use std::collections::HashMap;
use std::time::Instant;

use serde_json::json;
use tantivy::collector::TopDocs;
use tantivy::fieldnorm::FieldNormReader;
use tantivy::postings::Postings;
use tantivy::query::{Bm25StatisticsProvider, BooleanQuery, Occur, Query, TermQuery};
use tantivy::schema::{Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions};
use tantivy::{DocSet, Index, Searcher, TERMINATED, TantivyDocument, Term};

use crate::pct;

fn build(docs: &[&str], heap: usize) -> anyhow::Result<(Searcher, Field)> {
    let mut b = Schema::builder();
    let o = TextOptions::default().set_indexing_options(
        TextFieldIndexing::default().set_tokenizer("whitespace").set_index_option(IndexRecordOption::WithFreqs),
    );
    let f = b.add_text_field("t", o);
    let index = Index::create_in_ram(b.build());
    let mut w = index.writer_with_num_threads::<TantivyDocument>(1, heap)?;
    for d in docs {
        let mut t = TantivyDocument::default();
        t.add_text(f, d);
        w.add_document(t)?;
    }
    w.commit()?;
    let ids = index.searchable_segment_ids()?;
    if ids.len() > 1 {
        w.merge(&ids).wait()?;
    }
    w.wait_merging_threads()?;
    let s = index.reader()?.searcher();
    anyhow::ensure!(s.segment_readers().len() == 1, "one segment");
    Ok((s, f))
}

fn terms(q: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    for t in q.split_whitespace() {
        if !out.contains(&t) {
            out.push(t);
        }
    }
    out
}

fn query(f: Field, q: &str) -> BooleanQuery {
    BooleanQuery::new(
        terms(q)
            .into_iter()
            .map(|t| {
                let q: Box<dyn Query> = Box::new(TermQuery::new(Term::from_field_text(f, t), IndexRecordOption::WithFreqs));
                (Occur::Should, q)
            })
            .collect(),
    )
}

fn quant(n: u32) -> u32 {
    FieldNormReader::id_to_fieldnorm(FieldNormReader::fieldnorm_to_id(n))
}

fn idf(n: f64, df: f64) -> f64 {
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
}

/// Every match scored in f64 (or f32) with the given lengths.
fn full(s: &Searcher, f: Field, q: &str, lens: &[u32], avg: f64, single: bool, k: usize) -> anyhow::Result<Vec<(f64, u32)>> {
    let seg = s.segment_reader(0);
    let inv = seg.inverted_index(f)?;
    let n = lens.len() as f64;
    let mut acc = vec![0f64; lens.len()];
    for t in terms(q) {
        let term = Term::from_field_text(f, t);
        let Some(mut p) = inv.read_postings(&term, IndexRecordOption::WithFreqs)? else { continue };
        let w = idf(n, s.doc_freq(&term)? as f64) * 2.2;
        while p.doc() != TERMINATED {
            let (d, tf) = (p.doc() as usize, f64::from(p.term_freq()));
            let norm = 1.2 * (0.25 + 0.75 * f64::from(lens[d]) / avg);
            if single {
                let add = w as f32 * (tf as f32 / (tf as f32 + norm as f32));
                acc[d] = f64::from(acc[d] as f32 + add);
            } else {
                acc[d] += w * tf / (tf + norm);
            }
            p.advance();
        }
    }
    let mut out: Vec<(f64, u32)> = acc.iter().enumerate().filter(|(_, s)| **s > 0.0).map(|(d, s)| (*s, d as u32)).collect();
    let order = |a: &(f64, u32), b: &(f64, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    if out.len() > k {
        out.select_nth_unstable_by(k, order);
        out.truncate(k);
    }
    out.sort_by(order);
    Ok(out)
}

fn stock(s: &Searcher, q: &BooleanQuery, k: usize) -> anyhow::Result<Vec<u32>> {
    Ok(s.search(q, &TopDocs::with_limit(k).order_by_score())?.into_iter().map(|(_, a)| a.doc_id).collect())
}

/// The stock best `pool`, scored again with exact lengths (word counts read from the index).
fn rescore(s: &Searcher, f: Field, q: &str, pool: &[u32], lens: &[u32], avg: f64, k: usize) -> anyhow::Result<Vec<u32>> {
    let inv = s.segment_reader(0).inverted_index(f)?;
    let mut docs = pool.to_vec();
    docs.sort_unstable();
    let mut acc = vec![0f64; docs.len()];
    let n = lens.len() as f64;
    for t in terms(q) {
        let term = Term::from_field_text(f, t);
        let Some(mut p) = inv.read_postings(&term, IndexRecordOption::WithFreqs)? else { continue };
        let w = idf(n, s.doc_freq(&term)? as f64) * 2.2;
        for (i, d) in docs.iter().enumerate() {
            if p.doc() < *d {
                p.seek(*d);
            }
            if p.doc() == *d {
                let tf = f64::from(p.term_freq());
                acc[i] += w * tf / (tf + 1.2 * (0.25 + 0.75 * f64::from(lens[*d as usize]) / avg));
            }
        }
    }
    let mut out: Vec<(f64, u32)> = acc.into_iter().zip(docs).collect();
    out.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    out.truncate(k);
    Ok(out.into_iter().map(|x| x.1).collect())
}

fn overlap(truth: &[(f64, u32)], got: &[u32], k: usize) -> f64 {
    let top = &truth[..k.min(truth.len())];
    let Some(last) = top.last() else { return 1.0 };
    let ok: Vec<u32> = truth.iter().filter(|x| x.0 >= last.0 - 1e-4).map(|x| x.1).collect();
    let hit = got.iter().take(k).filter(|d| ok.contains(d)).count();
    (hit as f64 / top.len() as f64).min(1.0)
}

/// `name`: DIR/corpus.jsonl and DIR/queries.jsonl (already analysed: words split by a space); DIR/qrels.json optional.
pub fn run(dir: &str, name: &str) -> anyhow::Result<()> {
    let docs = crate::read(&format!("{dir}/corpus.jsonl"))?;
    let qs = crate::read(&format!("{dir}/queries.jsonl"))?;
    let texts: Vec<&str> = docs.iter().map(|d| d.1.as_str()).collect();
    let (s, f) = build(&texts, 1_500_000_000)?;
    let lens: Vec<u32> = texts.iter().map(|t| t.split_whitespace().count() as u32).collect();
    let avg = lens.iter().map(|l| f64::from(*l)).sum::<f64>() / lens.len() as f64;
    let rounded: Vec<u32> = lens.iter().map(|l| quant(*l)).collect();
    let changed = lens.iter().zip(&rounded).filter(|(a, b)| a != b).count() as f64 / lens.len() as f64;
    let err = lens.iter().zip(&rounded).map(|(a, b)| f64::from(a - b) / f64::from(*a).max(1.0)).sum::<f64>() / lens.len() as f64;
    let qrels: HashMap<String, HashMap<String, i64>> = std::fs::read_to_string(format!("{dir}/qrels.json"))
        .ok().map(|t| serde_json::from_str(&t)).transpose()?.unwrap_or_default();
    let ks = [10usize, 100, 150];
    let mut sums: HashMap<&str, [f64; 3]> = HashMap::new();
    let mut ms: HashMap<&str, Vec<f64>> = HashMap::new();
    let mut lost_ranks: Vec<usize> = Vec::new();
    let mut gold: HashMap<&str, [f64; 4]> = HashMap::new();
    let mut judged = 0usize;
    let mut gold_moved = 0usize;
    for (qid, q, _) in &qs {
        let bq = query(f, q);
        let truth = full(&s, f, q, &lens, avg, false, 400)?;
        let mut got: Vec<(&str, Vec<u32>)> = Vec::new();
        let mut timed = |name: &'static str, r: &mut dyn FnMut() -> anyhow::Result<Vec<u32>>| -> anyhow::Result<()> {
            let t = Instant::now();
            let out = r()?;
            ms.entry(name).or_default().push(t.elapsed().as_secs_f64() * 1000.0);
            got.push((name, out));
            Ok(())
        };
        timed("stock", &mut || stock(&s, &bq, 150))?;
        timed("exhaustive_rounded_f64", &mut || Ok(full(&s, f, q, &rounded, avg, false, 150)?.into_iter().map(|x| x.1).collect()))?;
        timed("exhaustive_exact_f32", &mut || Ok(full(&s, f, q, &lens, avg, true, 150)?.into_iter().map(|x| x.1).collect()))?;
        for (name, pool) in [("rescore_200", 200), ("rescore_300", 300), ("rescore_500", 500)] {
            timed(name, &mut || rescore(&s, f, q, &stock(&s, &bq, pool)?, &lens, avg, 150))?;
        }
        for (name, ids) in &got {
            let row = sums.entry(name).or_default();
            for (i, k) in ks.iter().enumerate() {
                row[i] += overlap(&truth, ids, *k);
            }
        }
        // stock against the exhaustive ranking with the same rounded lengths: does early stopping lose anything?
        let same = full(&s, f, q, &rounded, avg, false, 400)?;
        let row = sums.entry("stock_vs_exhaustive_rounded").or_default();
        for (i, k) in ks.iter().enumerate() {
            row[i] += overlap(&same, &got[0].1, *k);
        }
        let have: Vec<u32> = got[0].1.iter().take(100).copied().collect();
        if truth.len() >= 100 {
            let low = truth[99].0 - 1e-4;
            for (rank, (score, d)) in truth.iter().take(100).enumerate() {
                if !have.contains(d) && *score > low + 2e-4 {
                    lost_ranks.push(rank + 1);
                }
            }
        }
        if let Some(rel) = qrels.get(qid) {
            judged += 1;
            let total = rel.values().filter(|g| **g > 0).count().max(1) as f64;
            let exact: Vec<u32> = truth.iter().map(|x| x.1).collect();
            let mut inside = Vec::new();
            for (name, ids) in [("stock", &got[0].1), ("exact", &exact)] {
                let g = |d: &u32| rel.get(&docs[*d as usize].0).copied().unwrap_or(0) > 0;
                let r = |k: usize| ids.iter().take(k).filter(|d| g(d)).count() as f64 / total;
                let mrr = ids.iter().take(10).position(|d| g(d)).map_or(0.0, |p| 1.0 / (p as f64 + 1.0));
                let row = gold.entry(name).or_default();
                for (i, v) in [r(10), r(100), r(150), mrr].into_iter().enumerate() {
                    row[i] += v;
                }
                inside.push(ids.iter().take(100).filter(|d| g(d)).count());
            }
            gold_moved += usize::from(inside[0] != inside[1]);
        }
    }
    let n = qs.len() as f64;
    let r4 = |x: f64| (x * 10000.0).round() / 10000.0;
    lost_ranks.sort_unstable();
    println!("{}", json!({
        "test": "exact", "name": name, "docs": docs.len(), "queries": qs.len(), "avg_len": r4(avg),
        "share_rounded": r4(changed), "mean_rounding": r4(err),
        "overlap_with_exact@10,100,150": sums.iter().map(|(k, v)| (k.to_string(), json!(v.map(|x| r4(x / n))))).collect::<serde_json::Map<_, _>>(),
        "ms_p50_p95": ms.iter_mut().map(|(k, v)| (k.to_string(), json!(pct(v)))).collect::<serde_json::Map<_, _>>(),
        "lost_from_top100_per_query": r4(lost_ranks.len() as f64 / n),
        "exact_rank_of_lost_min_p10_p50": [lost_ranks.first().copied().unwrap_or(0), lost_ranks.get(lost_ranks.len() / 10).copied().unwrap_or(0), lost_ranks.get(lost_ranks.len() / 2).copied().unwrap_or(0)],
        "judged_queries": judged, "queries_whose_gold_in_top100_changes": gold_moved,
        "gold_recall@10,100,150,mrr@10": gold.iter().map(|(k, v)| (k.to_string(), json!(v.map(|x| r4(x / judged.max(1) as f64))))).collect::<serde_json::Map<_, _>>(),
    }));
    Ok(())
}

struct Sum(Vec<Searcher>);
impl Bm25StatisticsProvider for Sum {
    fn total_num_tokens(&self, f: Field) -> tantivy::Result<u64> {
        self.0.iter().map(|s| Bm25StatisticsProvider::total_num_tokens(s, f)).sum()
    }
    fn total_num_docs(&self) -> tantivy::Result<u64> {
        self.0.iter().map(Bm25StatisticsProvider::total_num_docs).sum()
    }
    fn doc_freq(&self, t: &Term) -> tantivy::Result<u64> {
        self.0.iter().map(|s| Bm25StatisticsProvider::doc_freq(s, t)).sum()
    }
}

/// Several indexes scored with summed statistics: the stock collector (early stopping) against one that scores every match.
pub fn shared(dir: &str, name: &str) -> anyhow::Result<()> {
    let docs = crate::read(&format!("{dir}/corpus.jsonl"))?;
    let mut qs = crate::read(&format!("{dir}/queries.jsonl"))?;
    if name.ends_with("-short") {
        // one and two frequent words: the block maximum is then the only bound there is
        let mut df: HashMap<&str, usize> = HashMap::new();
        for d in &docs {
            let mut w: Vec<&str> = d.1.split_whitespace().collect();
            w.sort_unstable();
            w.dedup();
            for w in w { *df.entry(w).or_default() += 1 }
        }
        let mut common: Vec<(&str, usize)> = df.into_iter().filter(|x| x.1 >= docs.len() / 200 && x.1 >= 200).collect();
        common.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        common.truncate(600);
        qs = common.iter().enumerate().map(|(i, w)| (i.to_string(), if i % 2 == 0 { w.0.to_string() } else { format!("{} {}", w.0, common[(i * 37) % common.len()].0) }, String::new())).collect();
    }
    let len = |t: &str| t.split_whitespace().count();
    for (scheme, parts) in [("as_loaded", 8usize), ("as_loaded", 60), ("by_length", 8), ("by_length", 60), ("mixed", 60), ("mixed", 8), ("odd", 8)] {
        let mut order: Vec<usize> = (0..docs.len()).collect();
        if scheme != "as_loaded" {
            order.sort_by_key(|i| len(&docs[*i].1));
        }
        if scheme == "mixed" {
            // each part takes one length band for half its passages and any length for the rest
            let half = order.len() / 2;
            let band: Vec<usize> = order.iter().step_by(2).copied().collect();
            let mut any: Vec<usize> = order.iter().skip(1).step_by(2).copied().collect();
            any.sort_by_key(|i| (i.wrapping_mul(2654435761)) % 1_000_003);
            let size = half.div_ceil(parts).max(1);
            order = band.chunks(size).zip(any.chunks(size)).flat_map(|(a, b)| a.iter().chain(b).copied().collect::<Vec<_>>()).collect();
        }
        if scheme == "odd" {
            // seven parts of the shortest passages, one with the longest quarter: far-apart average lengths, wide spread inside
            order.sort_by_key(|i| { let l = len(&docs[*i].1); (l > 0, (i.wrapping_mul(2654435761)) % 1_000_003) });
            order.sort_by_key(|i| len(&docs[*i].1) / 150);
        }
        let size = order.len().div_ceil(parts);
        let mut built = Vec::new();
        for chunk in order.chunks(size) {
            let texts: Vec<&str> = chunk.iter().map(|i| docs[*i].1.as_str()).collect();
            built.push(build(&texts, 100_000_000)?);
        }
        let stats = Sum(built.iter().map(|b| b.0.clone()).collect());
        let (mut hit_queries, mut lost, mut best, mut total) = (0usize, 0usize, usize::MAX, 0usize);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let k = 100;
        for (_, q, _) in &qs {
            let mut lists: [Vec<(f32, usize, u32)>; 2] = [Vec::new(), Vec::new()];
            for (side, list) in lists.iter_mut().enumerate() {
                let t = Instant::now();
                for (part, (s, f)) in built.iter().enumerate() {
                    let bq = query(*f, q);
                    let top = if side == 0 {
                        s.search_with_statistics_provider(&bq, &TopDocs::with_limit(k).order_by_score(), &stats)?
                    } else {
                        s.search_with_statistics_provider(&bq, &TopDocs::with_limit(k).tweak_score(|_: &tantivy::SegmentReader| |_: tantivy::DocId, s: tantivy::Score| s), &stats)?
                    };
                    list.extend(top.into_iter().map(|(s, a)| (s, part, a.doc_id)));
                }
                list.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
                list.truncate(k);
                if side == 0 { a.push(t.elapsed().as_secs_f64() * 1000.0) } else { b.push(t.elapsed().as_secs_f64() * 1000.0) }
            }
            let low = lists[1].last().map_or(0.0, |x| x.0) + 1e-4;
            let missing: Vec<usize> = lists[1].iter().enumerate()
                .filter(|(_, x)| x.0 > low && !lists[0].iter().any(|y| (y.1, y.2) == (x.1, x.2)))
                .map(|(r, _)| r + 1).collect();
            total += lists[1].len();
            lost += missing.len();
            hit_queries += usize::from(!missing.is_empty());
            best = best.min(missing.first().copied().unwrap_or(usize::MAX));
        }
        println!("{}", json!({
            "test": "shared", "name": name, "parts": built.len(), "split": scheme, "passages_per_part": size, "queries": qs.len(),
            "queries_missing_passages": hit_queries, "passages_missing": lost, "of": total,
            "best_true_rank_missing": if best == usize::MAX { 0 } else { best },
            "ms_early_stopping": pct(&mut a), "ms_all_matches": pct(&mut b),
        }));
    }
    Ok(())
}
