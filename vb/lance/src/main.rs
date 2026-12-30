use std::sync::Arc;
use std::time::Instant;

use arrow_array::{Array, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, RecordBatchReader, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lancedb::index::Index;
use lancedb::index::vector::{IvfHnswSqIndexBuilder, IvfPqIndexBuilder, IvfRqIndexBuilder};
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::table::OptimizeAction;
use lancedb::{ApproxMode, DistanceType, Table};
use vb::*;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("file", DataType::UInt32, false),
        Field::new("vector", DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIMS as i32), true),
    ]))
}

fn batch(v: &Vectors, from: usize, to: usize) -> RecordBatch {
    let values = Float32Array::from(v.all()[from * DIMS..to * DIMS].to_vec());
    let list = FixedSizeListArray::try_new(Arc::new(Field::new("item", DataType::Float32, true)), DIMS as i32, Arc::new(values), None).unwrap();
    RecordBatch::try_new(schema(), vec![Arc::new(UInt32Array::from_iter_values(from as u32..to as u32)), Arc::new(UInt32Array::from_iter_values((from..to).map(|i| (i / PER_FILE) as u32))), Arc::new(list)]).unwrap()
}

fn reader(set: usize, from: usize, to: usize) -> Box<dyn RecordBatchReader + Send> {
    let v = Vectors::set(set).unwrap();
    let parts = (from..to).step_by(6_000).map(move |a| Ok(batch(&v, a, (a + 6_000).min(to))));
    Box::new(RecordBatchIterator::new(parts, schema()))
}

fn index(cfg: &str) -> Result<Index> {
    let p: Vec<&str> = cfg.split('-').collect();
    let parts: Option<u32> = p.get(1).and_then(|x| x.parse().ok()).filter(|x| *x > 0);
    macro_rules! with { ($b:expr) => {{ let b = $b.distance_type(DistanceType::L2); match parts { Some(n) => b.num_partitions(n), None => b } }}; }
    Ok(match p[0] {
        "rq5" => Index::IvfRq(with!(IvfRqIndexBuilder::default())),
        "rq1" => Index::IvfRq(with!(IvfRqIndexBuilder::default()).num_bits(1)),
        "pq" => Index::IvfPq(with!(IvfPqIndexBuilder::default())),
        "hnswsq" => Index::IvfHnswSq(with!(IvfHnswSqIndexBuilder::default())),
        _ => return Err(anyhow!("kind")),
    })
}

fn at(cfg: &str, set: usize) -> String {
    format!("ix/lance-{cfg}-{set}")
}

#[derive(Clone, Copy, Debug)]
struct How {
    probes: usize,
    refine: usize,
    ef: usize,
    flat: bool,
}

async fn find(t: &Table, q: &[f32], k: usize, h: How) -> Result<Vec<(f32, u32)>> {
    let mut x = t.vector_search(q)?.distance_type(DistanceType::L2).limit(k).select(Select::columns(&["id", "_distance"]));
    if h.flat {
        x = x.bypass_vector_index();
    } else {
        x = x.nprobes(h.probes)?.approx_mode(ApproxMode::Accurate);
        if h.refine > 0 {
            x = x.refine_factor(h.refine as u32);
        }
        if h.ef > 0 {
            x = x.ef(h.ef);
        }
    }
    let got: Vec<RecordBatch> = x.execute().await?.try_collect().await?;
    let mut out = Vec::with_capacity(k);
    for b in got {
        let ids = b.column_by_name("id").context("id")?.as_any().downcast_ref::<UInt32Array>().context("id")?.clone();
        let far = b.column_by_name("_distance").context("distance")?.as_any().downcast_ref::<Float32Array>().context("distance")?.clone();
        out.extend(far.values().iter().copied().zip(ids.values().iter().copied()));
    }
    Ok(out)
}

struct Own<'a> {
    t: Table,
    rt: &'a tokio::runtime::Runtime,
    how: How,
}

impl Live for Own<'_> {
    fn search(&self, q: &[f32], k: usize) -> Result<Vec<u32>> {
        Ok(self.rt.block_on(find(&self.t, q, k, self.how))?.into_iter().map(|x| x.1).collect())
    }
    fn add(&self, from: usize, to: usize, v: &Vectors) -> Result<()> {
        let one: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(vec![Ok(batch(v, from, to))], schema()));
        self.rt.block_on(async { self.t.add(one).execute().await })?;
        Ok(())
    }
    fn delete(&self, files: &[usize]) -> Result<()> {
        let list = files.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(",");
        self.rt.block_on(async { self.t.delete(&format!("file IN ({list})")).await })?;
        Ok(())
    }
    fn tidy(&self) -> Result<()> {
        self.rt.block_on(async { self.t.optimize(OptimizeAction::All).await })?;
        Ok(())
    }
}

fn main() -> Result<()> {
    let a = args();
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?;
    let cfg = a[1].clone();
    let how = How { probes: num(&a, 3, 20), refine: num(&a, 4, 0), ef: num(&a, 5, 0), flat: cfg == "flat" };
    let open = |cfg: &str, set: usize| -> Result<Table> {
        Ok(rt.block_on(async { lancedb::connect(&at(cfg, set)).execute().await?.open_table("t").execute().await })?)
    };
    match a[0].as_str() {
        // build CFG SET [HELD BACK]
        "build" => {
            let (set, held) = (num(&a, 2, 0), num(&a, 3, 0));
            let dir = at(&cfg, if held > 0 { 9 } else { set });
            let start = Instant::now();
            let t = rt.block_on(async { lancedb::connect(&dir).execute().await?.create_table("t", reader(set, 0, rows() - held)).execute().await })?;
            let stored = start.elapsed().as_secs_f64();
            let table_mb = disk_mb(&dir);
            if cfg != "flat" {
                rt.block_on(async { t.create_index(&["vector"], index(&cfg)?).execute().await?; Result::<()>::Ok(()) })?;
            }
            let found = rt.block_on(async { t.list_indices().await })?;
            say(json!({"step": "built", "lib": "lancedb", "cfg": cfg, "set": set, "store_s": stored.round(), "build_s": (start.elapsed().as_secs_f64() - stored).round(), "table_mb": table_mb, "disk_mb": disk_mb(&dir), "indexes": found.iter().map(|i| format!("{:?}", i.index_type)).collect::<Vec<_>>(), "memory": memory()}));
        }
        // run CFG SETS PROBES REFINE EF K [look]
        "run" => {
            let (sets, k) = (num(&a, 2, 1), num(&a, 6, 100));
            let look = a.iter().any(|x| x == "look");
            let start = Instant::now();
            let all: Vec<Table> = (0..sets).map(|s| open(&cfg, s)).collect::<Result<_>>()?;
            let second = if look { Some(Look::open(4)?) } else { None };
            measure(json!({"lib": "lancedb", "cfg": cfg, "probes": how.probes, "refine": how.refine, "ef": how.ef, "k": k, "second_look": look}), sets, k, start, &|q, k| {
                let mut near = Vec::new();
                for (s, t) in all.iter().enumerate() {
                    near.extend(rt.block_on(find(t, q, k, how))?.into_iter().map(|x| (x.0, x.1 + (s * ROWS) as u32)));
                }
                let ids = merge(near, k);
                match &second {
                    Some(l) => l.best(q, &ids, 100),
                    None => Ok(ids),
                }
            })?;
        }
        "life" => {
            let n = num(&a, 6, 1000);
            life(json!({"lib": "lancedb", "cfg": cfg, "how": format!("{how:?}")}), &Own { t: open(&cfg, 9)?, rt: &rt, how }, &exact_by_file(n), n)?;
        }
        // adds a file and deletes it again until it is killed from outside
        "writer" => {
            let own = Own { t: open(&cfg, 9)?, rt: &rt, how };
            let v = Vectors::set(0)?;
            for i in 0.. {
                let from = rows() - 1_020 + (i % 17) * PER_FILE;
                println!("saving");
                own.delete(&[from / PER_FILE])?;
                own.add(from, from + PER_FILE, &v)?;
                println!("saved");
                if i % 10 == 9 {
                    own.tidy()?;
                }
            }
        }
        "after" => {
            let state = match open(&cfg, 9) {
                Err(_) => json!({"opens": false}),
                Ok(t) => {
                    let v = Vectors::set(0)?;
                    let own = Own { t, rt: &rt, how };
                    let mut found = 0;
                    for i in 0..200 {
                        let row = i * 2_971 % (rows() - 2_000);
                        found += usize::from(own.search(v.row(row), 10)?.contains(&(row as u32)));
                    }
                    let count = rt.block_on(async { own.t.count_rows(None).await })?;
                    json!({"opens": true, "size": count, "whole_files": count % PER_FILE == 0, "of_200_rows_found": found})
                }
            };
            say(json!({"step": "after a kill", "lib": "lancedb", "cfg": cfg, "state": state}));
        }
        _ => return Err(anyhow!("unknown")),
    }
    Ok(())
}
