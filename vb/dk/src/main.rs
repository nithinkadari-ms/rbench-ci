use std::io::Write;
use std::time::Instant;

use diskann::graph::StartPointStrategy;
use diskann::graph::config;
use diskann::graph::search::Knn;
use diskann::neighbor::Neighbor;
use diskann_disk::build::builder::build::DiskIndexBuilder;
use diskann_disk::build::configuration::{DiskIndexBuildConfig, MemoryBudget, NumPQChunks, VamanaBuildConfig};
use diskann_disk::data_model::{AdHoc, CachingStrategy};
use diskann_disk::disk_index_build_parameter::DISK_SECTOR_LEN;
use diskann_disk::search::provider::disk_provider::DiskIndexSearcher;
use diskann_disk::search::provider::disk_vertex_provider_factory::DiskVertexProviderFactory;
use diskann_disk::search::provider::aligned_file_reader::AlignedFileReaderFactory;
use diskann_disk::search::search_mode::SearchMode;
use diskann_disk::storage::DiskIndexWriter;
use diskann_disk::storage::disk_index_reader::DiskIndexReader;
use diskann_disk::QuantizationType;
use diskann_inmem::num::{Capacity, MaxDegree};
use diskann_inmem::repr::{self, quantized::Backend, quantized::spherical::Spherical};
use diskann_inmem::Index;
use diskann_providers::storage::{FileStorageProvider, get_compressed_pq_file, get_disk_index_file, get_pq_pivot_file};
use diskann_quantization::algorithms::transforms::{TargetDim, TransformKind};
use diskann_quantization::alloc::{GlobalAllocator, ScopedAllocator};
use diskann_quantization::spherical::iface::{self, Opaque, OpaqueMut, QueryLayout};
use diskann_quantization::spherical::{PreScale, SphericalQuantizer};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_vector::PreprocessedDistanceFunction;
use diskann_vector::distance::Metric;
use half::f16;
use rand::SeedableRng;
use rayon::prelude::*;
use vb::*;

const METRIC: Metric = Metric::L2;

fn graph(r: usize, l: usize) -> Result<config::Config> {
    Ok(config::Builder::new_with(r, config::MaxDegree::default_slack(), l, METRIC.into(), |b| {
        b.alpha(1.2);
        b.saturate_after_prune(true);
    })
    .build()?)
}

fn train(v: &Vectors, n: usize) -> Result<SphericalQuantizer> {
    // VB_TRAIN: the centre is taken from the first rows only, as when an index starts small and grows.
    let n = std::env::var("VB_TRAIN").ok().and_then(|x| x.parse().ok()).unwrap_or(n).min(n);
    let data = rowmajor::Ref::try_from_data(&v.all()[..n * DIMS], n, DIMS).map_err(|_| anyhow!("shape"))?;
    Ok(SphericalQuantizer::train(data, TransformKind::DoubleHadamard { target_dim: TargetDim::Same }, METRIC.try_into()?, PreScale::ReciprocalMeanNorm, &mut rand::rngs::StdRng::seed_from_u64(7), GlobalAllocator)?)
}

fn half_of(v: &[f32]) -> Vec<f16> {
    use half::slice::HalfFloatSliceExt;
    let mut out = vec![f16::ZERO; v.len()];
    out.convert_from_f32_slice(v);
    out
}

/// The in-memory index: full 16-bit vectors, or 1-, 2- or 4-bit codes with 16-bit vectors for its own second look.
enum Mem {
    Full(Index<repr::Full<f16>, u32>),
    Codes(Index<repr::Quantized, u32>),
}

impl Mem {
    /// cfg: f16-R-L, s1-R-L, s2-R-L or s4-R-L; the last `held` rows are left out.
    fn build(cfg: &str, set: usize, held: usize) -> Result<Self> {
        let p: Vec<&str> = cfg.split('-').collect();
        let g = graph(p[1].parse()?, p[2].parse()?)?;
        let v = Vectors::set(set)?;
        let n = rows() - held;
        let degree = MaxDegree::new(g.max_degree().get());
        let room = Capacity::new(rows() + 2_000);
        let start = Instant::now();
        // The start point is the medoid of a sample of every tenth row.
        let sample: Vec<f32> = (0..n).step_by(10).flat_map(|i| v.row(i).iter().copied()).collect();
        let sample_rows = sample.len() / DIMS;
        let middle = StartPointStrategy::Medoid.compute(rowmajor::Ref::try_from_data(&sample[..], sample_rows, DIMS).map_err(|_| anyhow!("shape"))?)?;
        drop(sample);
        let out = if p[0] == "f16" {
            let middle = rowmajor::Owned::row_vector(half_of(middle.row(0)).into());
            Self::Full(Index::new(repr::Full::<f16>::config(room, degree, METRIC, middle)?, g)?)
        } else {
            let q = train(&v, n)?;
            let backend = match p[0] {
                "s1" => Backend::new(Spherical::new(q.as_quantizer_impl::<1>()?)),
                "s2" => Backend::new(Spherical::new(q.as_quantizer_impl::<2>()?)),
                "s4" => Backend::new(Spherical::new(q.as_quantizer_impl::<4>()?)),
                _ => return Err(anyhow!("kind")),
            };
            Self::Codes(Index::new(repr::Quantized::config(backend, room, degree, middle, repr::quantized::Rerank::F16 { metric: METRIC.into() })?, g)?)
        };
        each(n.div_ceil(200), 4, |b| out.add_rows(b * 200, ((b + 1) * 200).min(n), &v))?;
        say(json!({"step": "built", "lib": "diskann memory", "cfg": cfg, "set": set, "rows": n, "build_s": start.elapsed().as_secs_f64().round(), "memory": memory()}));
        Ok(out)
    }
    fn add_rows(&self, from: usize, to: usize, v: &Vectors) -> Result<()> {
        match self {
            Self::Full(x) => {
                let w = x.write()?;
                for i in from..to {
                    w.insert(&half_of(v.row(i)), i as u32)?;
                }
            }
            Self::Codes(x) => {
                let w = x.write()?;
                for i in from..to {
                    w.insert(v.row(i), i as u32)?;
                }
            }
        }
        Ok(())
    }
    fn find(&self, q: &[f32], l: usize, k: usize) -> Result<Vec<(f32, u32)>> {
        let mut out: Vec<Neighbor<u32>> = Vec::with_capacity(l);
        let knn = Knn::new(l.max(k), None)?;
        match self {
            Self::Full(x) => x.read()?.search(&half_of(q), knn, &mut out)?,
            Self::Codes(x) => x.read()?.search(q, knn, &mut out)?,
        };
        let mut out: Vec<(f32, u32)> = out.into_iter().map(|n| (*n.distance(), *n.id())).collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out.truncate(k);
        Ok(out)
    }
}

struct Alive(Mem, usize);

impl Live for Alive {
    fn search(&self, q: &[f32], k: usize) -> Result<Vec<u32>> {
        Ok(self.0.find(q, self.1, k)?.into_iter().map(|x| x.1).collect())
    }
    fn add(&self, from: usize, to: usize, v: &Vectors) -> Result<()> {
        self.0.add_rows(from, to, v)
    }
    fn delete(&self, files: &[usize]) -> Result<()> {
        for f in files {
            for i in f * PER_FILE..(f + 1) * PER_FILE {
                match &self.0 {
                    Mem::Full(x) => x.write()?.delete(&(i as u32))?,
                    Mem::Codes(x) => x.write()?.delete(&(i as u32))?,
                }
            }
        }
        Ok(())
    }
    fn tidy(&self) -> Result<()> {
        match &self.0 {
            Mem::Full(x) => x.try_reclaim_all(),
            Mem::Codes(x) => x.try_reclaim_all(),
        };
        Ok(())
    }
}

type Codes = (Box<dyn iface::Quantizer>, Vec<u8>, usize);

fn codes(bits: usize, set: usize) -> Result<Codes> {
    let v = Vectors::set(set)?;
    let n = rows();
    let start = Instant::now();
    let q = train(&v, n)?;
    let q: Box<dyn iface::Quantizer> = match bits {
        1 => Box::new(q.as_quantizer_impl::<1>()?),
        2 => Box::new(q.as_quantizer_impl::<2>()?),
        4 => Box::new(q.as_quantizer_impl::<4>()?),
        _ => return Err(anyhow!("bits")),
    };
    let size = q.bytes();
    let mut out = vec![0u8; size * n];
    out.par_chunks_mut(size).enumerate().for_each(|(i, c)| q.compress(v.row(i), OpaqueMut::new(c), ScopedAllocator::global()).expect("a code"));
    say(json!({"step": "built", "lib": "diskann codes", "bits": bits, "set": set, "bytes_each": size, "build_s": start.elapsed().as_secs_f64().round()}));
    Ok((q, out, size))
}

fn scan(c: &Codes, layout: QueryLayout, q: &[f32], k: usize) -> Result<Vec<(f32, u32)>> {
    let one = c.0.fused_query_computer(q, layout, false, GlobalAllocator, ScopedAllocator::global())?;
    let mut near: Vec<(f32, u32)> = Vec::with_capacity(c.1.len() / c.2);
    for (i, x) in c.1.chunks_exact(c.2).enumerate() {
        near.push((one.evaluate_similarity(Opaque::new(x))?, i as u32));
    }
    if near.len() > k {
        near.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
        near.truncate(k);
    }
    Ok(near)
}

/// The same 1-bit codes read twice: the bits alone by bit distance, then the nearest of them with the question in full numbers.
struct Twice {
    quant: Box<dyn iface::Quantizer>,
    bits: Vec<[u64; DIMS / 64]>,
    rest: Vec<u8>,
    size: usize,
}

fn twice(set: usize) -> Result<Twice> {
    let (quant, all, size) = codes(1, set)?;
    let head = DIMS / 8;
    let bits = all.chunks_exact(size).map(|c| std::array::from_fn(|i| u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap()))).collect();
    let rest = all.chunks_exact(size).flat_map(|c| c[head..].iter().copied()).collect();
    Ok(Twice { quant, bits, rest, size })
}

/// The codes read twice as a living index: rows are added with the centre fixed at the start, deleted files are hidden in
/// Postgres and their codes dropped.
struct Living {
    held: std::sync::RwLock<(Twice, Vec<u32>)>,
    look: Look,
    first: usize,
    k: usize,
}

impl Live for Living {
    fn search(&self, q: &[f32], k: usize) -> Result<Vec<u32>> {
        let ids: Vec<u32> = {
            let held = self.held.read().unwrap();
            let mut near = find_twice(&held.0, q, self.first, self.k)?;
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            near.into_iter().map(|x| held.1[x.1 as usize]).collect()
        };
        self.look.best(q, &ids, k)
    }
    fn add(&self, from: usize, to: usize, v: &Vectors) -> Result<()> {
        let mut held = self.held.write().unwrap();
        for i in from..to {
            let size = held.0.size;
            let mut c = vec![0u8; size];
            held.0.quant.compress(v.row(i), OpaqueMut::new(&mut c), ScopedAllocator::global()).map_err(|e| anyhow!("{e}"))?;
            held.0.bits.push(std::array::from_fn(|j| u64::from_le_bytes(c[j * 8..j * 8 + 8].try_into().unwrap())));
            held.0.rest.extend_from_slice(&c[DIMS / 8..]);
            held.1.push(i as u32);
        }
        Ok(())
    }
    fn delete(&self, files: &[usize]) -> Result<()> {
        let mut c = pg()?;
        for f in files {
            c.batch_execute(&format!("UPDATE files SET status = 'deleted' WHERE id = '{}'", file_id(0, *f)))?;
        }
        let gone: std::collections::HashSet<u32> = files.iter().map(|f| *f as u32).collect();
        let mut held = self.held.write().unwrap();
        let (t, places) = &mut *held;
        let tail = t.size - DIMS / 8;
        let mut to = 0;
        for i in 0..places.len() {
            if !gone.contains(&(places[i] / PER_FILE as u32)) {
                t.bits[to] = t.bits[i];
                t.rest.copy_within(i * tail..(i + 1) * tail, to * tail);
                places[to] = places[i];
                to += 1;
            }
        }
        t.bits.truncate(to);
        t.rest.truncate(to * tail);
        places.truncate(to);
        Ok(())
    }
}

fn find_twice(t: &Twice, q: &[f32], first: usize, k: usize) -> Result<Vec<(f32, u32)>> {
    let head = DIMS / 8;
    let mut own = vec![0u8; t.size];
    t.quant.compress(q, OpaqueMut::new(&mut own), ScopedAllocator::global()).map_err(|e| anyhow!("{e}"))?;
    let own: [u64; DIMS / 64] = std::array::from_fn(|i| u64::from_le_bytes(own[i * 8..i * 8 + 8].try_into().unwrap()));
    let mut count = [0u32; DIMS + 1];
    let far: Vec<u16> = t.bits.iter().map(|b| {
        let d = b.iter().zip(&own).map(|(x, y)| (x ^ y).count_ones()).sum::<u32>();
        count[d as usize] += 1;
        d as u16
    }).collect();
    let mut seen = 0usize;
    let cut = count.iter().position(|n| { seen += *n as usize; seen >= first }).unwrap_or(DIMS);
    let one = t.quant.fused_query_computer(q, QueryLayout::FullPrecision, false, GlobalAllocator, ScopedAllocator::global())?;
    let tail = t.size - head;
    let mut whole = vec![0u8; t.size];
    let mut near = Vec::with_capacity(first + 500);
    for (i, d) in far.iter().enumerate() {
        if usize::from(*d) <= cut {
            for (to, x) in whole[..head].chunks_exact_mut(8).zip(&t.bits[i]) {
                to.copy_from_slice(&x.to_le_bytes());
            }
            whole[head..].copy_from_slice(&t.rest[i * tail..(i + 1) * tail]);
            near.push((one.evaluate_similarity(Opaque::new(&whole))?, i as u32));
        }
    }
    if near.len() > k {
        near.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
        near.truncate(k);
    }
    Ok(near)
}

type OnDisk = DiskIndexSearcher<AdHoc<f32>, DiskVertexProviderFactory<AdHoc<f32>, AlignedFileReaderFactory>>;

fn disk_open(cfg: &str, set: usize, cached: usize) -> Result<OnDisk> {
    let at = format!("ix/dk-{cfg}-{set}");
    let reader = DiskIndexReader::new(get_pq_pivot_file(&at), get_compressed_pq_file(&at), &FileStorageProvider)?;
    let cache = if cached > 0 { CachingStrategy::StaticCacheWithBfsNodes(cached) } else { CachingStrategy::None };
    Ok(DiskIndexSearcher::new(usize::MAX, &reader, DiskVertexProviderFactory::from_disk_index_path(get_disk_index_file(&at), cache)?, METRIC)?)
}

fn main() -> Result<()> {
    let a = args();
    std::fs::create_dir_all("ix")?;
    match a[0].as_str() {
        // mem CFG SETS L K [LOOK]   builds, then measures: nothing can be saved
        "mem" => {
            let cfg = a[1].as_str();
            let sets = num(&a, 2, 1);
            let all: Vec<Mem> = (0..sets).map(|s| Mem::build(cfg, s, 0)).collect::<Result<_>>()?;
            reset_peak();
            let what = std::env::var("VB_LS").unwrap_or_else(|_| a[3].clone());
            for l in what.split(',').map(|x| x.parse::<usize>().unwrap()) {
                measure(json!({"lib": "diskann memory", "cfg": cfg, "L": l}), sets, 100, Instant::now(), &|q, k| {
                    let mut near = Vec::new();
                    for (s, x) in all.iter().enumerate() {
                        near.extend(x.find(q, l, k)?.into_iter().map(|x| (x.0, x.1 + (s * ROWS) as u32)));
                    }
                    Ok(merge(near, k))
                })?;
            }
        }
        // codes BITS SETS DEPTH LAYOUT [look]
        "codes" => {
            let (bits, sets, depth) = (num(&a, 1, 1), num(&a, 2, 1), num(&a, 3, 1500));
            let layout = if a[4] == "full" { QueryLayout::FullPrecision } else if a[4] == "four" { QueryLayout::FourBitTransposed } else { QueryLayout::ScalarQuantized };
            let look = a.iter().any(|x| x == "look");
            let all: Vec<Codes> = (0..sets).map(|s| codes(bits, s)).collect::<Result<_>>()?;
            reset_peak();
            let second = if look { Some(Look::open(4)?) } else { None };
            measure(json!({"lib": "diskann codes", "bits": bits, "query": a[4], "k": depth, "second_look": look}), sets, depth, Instant::now(), &|q, k| {
                let mut near = Vec::new();
                for (s, x) in all.iter().enumerate() {
                    near.extend(scan(x, layout, q, k)?.into_iter().map(|x| (x.0, x.1 + (s * ROWS) as u32)));
                }
                let ids = merge(near, k);
                match &second {
                    Some(l) => l.best(q, &ids, 100),
                    None => Ok(ids),
                }
            })?;
        }
        // twice SETS FIRST K [look]
        "twice" => {
            let (sets, first, k) = (num(&a, 1, 1), num(&a, 2, 3000), num(&a, 3, 400));
            let look = a.iter().any(|x| x == "look");
            let all: Vec<Twice> = (0..sets).map(twice).collect::<Result<_>>()?;
            reset_peak();
            let second = if look { Some(Look::open(4)?) } else { None };
            measure(json!({"lib": "diskann codes", "bits": 1, "read_twice": first, "k": k, "trained_on": std::env::var("VB_TRAIN").unwrap_or_default(), "second_look": look}), sets, k, Instant::now(), &|q, k| {
                let mut near = Vec::new();
                for (s, x) in all.iter().enumerate() {
                    near.extend(find_twice(x, q, first, k)?.into_iter().map(|x| (x.0, x.1 + (s * ROWS) as u32)));
                }
                let ids = merge(near, k);
                match &second {
                    Some(l) => l.best(q, &ids, 100),
                    None => Ok(ids),
                }
            })?;
        }
        // disk-build R-L-PQBYTES SET
        "disk-build" => {
            let (cfg, set) = (a[1].as_str(), num(&a, 2, 0));
            let p: Vec<usize> = cfg.split('-').map(|x| x.parse().unwrap()).collect();
            let bin = format!("ix/data{set}.bin");
            {
                let v = Vectors::set(set)?;
                let mut f = std::io::BufWriter::new(std::fs::File::create(&bin)?);
                f.write_all(&(rows() as u32).to_le_bytes())?;
                f.write_all(&(DIMS as u32).to_le_bytes())?;
                let all = &v.all()[..rows() * DIMS];
                f.write_all(unsafe { std::slice::from_raw_parts(all.as_ptr().cast(), all.len() * 4) })?;
            }
            let start = Instant::now();
            let at = format!("ix/dk-{cfg}-{set}");
            let conf = DiskIndexBuildConfig::new(METRIC, 4, NumPQChunks::new_with(p[2], DIMS)?, VamanaBuildConfig { graph: graph(p[0], p[1])?, memory_budget: MemoryBudget::try_from_gb(12.0)?, build_quantization: QuantizationType::FP, prefetch_lookahead: None });
            DiskIndexBuilder::<AdHoc<f32>, FileStorageProvider>::new(&FileStorageProvider, conf, DiskIndexWriter::new(bin.clone(), at.clone(), None, DISK_SECTOR_LEN)?).build()?;
            let took = start.elapsed().as_secs_f64();
            std::fs::remove_file(&bin)?;
            let mb: u64 = std::fs::read_dir("ix")?.flatten().filter(|e| e.file_name().to_string_lossy().starts_with(&format!("dk-{cfg}-{set}"))).map(|e| e.metadata().map(|m| m.len()).unwrap_or(0)).sum::<u64>() / 1_000_000;
            say(json!({"step": "built", "lib": "diskann disk", "cfg": cfg, "set": set, "build_s": took.round(), "disk_mb": mb, "memory": memory()}));
        }
        // disk CFG SETS L BEAM CACHED
        "disk" => {
            let (cfg, sets, l, beam, cached) = (a[1].as_str(), num(&a, 2, 1), num(&a, 3, 200), num(&a, 4, 4), num(&a, 5, 0));
            let start = Instant::now();
            let all: Vec<OnDisk> = (0..sets).map(|s| disk_open(cfg, s, cached)).collect::<Result<_>>()?;
            measure(json!({"lib": "diskann disk", "cfg": cfg, "L": l, "beam": beam, "cached_nodes": cached}), sets, 100, start, &|q, k| {
                let mut near = Vec::new();
                for (s, x) in all.iter().enumerate() {
                    let found = diskann_utils::future::poll_synchronous(x.search(q, k as u32, l as u32, Some(beam), SearchMode::graph()));
                    near.extend(found?.results.iter().map(|r| (r.distance, r.vertex_id + (s * ROWS) as u32)));
                }
                Ok(merge(near, k))
            })?;
        }
        // life-twice FIRST K QUESTIONS   the centre comes from the first 20,000 rows
        "life-twice" => {
            let n = num(&a, 3, 1000);
            let mut t = twice(0)?;
            let start = rows() - 1_020;
            t.bits.truncate(start);
            let tail = t.size - DIMS / 8;
            t.rest.truncate(start * tail);
            let (first, k) = (num(&a, 1, 6000), num(&a, 2, 500));
            let living = Living { held: std::sync::RwLock::new((t, (0..start as u32).collect())), look: Look::open(4)?, first, k };
            life(json!({"lib": "diskann codes", "cfg": "read twice", "k": k}), &living, &exact_by_file(n), n)?;
        }
        "life" => {
            let n = num(&a, 3, 1000);
            let cfg = a[1].as_str();
            life(json!({"lib": "diskann memory", "cfg": cfg, "L": num(&a, 2, 200)}), &Alive(Mem::build(cfg, 0, 1_020)?, num(&a, 2, 200)), &exact_by_file(n), n)?;
        }
        _ => return Err(anyhow!("unknown")),
    }
    Ok(())
}
