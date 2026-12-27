//! Exact scan of unit vectors in one process: 32-bit, 16-bit, 8-bit and 1-bit forms, one and four threads.
use std::arch::x86_64::*;
use std::time::Instant;

use serde_json::json;

use crate::pct;

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let mut s = [_mm256_setzero_ps(); 4];
        for i in (0..a.len()).step_by(32) {
            for (j, s) in s.iter_mut().enumerate() {
                *s = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8 * j)), _mm256_loadu_ps(b.as_ptr().add(i + 8 * j)), *s);
            }
        }
        sum(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])))
    }
}

#[target_feature(enable = "avx2")]
unsafe fn sum(v: __m256) -> f32 {
    let mut o = [0f32; 8];
    unsafe { _mm256_storeu_ps(o.as_mut_ptr(), v) };
    o.iter().sum()
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16(a: &[f32], b: &[u16]) -> f32 {
    unsafe {
        let mut s = [_mm256_setzero_ps(); 4];
        for i in (0..a.len()).step_by(32) {
            for (j, s) in s.iter_mut().enumerate() {
                let h = _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().add(i + 8 * j).cast()));
                *s = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8 * j)), h, *s);
            }
        }
        sum(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])))
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_f16_512(a: &[f32], b: &[u16]) -> f32 {
    unsafe {
        let mut s = [_mm512_setzero_ps(); 2];
        for i in (0..a.len()).step_by(32) {
            for (j, s) in s.iter_mut().enumerate() {
                let h = _mm512_cvtph_ps(_mm256_loadu_si256(b.as_ptr().add(i + 16 * j).cast()));
                *s = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i + 16 * j)), h, *s);
            }
        }
        _mm512_reduce_add_ps(_mm512_add_ps(s[0], s[1]))
    }
}

#[target_feature(enable = "avx2")]
unsafe fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    unsafe {
        let mut s = _mm256_setzero_si256();
        for i in (0..a.len()).step_by(16) {
            let x = _mm256_cvtepi8_epi16(_mm_loadu_si128(a.as_ptr().add(i).cast()));
            let y = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.as_ptr().add(i).cast()));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(x, y));
        }
        let mut o = [0i32; 8];
        _mm256_storeu_si256(o.as_mut_ptr().cast(), s);
        o.iter().sum()
    }
}

#[target_feature(enable = "popcnt")]
unsafe fn same_bits(a: &[u64], b: &[u64]) -> i32 {
    -(a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum::<u32>() as i32)
}

/// Best `k` of `n` by `score`, ties to the lower number, over `threads` equal parts.
fn best(n: usize, k: usize, threads: usize, score: impl Fn(usize) -> f32 + Sync) -> Vec<u32> {
    let part = |from: usize, to: usize| {
        let mut heap: Vec<(f32, u32)> = Vec::with_capacity(2 * k);
        let mut low = f32::NEG_INFINITY;
        for i in from..to {
            let s = score(i);
            if s > low {
                heap.push((s, i as u32));
                if heap.len() == 2 * k {
                    heap.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    heap.truncate(k);
                    low = heap[k - 1].0;
                }
            }
        }
        heap
    };
    let mut all: Vec<(f32, u32)> = if threads == 1 { part(0, n) } else {
        let size = n.div_ceil(threads);
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads).map(|t| { let part = &part; s.spawn(move || part(t * size, ((t + 1) * size).min(n))) }).collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    };
    all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    all.truncate(k);
    all.into_iter().map(|x| x.1).collect()
}

fn floats(path: &str) -> anyhow::Result<Vec<f32>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut out = vec![0f32; f.metadata()?.len() as usize / 4];
    // SAFETY: any bytes are valid f32 values, and the slice covers exactly the vector's memory.
    f.read_exact(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4) })?;
    Ok(out)
}

pub fn run(dir: &str, d: usize) -> anyhow::Result<()> {
    let v = floats(&format!("{dir}/v.f32"))?;
    let q = floats(&format!("{dir}/q.f32"))?;
    let n = v.len() / d;
    let half: Vec<u16> = v.iter().map(|x| half::f16::from_f32(*x).to_bits()).collect();
    let mut byte = vec![0i8; v.len()];
    let mut scale = vec![0f32; n];
    for (i, row) in v.chunks(d).enumerate() {
        let top = row.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-9);
        scale[i] = top / 127.0;
        for (o, x) in byte[i * d..].iter_mut().zip(row) { *o = (x / scale[i]).round() as i8 }
    }
    let bits = |row: &[f32]| -> Vec<u64> { row.chunks(64).map(|c| c.iter().enumerate().fold(0u64, |b, (i, x)| b | (u64::from(*x > 0.0) << i))).collect() };
    let w = d.div_ceil(64);
    let one: Vec<u64> = v.chunks(d).flat_map(bits).collect();
    let wide = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw");
    let k = 100;
    let truth: Vec<Vec<u32>> = q.chunks(d).map(|q| best(n, k, 4, |i| unsafe { dot_f32(q, &v[i * d..][..d]) })).collect();
    let mb = |b: usize| b / 1_000_000;
    let mut report = |name: &str, threads: usize, size: usize, search: &dyn Fn(&[f32]) -> Vec<u32>| {
        let mut ms = Vec::new();
        let mut hit = 0;
        for (q, t) in q.chunks(d).zip(&truth) {
            let c = Instant::now();
            let got = search(q);
            ms.push(c.elapsed().as_secs_f64() * 1000.0);
            hit += got.iter().take(k).filter(|x| t.contains(x)).count();
        }
        println!("{}", json!({"test": "vec", "n": n, "dims": d, "form": name, "threads": threads, "mb": mb(size), "ms": pct(&mut ms), "recall@100": (hit as f64 / (truth.len() * k) as f64 * 10000.0).round() / 10000.0}));
    };
    let exact = |q: &[f32], pool: &[u32]| {
        let mut s: Vec<(f32, u32)> = pool.iter().map(|i| (unsafe { dot_f32(q, &v[*i as usize * d..][..d]) }, *i)).collect();
        s.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        s.truncate(k);
        s.into_iter().map(|x| x.1).collect::<Vec<u32>>()
    };
    for threads in [1usize, 4] {
        report("f32", threads, n * d * 4, &|q| best(n, k, threads, |i| unsafe { dot_f32(q, &v[i * d..][..d]) }));
        report("f16", threads, n * d * 2, &|q| best(n, k, threads, |i| unsafe { dot_f16(q, &half[i * d..][..d]) }));
        if wide { report("f16_avx512", threads, n * d * 2, &|q| best(n, k, threads, |i| unsafe { dot_f16_512(q, &half[i * d..][..d]) })) }
        let as_byte = |q: &[f32]| -> Vec<i8> { let top = q.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0; q.iter().map(|x| (x / top).round() as i8).collect() };
        for pool in [100usize, 200, 300] {
            report(&format!("i8, best {pool} scored again"), threads, n * d, &|q| {
                let b = as_byte(q);
                exact(q, &best(n, pool, threads, |i| unsafe { dot_i8(&b, &byte[i * d..][..d]) } as f32 * scale[i]))
            });
        }
        for pool in [300usize, 1000, 3000] {
            report(&format!("1 bit, best {pool} scored again"), threads, n * w * 8, &|q| {
                let b = bits(q);
                exact(q, &best(n, pool, threads, |i| unsafe { same_bits(&b, &one[i * w..][..w]) } as f32))
            });
        }
    }
    Ok(())
}
