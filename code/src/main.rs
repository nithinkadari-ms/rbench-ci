use diskann_quantization::algorithms::transforms::{TargetDim, TransformKind};
use diskann_quantization::alloc::{GlobalAllocator, ScopedAllocator};
use diskann_quantization::spherical::iface::{Opaque, OpaqueMut, QueryLayout, Quantizer};
use diskann_quantization::spherical::{PreScale, SphericalQuantizer, SupportedMetric};
use diskann_utils::views::rowmajor;
use diskann_vector::PreprocessedDistanceFunction;
use rand::SeedableRng;
use std::time::Instant;
const D: usize = 1536;
const N: usize = 60_000;
fn unit(v: &mut [f32]) { let n = v.iter().map(|x| x * x).sum::<f32>().sqrt(); v.iter_mut().for_each(|x| *x /= n); }
fn main() {
    // 60,000 vectors around 600 centres that share a large common part, as real embeddings do.
    let mut s = 1u64;
    let mut die = move || { let mut t = 0.0f32; for _ in 0..4 { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); t += (s >> 40) as f32 / 8388608.0 - 1.0; } t };
    let base: Vec<f32> = (0..D).map(|_| die()).collect();
    let mids: Vec<f32> = (0..600 * D).map(|i| base[i % D] * 1.5 + die()).collect();
    let mut v = vec![0f32; N * D];
    for (i, r) in v.chunks_mut(D).enumerate() { let m = &mids[(i % 600) * D..]; for (j, x) in r.iter_mut().enumerate() { *x = m[j] + die() * 1.2; } unit(r); }
    let q = SphericalQuantizer::train(rowmajor::Ref::try_from_data(&v[..6000 * D], 6000, D).ok().unwrap(), TransformKind::DoubleHadamard { target_dim: TargetDim::Same }, SupportedMetric::SquaredL2, PreScale::ReciprocalMeanNorm, &mut rand::rngs::StdRng::seed_from_u64(7), GlobalAllocator).unwrap().as_quantizer_impl::<1>().unwrap();
    let size = Quantizer::<GlobalAllocator>::bytes(&q);
    let t = Instant::now();
    let mut codes = vec![0u8; size * N];
    for (c, r) in codes.chunks_mut(size).zip(v.chunks(D)) { Quantizer::<GlobalAllocator>::compress(&q, r, OpaqueMut::new(c), ScopedAllocator::global()).unwrap(); }
    let made = t.elapsed().as_secs_f64() * 1e6 / N as f64;
    let bits: Vec<[u64; D / 64]> = codes.chunks(size).map(|c| std::array::from_fn(|i| u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap()))).collect();
    let (mut found, mut plain, mut first, mut second) = (0usize, 0usize, vec![], vec![]);
    let signs: Vec<[u64; D / 64]> = v.chunks(D).map(|r| std::array::from_fn(|i| (0..64).fold(0, |b, j| b | (u64::from(r[i * 64 + j] > 0.0) << j)))).collect();
    let near = |all: &[[u64; D / 64]], own: &[u64; D / 64], k: usize| { let mut x: Vec<(u32, u32)> = all.iter().enumerate().map(|(i, b)| (b.iter().zip(own).map(|(a, b)| (a ^ b).count_ones()).sum(), i as u32)).collect(); x.select_nth_unstable(k); x.truncate(k); x };
    for a in 0..100 {
        let mut ask: Vec<f32> = v[a * 577 * D..(a * 577 + 1) * D].iter().map(|x| x + die() * 0.01).collect();
        unit(&mut ask);
        let mut top: Vec<(f32, u32)> = v.chunks(D).enumerate().map(|(i, r)| (-r.iter().zip(&ask).map(|(a, b)| a * b).sum::<f32>(), i as u32)).collect();
        top.select_nth_unstable_by(100, |a, b| a.0.total_cmp(&b.0));
        top.truncate(100);
        let t = Instant::now();
        let mut own = vec![0u8; size];
        Quantizer::<GlobalAllocator>::compress(&q, &ask, OpaqueMut::new(&mut own), ScopedAllocator::global()).unwrap();
        let own: [u64; D / 64] = std::array::from_fn(|i| u64::from_le_bytes(own[i * 8..i * 8 + 8].try_into().unwrap()));
        let some = near(&bits, &own, 6000);
        first.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let one = q.fused_query_computer(&ask, QueryLayout::FullPrecision, false, GlobalAllocator, ScopedAllocator::global()).unwrap();
        let mut again: Vec<(f32, u32)> = some.iter().map(|x| (one.evaluate_similarity(Opaque::new(&codes[x.1 as usize * size..(x.1 as usize + 1) * size])).unwrap(), x.1)).collect();
        again.select_nth_unstable_by(200, |a, b| a.0.total_cmp(&b.0));
        again.truncate(200);
        second.push(t.elapsed().as_secs_f64() * 1e3);
        found += top.iter().filter(|x| again.iter().any(|y| y.1 == x.1)).count();
        let own: [u64; D / 64] = std::array::from_fn(|i| (0..64).fold(0, |b, j| b | (u64::from(ask[i * 64 + j] > 0.0) << j)));
        let p = near(&signs, &own, 200);
        plain += top.iter().filter(|x| p.iter().any(|y| y.1 == x.1)).count();
    }
    first.sort_by(f64::total_cmp);
    second.sort_by(f64::total_cmp);
    println!("{{\"bytes\": {size}, \"code_us\": {made:.1}, \"of_10000_in_best_200\": {found}, \"plain_signs\": {plain}, \"bit_scan_ms\": {:.2}, \"second_reading_ms\": {:.2}}}", first[50], second[50]);
}
