//! The better codes, written out in full: take the average off, rotate, keep one bit per number and two factors (RaBitQ).
//! The same with 2 to 8 bits per number for a middle step.

pub struct Codec {
    pub dims: usize,
    pub centre: Vec<f32>,
    flips: [Vec<f32>; 2],
    block: usize,
}

fn hadamard(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        for pair in x.chunks_exact_mut(2 * h) {
            let (a, b) = pair.split_at_mut(h);
            for (a, b) in a.iter_mut().zip(b) {
                let (s, d) = (*a + *b, *a - *b);
                *a = s;
                *b = d;
            }
        }
        h *= 2;
    }
    let scale = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= scale);
}

pub struct Asked {
    pub turned: Vec<f32>,
    pub bits: Vec<u64>,
    pub far: f32,
    table: Vec<[f32; 256]>,
}

impl Codec {
    pub fn new(centre: Vec<f32>) -> Self {
        let dims = centre.len();
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut sign = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            if seed >> 40 & 1 == 1 { 1.0 } else { -1.0 }
        };
        let flips = [(0..dims).map(|_| sign()).collect(), (0..dims).map(|_| sign()).collect()];
        Self { dims, centre, flips, block: if dims.is_power_of_two() { dims } else { dims.next_power_of_two() / 2 } }
    }

    pub fn mean<'a>(dims: usize, rows: impl Iterator<Item = &'a [f32]>) -> Vec<f32> {
        let mut sum = vec![0f64; dims];
        let mut n = 0usize;
        for r in rows {
            sum.iter_mut().zip(r).for_each(|(s, x)| *s += f64::from(*x));
            n += 1;
        }
        sum.into_iter().map(|s| (s / n.max(1) as f64) as f32).collect()
    }

    /// The vector without the average, turned.
    pub fn turn(&self, v: &[f32]) -> Vec<f32> {
        let mut x: Vec<f32> = v.iter().zip(&self.centre).map(|(v, c)| v - c).collect();
        for f in &self.flips {
            x.iter_mut().zip(f).for_each(|(x, f)| *x *= f);
            hadamard(&mut x[..self.block]);
            if self.block < self.dims {
                let from = self.dims - self.block;
                hadamard(&mut x[from..]);
            }
        }
        x
    }

    /// One bit per number; factors: squared length, and the one that makes the estimate right on average.
    pub fn one(&self, turned: &[f32], bits: &mut [u64]) -> [f32; 2] {
        bits.fill(0);
        let (mut long, mut sum) = (0f32, 0f32);
        for (w, part) in bits.iter_mut().zip(turned.chunks(64)) {
            for (i, x) in part.iter().enumerate() {
                *w |= u64::from(*x > 0.0) << i;
                long += x * x;
                sum += x.abs();
            }
        }
        [long, long / sum.max(1e-20)]
    }

    /// `b` bits per number as levels 0 to 2^b - 1, the step chosen so that the code points as nearly as possible the same way.
    pub fn more(&self, turned: &[f32], b: u32, out: &mut [u8]) -> [f32; 2] {
        let top = ((1u32 << b) - 1) as f32;
        let long: f32 = turned.iter().map(|x| x * x).sum();
        let spread = (long / self.dims as f32).sqrt().max(1e-20);
        let level = |x: f32, step: f32| ((x / step + top) * 0.5).round_ties_even().clamp(0.0, top);
        let (mut best, mut keep) = (-1f32, spread);
        for i in 0..14 {
            // The outermost level lies between 1 and 4.25 times the usual size of a number.
            let step = spread * (1.0 + 0.25 * i as f32) / top;
            let (mut gx, mut gg) = (0f32, 0f32);
            for x in turned {
                let g = 2.0 * level(*x, step) - top;
                gx += g * x;
                gg += g * g;
            }
            let c = gx / gg.sqrt().max(1e-20);
            if c > best {
                (best, keep) = (c, step);
            }
        }
        let mut gx = 0f32;
        for (o, x) in out.iter_mut().zip(turned) {
            let l = level(*x, keep);
            *o = l as u8;
            gx += (2.0 * l - top) * x;
        }
        [long, long / gx.max(1e-20)]
    }

    pub fn ask(&self, q: &[f32]) -> Asked {
        let turned = self.turn(q);
        let mut bits = vec![0u64; self.dims.div_ceil(64)];
        self.one(&turned, &mut bits);
        let table = turned
            .chunks(8)
            .map(|c| {
                let mut t = [0f32; 256];
                t[0] = -c.iter().sum::<f32>();
                for i in 1..256usize {
                    let low = i.trailing_zeros() as usize;
                    t[i] = t[i & (i - 1)] + if low < c.len() { 2.0 * c[low] } else { 0.0 };
                }
                t
            })
            .collect();
        Asked { far: turned.iter().map(|x| x * x).sum(), turned, bits, table }
    }
}

/// Estimated squared distance from a 1-bit code.
pub fn near_one(q: &Asked, bits: &[u64], f: [f32; 2]) -> f32 {
    let mut s = 0f32;
    for (t, w) in q.table.chunks_exact(8).zip(bits) {
        let b = w.to_le_bytes();
        s += (0..8).map(|i| t[i][b[i] as usize]).sum::<f32>();
    }
    f[0] + q.far - 2.0 * f[1] * s
}

/// Estimated squared distance from a code of `b` bits per number.
pub fn near_more(q: &Asked, code: &[u8], b: u32, f: [f32; 2]) -> f32 {
    let mut s = [0f32; 16];
    let mut t = [0f32; 16];
    for (c, x) in code.chunks_exact(16).zip(q.turned.chunks_exact(16)) {
        for i in 0..16 {
            s[i] += f32::from(c[i]) * x[i];
            t[i] += x[i];
        }
    }
    let top = ((1u32 << b) - 1) as f32;
    f[0] + q.far - 2.0 * f[1] * (2.0 * s.iter().sum::<f32>() - top * t.iter().sum::<f32>())
}

/// Packs levels of 4 bits, two to a byte.
pub fn pack4(code: &[u8]) -> Vec<u8> {
    code.chunks_exact(2).map(|c| c[0] | c[1] << 4).collect()
}

pub fn near_packed4(q: &Asked, code: &[u8], f: [f32; 2], room: &mut Vec<u8>) -> f32 {
    room.clear();
    room.extend(code.iter().flat_map(|c| [c & 15, c >> 4]));
    near_more(q, room, 4, f)
}

/// The nearest `k` codes by bit distance, ties to the lower place.
pub fn nearest(codes: &[u64], words: usize, own: &[u64], k: usize) -> Vec<(u32, u32)> {
    let mut count = vec![0u32; words * 64 + 1];
    let mut far = Vec::with_capacity(codes.len() / words);
    macro_rules! scan {
        ($n:literal) => {{
            let own: &[u64; $n] = own.try_into().unwrap();
            for c in codes.chunks_exact($n) {
                let c: &[u64; $n] = c.try_into().unwrap();
                let mut d = 0u32;
                for i in 0..$n {
                    d += (c[i] ^ own[i]).count_ones();
                }
                count[d as usize] += 1;
                far.push(d as u16);
            }
        }};
    }
    match words {
        24 => scan!(24),
        16 => scan!(16),
        6 => scan!(6),
        _ => panic!("width"),
    }
    let mut seen = 0usize;
    let cut = count.iter().position(|n| { seen += *n as usize; seen >= k }).unwrap_or(words * 64) as u16;
    let mut out: Vec<(u32, u32)> = far.iter().enumerate().filter(|(_, d)| **d <= cut).map(|(i, d)| (u32::from(*d), i as u32)).collect();
    out.sort_unstable();
    out.truncate(k);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn estimates_are_right_on_average() {
        for dims in [1536usize, 1024, 384] {
            let mut s = 7u64;
            let mut die = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 40) as f32 / 8388608.0 - 1.0 };
            let mut make = || { let mut v: Vec<f32> = (0..dims).map(|_| die()).collect(); let n = v.iter().map(|x| x * x).sum::<f32>().sqrt(); v.iter_mut().for_each(|x| *x /= n); v };
            let c = Codec::new(vec![0.01; dims]);
            let mut off = [0f32; 3];
            let (mut q, mut a) = (vec![], c.ask(&vec![0.0; dims]));
            for n in 0..2000 {
                // The errors of one question go together, so the average is taken over 50 questions.
                if n % 40 == 0 { q = make(); a = c.ask(&q); }
                let v: Vec<f32> = make().iter().zip(&q).map(|(x, y)| 0.8 * x + 0.5 * y).collect();
                let real: f32 = v.iter().zip(&q).map(|(x, y)| (x - y) * (x - y)).sum();
                let t = c.turn(&v);
                let mut bits = vec![0u64; dims.div_ceil(64)];
                let f = c.one(&t, &mut bits);
                off[0] += near_one(&a, &bits, f) - real;
                for (i, b) in [(1usize, 4u32), (2, 8)] {
                    let mut m = vec![0u8; dims];
                    let f = c.more(&t, b, &mut m);
                    let e = near_more(&a, &m, b, f);
                    off[i] += (e - real).abs();
                    if b == 4 { assert!((near_packed4(&a, &pack4(&m), f, &mut Vec::new()) - e).abs() < 1e-3); }
                }
            }
            assert!(off[0].abs() / 2000.0 < 0.01 && off[1] / 2000.0 < 0.01 && off[2] / 2000.0 < 0.002, "{dims} {off:?}");
        }
    }
}
