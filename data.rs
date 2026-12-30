pub const D: usize = 1536;
pub const N: usize = 3000;
pub fn data() -> Vec<f32> {
    let mut s = 1u64;
    let mut v: Vec<f32> = (0..N * D).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 40) as f32 / 8388608.0) - 1.0 }).collect();
    for r in v.chunks_mut(D) { let n = r.iter().map(|x| x * x).sum::<f32>().sqrt(); r.iter_mut().for_each(|x| *x /= n); }
    v
}
pub fn done(found: usize) { println!("{{\"found_itself\": {found}, \"of\": 200}}"); std::process::exit(i32::from(found < 190)); }
