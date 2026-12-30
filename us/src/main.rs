include!("../../data.rs");
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};
fn main() {
    let v = data();
    let o = IndexOptions { dimensions: D, metric: MetricKind::IP, quantization: ScalarKind::F16, connectivity: 16, expansion_add: 128, expansion_search: 128, multi: false };
    let x = Index::new(&o).unwrap();
    x.reserve(N).unwrap();
    for (i, r) in v.chunks(D).enumerate() { x.add(i as u64, r).unwrap(); }
    x.save("us.index").unwrap();
    let y = Index::new(&o).unwrap();
    y.load("us.index").unwrap();
    println!("simd: {}", y.hardware_acceleration());
    done((0..200).filter(|i| y.search(&v[i * D..(i + 1) * D], 10).unwrap().keys.contains(&(*i as u64))).count());
}
