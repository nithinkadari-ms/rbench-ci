include!("../../data.rs");
use faiss::{Index, MetricType, index_factory};
fn main() {
    let v = data();
    let mut x = index_factory(D as u32, "HNSW32,SQfp16", MetricType::InnerProduct).unwrap();
    x.train(&v).unwrap();
    x.add(&v).unwrap();
    done((0..200usize).filter(|i| x.search(&v[i * D..(i + 1) * D], 10).unwrap().labels.iter().any(|l| l.get() == Some(*i as u64))).count());
}
