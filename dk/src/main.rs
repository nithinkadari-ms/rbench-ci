include!("../../data.rs");
use diskann::graph::{config, search::Knn};
use diskann::neighbor::Neighbor;
use diskann_inmem::{Index, num::{Capacity, MaxDegree}, repr::full};
use diskann_utils::views::rowmajor::Owned;
use diskann_vector::distance::Metric;
fn main() {
    let v = data();
    let g = config::Builder::new(32, config::MaxDegree::new(42), 100, Metric::L2.into()).build().unwrap();
    let c = full::Config::new(Capacity::new(N), MaxDegree::new(g.max_degree().get()), Metric::L2, Owned::row_vector(v[..D].to_vec().into())).unwrap();
    let x = Index::<_, u32>::new(c, g).unwrap();
    { let w = x.write().unwrap(); for (i, r) in v.chunks(D).enumerate() { w.insert(r, i as u32).unwrap(); } }
    done((0..200usize).filter(|i| { let mut out: Vec<Neighbor<u32>> = Vec::new(); x.read().unwrap().search(&v[i * D..(i + 1) * D], Knn::new(100, None).unwrap(), &mut out).unwrap(); out.iter().any(|n| *n.id() == *i as u32) }).count());
}
