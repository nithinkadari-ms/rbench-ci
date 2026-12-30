include!("../../data.rs");
use diskann::graph::config;
use diskann_disk::{QuantizationType, build::{builder::build::DiskIndexBuilder, configuration::{DiskIndexBuildConfig, MemoryBudget, NumPQChunks, VamanaBuildConfig}}, data_model::{AdHoc, CachingStrategy}, disk_index_build_parameter::DISK_SECTOR_LEN, search::{provider::{aligned_file_reader::AlignedFileReaderFactory, disk_provider::DiskIndexSearcher, disk_vertex_provider_factory::DiskVertexProviderFactory}, search_mode::SearchMode}, storage::{DiskIndexWriter, disk_index_reader::DiskIndexReader}};
use diskann_providers::storage::{FileStorageProvider, get_compressed_pq_file, get_disk_index_file, get_pq_pivot_file};
use diskann_vector::distance::Metric;
fn main() {
    let v = data();
    let mut b: Vec<u8> = Vec::new();
    b.extend((N as u32).to_le_bytes()); b.extend((D as u32).to_le_bytes()); v.iter().for_each(|x| b.extend(x.to_le_bytes()));
    std::fs::write("data.bin", b).unwrap();
    let g = config::Builder::new(32, config::MaxDegree::default_slack(), 100, Metric::L2.into()).build().unwrap();
    let c = DiskIndexBuildConfig::new(Metric::L2, 2, NumPQChunks::new_with(192, D).unwrap(), VamanaBuildConfig { graph: g, memory_budget: MemoryBudget::try_from_gb(2.0).unwrap(), build_quantization: QuantizationType::FP, prefetch_lookahead: None });
    DiskIndexBuilder::<AdHoc<f32>, FileStorageProvider>::new(&FileStorageProvider, c, DiskIndexWriter::new("data.bin".into(), "dkix".into(), None, DISK_SECTOR_LEN).unwrap()).build().unwrap();
    let r = DiskIndexReader::new(get_pq_pivot_file("dkix"), get_compressed_pq_file("dkix"), &FileStorageProvider).unwrap();
    let s: DiskIndexSearcher<AdHoc<f32>, DiskVertexProviderFactory<AdHoc<f32>, AlignedFileReaderFactory>> = DiskIndexSearcher::new(usize::MAX, &r, DiskVertexProviderFactory::from_disk_index_path(get_disk_index_file("dkix"), CachingStrategy::None).unwrap(), Metric::L2).unwrap();
    done((0..200usize).filter(|i| diskann_utils::future::poll_synchronous(s.search(&v[i * D..(i + 1) * D], 10, 100, Some(4), SearchMode::graph())).unwrap().results.iter().any(|x| x.vertex_id == *i as u32)).count());
}
