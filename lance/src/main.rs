include!("../../data.rs");
use std::sync::Arc;
use arrow_array::{Array, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, RecordBatchReader, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lancedb::{DistanceType, index::{Index, vector::IvfRqIndexBuilder}, query::{ExecutableQuery, QueryBase}};
fn main() {
    let v = data();
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt32, false), Field::new("vector", DataType::FixedSizeList(item.clone(), D as i32), true)]));
    let b = RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt32Array::from_iter_values(0..N as u32)), Arc::new(FixedSizeListArray::try_new(item, D as i32, Arc::new(Float32Array::from(v.clone())), None).unwrap())]).unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    let found = rt.block_on(async {
        let r: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(vec![Ok(b)], schema));
        let t = lancedb::connect("lancedir").execute().await.unwrap().create_table("t", r).execute().await.unwrap();
        t.create_index(&["vector"], Index::IvfRq(IvfRqIndexBuilder::default().distance_type(DistanceType::L2).num_partitions(4))).execute().await.unwrap();
        let mut found = 0;
        for i in 0..200usize {
            let got: Vec<RecordBatch> = t.vector_search(&v[i * D..(i + 1) * D]).unwrap().distance_type(DistanceType::L2).limit(10).nprobes(4).unwrap().refine_factor(5).execute().await.unwrap().try_collect().await.unwrap();
            found += usize::from(got.iter().any(|b| b.column_by_name("id").unwrap().as_any().downcast_ref::<UInt32Array>().unwrap().values().contains(&(i as u32))));
        }
        found
    });
    done(found);
}
