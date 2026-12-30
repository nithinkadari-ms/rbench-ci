use candle_core::{Device, Tensor};
use serde_json::{json, Value};
use std::{collections::HashMap, fs, path::Path, time::Instant};
fn f32s(p: &Path) -> Vec<f32> {
    fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(&a[1]);
    let reps: usize = a[2].parse()?;
    let meta: Value = serde_json::from_slice(&fs::read(dir.join("meta.json"))?)?;
    let t = Instant::now();
    let model = candle_onnx::read_file(meta["model"].as_str().unwrap())?;
    let load = t.elapsed().as_secs_f64();
    let mut ms = Vec::new();
    let mut shapes = Vec::new();
    for rep in 0..reps + 1 {
        for (i, item) in meta["items"].as_array().unwrap().iter().enumerate() {
            let mut inp = HashMap::new();
            for x in item.as_array().unwrap() {
                let shape: Vec<usize> = x["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                inp.insert(x["name"].as_str().unwrap().to_string(), Tensor::from_vec(f32s(&dir.join(x["file"].as_str().unwrap())), shape, &Device::Cpu)?);
            }
            let t = Instant::now();
            let out = candle_onnx::simple_eval(&model, inp)?;
            let e = t.elapsed().as_secs_f64() * 1e3;
            if rep > 0 || reps == 0 { ms.push(e); }
            if rep == 0 {
                let mut o = Vec::new();
                for (k, v) in model.graph.as_ref().unwrap().output.iter().enumerate() {
                    let w = &out[&v.name];
                    let d = w.flatten_all()?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?;
                    fs::write(dir.join(format!("candle_{i}_{k}.bin")), d.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    o.push(json!({"name": v.name, "shape": w.dims()}));
                }
                shapes.push(o);
            }
        }
    }
    println!("RESULT {}", json!({"load_s": load, "ms": ms, "outs": shapes}));
    Ok(())
}
