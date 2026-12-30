use ort::ep::{cpu::CPU, ExecutionProvider as _};
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use serde_json::{json, Value};
use std::{borrow::Cow, fs, path::Path, time::Instant};
fn f32s(p: &Path) -> Vec<f32> {
    fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "linux")]
    unsafe { libc::mallopt(libc::M_MMAP_THRESHOLD, 4 << 20); }
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(&a[1]);
    let threads: usize = a[2].parse()?;
    let arena = a.get(4).is_some_and(|v| v == "arena");
    let meta: Value = serde_json::from_slice(&fs::read(dir.join("meta.json"))?)?;
    let t = Instant::now();
    let env = ort::init().with_name("rt").with_telemetry(false).build()?;
    let mut b = Session::builder(&env)?.with_intra_threads(threads).map_err(|e| e.to_string())?;
    if meta["pin"].as_bool() == Some(true) { b = b.with_dimension_override("batch", 1).map_err(|e| e.to_string())?; }
    if !arena {
        b = b.with_config_entry("session.use_device_allocator_for_initializers", "1").map_err(|e| e.to_string())?;
        CPU::default().with_arena_allocator(false).register(&mut b)?;
    }
    let mut s = b.commit_from_file(meta["model"].as_str().unwrap())?;
    let load = t.elapsed().as_secs_f64();
    let names: Vec<String> = s.outputs().iter().map(|o| o.name().to_string()).collect();
    let mut ms = Vec::new();
    let mut shapes = Vec::new();
    let reps: usize = a[3].parse()?;
    for rep in 0..reps + 1 {
        for (i, item) in meta["items"].as_array().unwrap().iter().enumerate() {
            let mut inp: Vec<(Cow<str>, SessionInputValue)> = Vec::new();
            for x in item.as_array().unwrap() {
                let shape: Vec<usize> = x["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                inp.push((x["name"].as_str().unwrap().to_string().into(), Tensor::from_array((shape, f32s(&dir.join(x["file"].as_str().unwrap()))))?.into()));
            }
            let t = Instant::now();
            let out = s.run(inp)?;
            let e = t.elapsed().as_secs_f64() * 1e3;
            if rep > 0 { ms.push(e); }
            if rep == 0 {
                let mut o = Vec::new();
                for (k, n) in names.iter().enumerate() {
                    if let Ok((sh, d)) = out[n.as_str()].try_extract_tensor::<f32>() {
                        let bytes: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
                        fs::write(dir.join(format!("ortb_{i}_{k}.bin")), bytes)?;
                        o.push(json!({"name": n, "shape": sh.iter().copied().collect::<Vec<i64>>()}));
                    }
                }
                shapes.push(o);
            }
        }
    }
    println!("RESULT {}", json!({"load_s": load, "ms": ms, "outs": shapes}));
    Ok(())
}
