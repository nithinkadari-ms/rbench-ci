mod exact;
mod grep;
mod lang;
mod vector;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a[0].as_str() {
        "lang" => lang::run(&a[1], &a[2], &a[3]),
        "chat" => lang::chat(&a[1], &a[2]),
        "exact" => exact::run(&a[1], &a[2]),
        "shared" => exact::shared(&a[1], &a[2]),
        "grep" => grep::run(&a[1]),
        "vec" => vector::run(&a[1], a[2].parse()?),
        other => anyhow::bail!("unknown {other}"),
    }
}

pub fn pct(ms: &mut [f64]) -> [f64; 2] {
    ms.sort_by(f64::total_cmp);
    let at = |p: f64| (ms[((ms.len() - 1) as f64 * p) as usize] * 100.0).round() / 100.0;
    [at(0.5), at(0.95)]
}

/// JSON lines {id, text, title}
pub fn read(path: &str) -> anyhow::Result<Vec<(String, String, String)>> {
    use std::io::BufRead;
    let mut out = Vec::new();
    for line in std::io::BufReader::new(std::fs::File::open(path)?).lines() {
        let v: serde_json::Value = serde_json::from_str(&line?)?;
        let s = |k: &str| match &v[k] {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Null => String::new(),
            other => other.to_string(),
        };
        out.push((s("id"), s("text"), s("title")));
    }
    Ok(out)
}
