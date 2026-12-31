
/// Vector lists made elsewhere, joined to the same keyword lists: LISTS are files of 100 places a question; the first is
/// the exact one, the second today's.
pub fn lists(dirs: &[PathBuf], names: &[String]) -> Result<()> {
    let mut asked: Vec<(Question, usize)> = Vec::new();
    let mut gold: Vec<HashSet<(u32, u32)>> = Vec::new();
    for (d, dir) in dirs.iter().enumerate() {
        let mut place = Vec::new();
        for x in crate::common::lines(&dir.join("passages.jsonl"))? {
            place.push(x?["pid"].as_u64().unwrap_or(0) as u32);
        }
        for q in questions(dir, usize::MAX)? {
            gold.push(q.gold.iter().filter_map(|p| Some((d as u32, place.binary_search(p).ok()? as u32))).collect());
            asked.push((q, d));
        }
    }
    let evidence = Evidence::of(dirs, &asked)?;
    let mut before: Vec<Vec<(bool, bool)>> = Vec::new();
    for name in names {
        let bytes = std::fs::read(name)?;
        let of = |i: usize| -> Vec<(u32, u32)> { bytes[i * 400..(i + 1) * 400].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).filter(|p| *p != u32::MAX).map(|p| (p / 600_000, p % 600_000)).collect() };
        let is: Vec<(bool, bool)> = (0..asked.len()).map(|i| evidence.holds(i, &of(i), &gold[i])).collect();
        let mut out = serde_json::Map::new();
        for (what, r) in [("exact", 0usize), ("today", 1)] {
            let Some(was) = before.get(r) else { continue };
            for (kind, f) in [("pool", (|x: &(bool, bool)| x.0) as fn(&(bool, bool)) -> bool), ("ten", |x: &(bool, bool)| x.1)] {
                let lost: Vec<&str> = (0..asked.len()).filter(|i| f(&was[*i]) && !f(&is[*i])).map(|i| asked[i].0.id.as_str()).collect();
                let won = (0..asked.len()).filter(|i| !f(&was[*i]) && f(&is[*i])).count();
                // [half for choosing, half for reporting]
                let halves = [0usize, 1].map(|h| (0..asked.len()).filter(|i| i % 2 == h && f(&was[*i]) && !f(&is[*i])).count());
                out.insert(format!("{kind}_lost_against_{what}"), json!(halves));
                out.insert(format!("{kind}_won_against_{what}"), json!(won));
                if !lost.is_empty() {
                    use std::io::Write;
                    let mut f = std::fs::OpenOptions::new().create(true).append(true).open("out/lost.jsonl")?;
                    writeln!(f, "{}", json!({"evidence": name, "sets": dirs.len(), "kind": kind, "against": what, "questions": lost}))?;
                }
            }
        }
        say(json!({"step": "evidence", "list": name, "sets": dirs.len(), "questions": asked.len(), "pool": is.iter().filter(|x| x.0).count(), "ten": is.iter().filter(|x| x.1).count(), "compared": out}));
        before.push(is);
    }
    Ok(())
}
