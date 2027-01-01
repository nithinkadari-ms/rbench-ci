//! tok DIR LANG: for each line of corpus.jsonl, then of queries.jsonl, the words charabia finds (title and text apart),
//! and the text with its characters folded the way charabia folds them (written forms of Han characters, kana, widths).
use std::io::{BufWriter, Write};

use charabia::{Language, TokenizerBuilder};
use serde_json::{Value, json};
use unicode_normalization::UnicodeNormalization;

fn contextual(c: char) -> bool { matches!(u32::from(c), 0x0E00..=0x0EFF | 0x1000..=0x11FF | 0x1780..=0x17FF | 0x3040..=0x31FF | 0x3400..=0x9FFF | 0xA960..=0xA97F | 0xAC00..=0xD7FF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F) }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, lang) = (&a[1], a[2].as_str());
    let only = [match lang { "zh" => Language::Cmn, "ja" => Language::Jpn, "ko" => Language::Kor, "th" => Language::Tha, "de" => Language::Deu, _ => Language::Eng }];
    let mut b = TokenizerBuilder::default();
    b.allow_list(&only);
    let t = b.build();
    let words = |x: &str| t.tokenize(x).filter(|w| w.is_word()).map(|w| w.lemma().split_whitespace().collect::<String>()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
    let fold = |x: &str| -> String {
        // One rule for every language, and only for scripts without spaces and for wide and narrow forms.
        let ours = |c: char| contextual(c) || ('\u{FF00}'..='\u{FFEF}').contains(&c);
        x.chars().flat_map(|c| if ours(c) { c.nfkc().collect::<Vec<_>>() } else { vec![c] }).map(|c| match c {
            '\u{30A1}'..='\u{30F6}' => char::from_u32(c as u32 - 0x60).unwrap(),
            _ => irg_kvariants::KVARIANTS.get(&c).map_or(c, |k| k.destination_ideograph),
        }).nfc().collect()
    };
    let mut out = BufWriter::new(std::fs::File::create(format!("{dir}/tok.jsonl")).unwrap());
    let start = std::time::Instant::now();
    for f in ["corpus", "queries"] {
        for l in std::fs::read_to_string(format!("{dir}/{f}.jsonl")).unwrap().lines() {
            let v: Value = serde_json::from_str(l).unwrap();
            let (h, x) = (v["title"].as_str().unwrap_or(""), v["text"].as_str().unwrap());
            writeln!(out, "{}", json!({"tw": words(h), "w": words(x), "tf": fold(h), "f": fold(x)})).unwrap();
        }
    }
    let rss = std::fs::read_to_string("/proc/self/status").unwrap().lines().find(|l| l.starts_with("VmHWM")).unwrap().split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() / 1024;
    println!("charabia {lang}: {:.1} s, {rss} MB at most, program {} MB", start.elapsed().as_secs_f64(), std::fs::metadata(std::env::current_exe().unwrap()).unwrap().len() / 1_000_000);
}
