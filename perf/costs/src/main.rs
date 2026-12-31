//! Times of single pieces of work, as the parser does them: `COST kind size ms`, the median of several runs.
use contextual_worker::formulas::{docx, mfr::Mfr};
use contextual_worker::tables::tatr::Tatr;
use contextual_worker::trust::walk;
use docling_pdf::pdf_meta::PdfMeta;
use docling_pdf::pdfium_backend::{BitmapRender, walk_pages};
use docling_pdf::render::render_page;
use docling_pdf::{OcrLang, OcrModel, PdfError, TextOptions};
use image::{Rgb, RgbImage};
use std::path::Path;
use std::time::Instant;
fn median(n: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..n).map(|_| { let s = Instant::now(); f(); s.elapsed().as_secs_f64() * 1e3 }).collect();
    t.sort_by(f64::total_cmp); t[n / 2]
}
fn texty(w: u32, h: u32) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| if (x / 3 + y / 5) % 4 == 0 && y % 12 > 3 { Rgb([20; 3]) } else { Rgb([250; 3]) })
}
fn say(kind: &str, size: impl std::fmt::Display, ms: f64) { println!("COST {kind} {size} {ms:.4}"); }
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (corpus, crops) = (&args[1], &args[2]);
    let config = contextual_core::Config::from_environment(None).unwrap();
    let models = Path::new(&config.parser.models_dir);
    let mut tatr = Tatr::load(&models.join(&config.tables.tatr_model), 4).unwrap();
    for (w, h) in [(2000, 60), (2000, 120), (2000, 250), (1000, 250), (1000, 500), (1000, 750), (1000, 1000), (500, 1000), (120, 1000)] {
        let image = texty(w, h); tatr.objects(&image, 1000).unwrap();
        say("table", format!("{w}x{h}"), median(7, || { tatr.objects(&image, 1000).unwrap(); }));
    }
    let mut ocr = OcrModel::load_with(OcrLang::En, 1).unwrap();
    for n in [1usize, 16] { for w in [30u32, 100, 400, 900, 1500, 1800, 3000, 6000, 16384] {
        if n == 16 && w > 6000 { continue; }
        // Each line another width by a few columns, as real lines are: one run each.
        let lines: Vec<RgbImage> = (0..n as u32).map(|k| texty(w + k * 3, 48)).collect(); ocr.recognize_crops(&lines).unwrap();
        say("lines", format!("{n}x{w}"), median(5, || { ocr.recognize_crops(&lines).unwrap(); }));
    } }
    let same: Vec<RgbImage> = (0..16).map(|_| texty(400, 48)).collect();
    say("lines_same_width", "16x400", median(5, || { ocr.recognize_crops(&same).unwrap(); }));
    let dir = models.join("pix2text_mfr");
    let mut mfr = Mfr::load(&dir.join("encoder_model.onnx"), &dir.join("decoder_model.onnx"), &dir.join("tokenizer.json"), 4, 1024).unwrap();
    let mut names: Vec<_> = std::fs::read_dir(crops).unwrap().map(|e| e.unwrap().path()).collect(); names.sort();
    for p in names { let image = image::open(p).unwrap().to_rgb8(); let mut n = 0; let ms = median(3, || { n = mfr.recognize(&image, None).unwrap().ids.len(); }); say("formula", n, ms); }
    // Noise makes the model write until its cap: long outputs.
    for cap in [200usize, 500, 1024] {
        let mut long = Mfr::load(&dir.join("encoder_model.onnx"), &dir.join("decoder_model.onnx"), &dir.join("tokenizer.json"), 4, cap).unwrap();
        let image = texty(900, 700); let mut n = 0; let ms = median(1, || { n = long.recognize(&image, None).unwrap().ids.len(); }); say("formula_long", n, ms);
    }
    let text = || TextOptions { word_gap: None, keep_typography: config.parser.pdf_keep_typography, embedded_pictures: false };
    for kind in ["gov", "tables", "papers", "scans"] {
        let mut files: Vec<_> = std::fs::read_dir(Path::new(corpus).join(kind)).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "pdf")).collect(); files.sort();
        for (k, p) in files.iter().enumerate().take(6) {
            let bytes = std::fs::read(p).unwrap(); let Some(meta) = PdfMeta::open(&bytes) else { continue }; let pages = meta.page_count().min(12);
            let mut t: Vec<f64> = (0..pages).map(|i| median(1, || { std::hint::black_box(render_page(&meta, i, 2.0)); })).collect(); t.sort_by(f64::total_cmp);
            say("page_drawn_fastest", format!("{kind}{k}"), t[0]); say("page_drawn_median", format!("{kind}{k}"), t[pages / 2]);
            let s = Instant::now();
            let _ = walk_pages::<PdfError, _>(&bytes, None, true, true, Some((0, pages - 1)), BitmapRender::OnDemand, text(), |_, _, mut page| { page.resolve_image()?; Ok(()) });
            say("page_drawn_with_text", format!("{kind}{k}"), s.elapsed().as_secs_f64() * 1e3 / pages as f64);
            if let Ok(doc) = lopdf::Document::load_mem(&bytes) { let s = Instant::now(); let f = walk::read(&doc, 500); say("page_walked", format!("{kind}{k}"), s.elapsed().as_secs_f64() * 1e3 / f.pages.len().max(1) as f64); }
        }
    }
    let sig = |k: usize, n: usize| -> String { let mut x = k as u64 + 1; (0..n).map(|_| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1); char::from(b'a' + ((x >> 40) % 26) as u8) }).collect() };
    for n in [8usize, 64, 512] {
        let equations: Vec<docx::Equation> = (0..2000).map(|k| docx::Equation { latex: sig(k, n), hidden: false }).collect();
        let children: Vec<_> = (0..200).map(|k| serde_json::json!({"$ref": format!("#/texts/{k}")})).collect();
        let texts: Vec<_> = (0..200).map(|k| serde_json::json!({"label": "formula", "text": sig(k + 5000, n)})).collect();
        let doc = serde_json::json!({"body": {"children": children}, "texts": texts});
        say("equations_matched_200", n, median(3, || { let mut d = doc.clone(); docx::apply(&mut d, &equations, None); }));
    }
}
