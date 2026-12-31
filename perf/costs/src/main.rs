//! What the budgets charge for a piece of work beside what it takes: `COST kind size ms charged_ms`, the median of several runs.
use contextual_worker::charts::read_region;
use contextual_worker::formulas::logic::{Glyph, OVER_BUDGET, rebuild_within};
use contextual_worker::formulas::omml::{MathDefaults, to_latex};
use contextual_worker::formulas::{docx, mfr::Mfr, xml::Element};
use contextual_worker::tables::{scan::ScanOcr, tatr::Tatr};
use contextual_worker::trust::walk;
use contextual_worker::work::{self, Budget};
use docling_pdf::pdf_meta::PdfMeta;
use docling_pdf::pdfium_backend::{BitmapRender, walk_pages};
use docling_pdf::render::render_page;
use docling_pdf::{OcrLang, OcrModel, PdfError, TextOptions};
use image::{Rgb, RgbImage};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
fn median(n: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..n).map(|_| { let s = Instant::now(); f(); s.elapsed().as_secs_f64() * 1e3 }).collect();
    t.sort_by(f64::total_cmp); t[n / 2]
}
fn texty(w: u32, h: u32) -> RgbImage { RgbImage::from_fn(w, h, |x, y| if (x / 3 + y / 5) % 4 == 0 && y % 12 > 3 { Rgb([20; 3]) } else { Rgb([250; 3]) }) }
fn say(kind: &str, size: impl std::fmt::Display, ms: f64, nanos: u64) { println!("COST {kind} {size} {ms:.4} {:.4}", nanos as f64 / 1e6); }
fn pdfs(corpus: &str, kind: &str) -> Vec<std::path::PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(Path::new(corpus).join(kind)).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "pdf")).collect();
    files.sort(); files
}
fn main() {
    let args: Vec<String> = std::env::args().collect(); let (corpus, fixtures) = (&args[1], Path::new(&args[2]));
    let config = contextual_core::Config::from_environment(None).unwrap(); let models = Path::new(&config.parser.models_dir);
    let mut tatr = Tatr::load(&models.join(&config.tables.tatr_model), 4).unwrap();
    for (w, h) in [(2000, 60), (2000, 120), (2000, 250), (1000, 250), (1000, 500), (1000, 750), (1000, 1000)] {
        let image = texty(w, h); tatr.objects(&image, 1000).unwrap();
        say("table_model", format!("{w}x{h}"), median(7, || { tatr.objects(&image, 1000).unwrap(); }), work::table_model(Tatr::pixels(&image, 1000)));
    }
    let mut scan = ScanOcr::load(4, OcrLang::En).unwrap();
    for (w, h) in [(300, 100), (1000, 100), (1000, 400), (1100, 900), (1200, 1600)] {
        let image = RgbImage::from_pixel(w, h, Rgb([255; 3])); scan.words(&image).unwrap();
        say("scanned_table_lines_found", format!("{w}x{h}"), median(5, || { scan.words(&image).unwrap(); }), work::lines_found(u64::from(w * h)));
    }
    let mut ocr = OcrModel::load_with(OcrLang::En, 1).unwrap();
    for (name, n, w) in [("short_words", 16usize, 30u32), ("short_words", 16, 100), ("half_lines", 16, 700), ("full_lines", 16, 1800), ("one_full_line", 1, 1800), ("one_short_word", 1, 40), ("long_lines", 16, 4000)] {
        let lines: Vec<RgbImage> = (0..n as u32).map(|k| texty(w + k * 3, 48)).collect(); ocr.recognize_crops(&lines).unwrap();
        say(name, format!("{n}x{w}"), median(5, || { ocr.recognize_crops(&lines).unwrap(); }), lines.iter().map(|l| work::line_read(u64::from(l.width()))).sum());
    }
    let same: Vec<RgbImage> = (0..16).map(|_| texty(400, 48)).collect();
    say("lines_of_one_width", "16x400", median(5, || { ocr.recognize_crops(&same).unwrap(); }), 16 * work::line_read(400));
    let row = [texty(16384, 48)]; let mut two = OcrModel::load_with(OcrLang::En, 1).unwrap();
    say("picture_rows_two_at_once", "2x16384", median(3, || std::thread::scope(|s| { s.spawn(|| ocr.recognize_crops(&row).unwrap()); two.recognize_crops(&row).unwrap(); })), 2 * 16384 * work::ROW_COLUMN);
    let dir = models.join("pix2text_mfr");
    let load = |cap| Mfr::load(&dir.join("encoder_model.onnx"), &dir.join("decoder_model.onnx"), &dir.join("tokenizer.json"), 4, cap).unwrap();
    let charged = |n: usize| work::FORMULA_IMAGE + (1..=n + 1).map(work::formula_token).sum::<u64>();
    let mut mfr = load(1024); let mut names: Vec<_> = std::fs::read_dir(fixtures.join("formulas/crops")).unwrap().map(|e| e.unwrap().path()).collect(); names.sort();
    for p in names { let image = image::open(p).unwrap().to_rgb8(); let mut n = 0; let ms = median(3, || { n = mfr.recognize(&image, None).unwrap().ids.len(); }); say("formula", format!("{n}tok"), ms, charged(n)); }
    for cap in [200usize, 500, 1024] { let mut long = load(cap); let image = texty(900, 700); let mut n = 0; let ms = median(1, || { n = long.recognize(&image, None).unwrap().ids.len(); }); say("formula_long", format!("{n}tok"), ms, charged(n - 1)); }
    let text = || TextOptions { word_gap: None, keep_typography: config.parser.pdf_keep_typography, embedded_pictures: false };
    for kind in ["gov", "tables", "papers", "scans", "slides"] {
        for (k, p) in pdfs(corpus, kind).iter().enumerate().take(8) {
            let bytes = std::fs::read(p).unwrap(); let Some(meta) = PdfMeta::open(&bytes) else { continue }; let pages = meta.page_count().min(12); let label = format!("{kind}{k}");
            let ms: f64 = (0..pages).map(|i| median(1, || { std::hint::black_box(render_page(&meta, i, 2.0)); })).sum(); say("pages_drawn", &label, ms, pages as u64 * work::PAGE_DRAWN);
            let s = Instant::now(); let _ = walk_pages::<PdfError, _>(&bytes, None, true, true, Some((0, pages - 1)), BitmapRender::OnDemand, text(), |_, _, mut page| { page.resolve_image()?; Ok(()) });
            say("pages_with_text", &label, s.elapsed().as_secs_f64() * 1e3, pages as u64 * work::PAGE_WITH_TEXT);
            if let Ok(doc) = lopdf::Document::load_mem(&bytes) { let b = Budget::ms(3_600_000); let s = Instant::now(); walk::read_within(&doc, 500, Some(&b)); say("pages_walked", &label, s.elapsed().as_secs_f64() * 1e3, b.used()); }
        }
    }
    let charts = &config.charts; let mut names: Vec<_> = std::fs::read_dir(fixtures.join("charts")).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "pdf")).collect(); names.sort();
    for p in names.iter().step_by(4) {
        let doc = lopdf::Document::load(p).unwrap(); let id = doc.get_pages()[&1]; let (page, shapes) = walk::read_page_shapes(&doc, 0, id, &walk::hidden_groups(&doc), &mut HashMap::new());
        let mut used = 0; let ms = median(9, || { let b = Budget::ms(3_600_000); let _ = read_region(&page, &shapes, [0.0, 0.0, page.width, page.height], charts, &contextual_worker::charts::drawing::keep_all, Some(&b)); used = b.used(); });
        say("chart_read", p.file_stem().unwrap().to_string_lossy(), ms, used);
    }
    for n in [10usize, 100, 400, 1500] {
        let glyphs: Vec<Glyph> = (0..n).map(|k| { let (x, y) = (10.0 + 6.0 * (k % 60) as f64, 600.0 - 14.0 * (k / 60) as f64 + if k % 5 == 4 { 4.0 } else { 0.0 }); let size = if k % 5 == 4 { 7.0 } else { 10.0 };
            Glyph { u: u32::from(b'a') + (k % 26) as u32, font: "CMMI10".into(), size, x0: x, y0: y, x1: x + 5.0, y1: y + 0.45 * size, ox: x, oy: y, raw: false } }).collect();
        let ms = median(5, || { std::hint::black_box(rebuild_within(&glyphs, &[], None)); });
        // The least work it is allowed to end with is what it is charged.
        let (mut lo, mut hi) = (1u64, 1u64 << 40); while lo < hi { let mid = lo + (hi - lo) / 2; let cut = rebuild_within(&glyphs, &[], Some(mid)).notes.iter().any(|n| n == OVER_BUDGET); if cut { lo = mid + 1 } else { hi = mid } }
        say("glyph_rebuild", n, ms, lo);
    }
    let cases: Vec<serde_json::Value> = std::fs::read_to_string(fixtures.join("formulas/omml_cases.jsonl")).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
    let xml: Vec<&str> = cases.iter().filter_map(|c| c["omml"].as_str()).filter(|x| roxmltree::Document::parse(x).is_ok()).collect(); let docs: Vec<_> = xml.iter().map(|x| roxmltree::Document::parse(x).unwrap()).collect();
    say("equations_converted", docs.len(), median(5, || for d in &docs { std::hint::black_box(to_latex(&Element::from_node(d.root_element(), 256), &MathDefaults::default())); }), xml.iter().map(|x| work::EQUATION + x.len() as u64 * work::LETTER).sum());
    let sig = |k: usize, n: usize| -> String { let mut x = k as u64 + 1; (0..n).map(|_| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1); char::from(b'a' + ((x >> 40) % 26) as u8) }).collect() };
    for n in [4usize, 16, 64, 512] {
        let equations: Vec<docx::Equation> = (0..2000).map(|k| docx::Equation { latex: sig(k, n), hidden: false }).collect(); let children: Vec<_> = (0..100).map(|k| serde_json::json!({"$ref": format!("#/texts/{k}")})).collect();
        let texts: Vec<_> = (0..100).map(|k| serde_json::json!({"label": "formula", "text": sig(k + 5000, n)})).collect(); let doc = serde_json::json!({"body": {"children": children}, "texts": texts}); let mut used = 0;
        say("equations_matched_100", n, median(3, || { let mut d = doc.clone(); let b = Budget::ms(3_600_000); docx::apply_checked(&mut d, &equations, Some(&b), true); used = b.used(); }), used);
    }
}
