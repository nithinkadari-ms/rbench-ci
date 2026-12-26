use std::{env, path::PathBuf, sync::Arc};

use sonic::lexer::preprocessor::Preprocessor;
use sonic::store::{StoreItemBuilder, fst::FstStorePool, kv::KvStorePool};
use sonic::{Config, Executor};

fn main() {
    let root = PathBuf::from(env::args_os().nth(1).expect("pass an empty store directory"));
    assert!(!root.exists());
    std::fs::create_dir(&root).expect("create empty store directory");
    let settings = r#"
[normalization]
unicode_normalization = "nfkc"
diacritic_folding_enabled = false
stemming_enabled = false
[tokenization]
detect_special_patterns = true
compat_split_special_patterns = false
[stopwords]
allow = []
deny = []
[search]
query_limit_default = 10
query_limit_maximum = 150
query_alternates_try = 0
query_minimum_term_idf_default = 0.0
query_minimum_term_idf_minimum_object_count = 100
suggest_limit_default = 5
suggest_limit_maximum = 20
list_limit_default = 100
list_limit_maximum = 500
typo_factor_word_lengths = [4, 7, 10]
[store.kv]
retain_word_objects = 1000
pool.inactive_after = 1800
database.flush_after = 900
database.write_ahead_log = true
[store.fst]
pool.inactive_after = 300
graph.consolidate_after = 180
graph.max_size = 2048
graph.max_words = 250000
"#;
    let config: Config = config::Config::builder()
        .add_source(config::File::from_str(settings, config::FileFormat::Toml))
        .set_override("store.kv.path", root.join("kv").display().to_string())
        .unwrap()
        .set_override("store.fst.path", root.join("fst").display().to_string())
        .unwrap()
        .build()
        .unwrap()
        .try_deserialize()
        .unwrap();
    config.validate();
    let config = Arc::new(config);
    let kv = KvStorePool::new(Arc::clone(&config.store.kv));
    let fst = FstStorePool::new(Arc::clone(&config.store.fst), Default::default());
    let preprocessor = Preprocessor::new(
        config.tokenization,
        config.normalization,
        config.stopwords.clone(),
        false,
        false,
    );
    let executor = Executor::new(config, kv, fst, Arc::default());
    let (collection, bucket, object) = StoreItemBuilder::from_depth_3("passages", "b00", "0010").unwrap();
    let tokens = preprocessor.preprocess("index comparison", None);
    executor.push(collection, bucket, object, tokens, false).unwrap();
    let hits = executor.search(collection, bucket, preprocessor.preprocess("comparison", None), 10, 0);
    assert_eq!(hits.unwrap(), vec![String::from("0010")]);
    executor.flusho(collection, bucket, object).unwrap();
    let hits = executor.search(collection, bucket, preprocessor.preprocess("comparison", None), 10, 0);
    assert!(hits.unwrap().is_empty());
    println!("In-process Rust insert, search and deletion passed");
}
