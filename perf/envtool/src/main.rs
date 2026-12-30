fn main() {
    let config = contextual_core::Config::from_environment(None).expect("settings");
    let env = contextual_worker::docling_env(&config);
    println!("{}", serde_json::json!({"config": config, "env": env}));
}
