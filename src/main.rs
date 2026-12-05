mod cache_policy_enforcer;
mod eviction;
mod protocol_primitives;
mod request_handler;
mod simulator;
mod stateful_replay;
mod snapshot_policy;
mod tcg;
mod tvcache;
mod types;
mod utils;

use std::sync::Arc;
use std::{env, fs::File, io, io::BufReader, path::PathBuf};

use eviction::EvictionPolicyConfig;
use request_handler::RequestHandler;
use tokio::{net::TcpListener, sync::Mutex};
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use tvcache::TVCache;
use types::CacheSharedObject;

#[tokio::main]
async fn main() -> io::Result<()> {
    let (eviction_policy_config, simulation) = parse_args()?;
    let cache_shared_object: CacheSharedObject = Arc::new(Mutex::new(TVCache::new()));
    let request_handler = Arc::new(RequestHandler::new(
        cache_shared_object.clone(),
        eviction_policy_config.clone(),
    ));
    if let Some(simulation) = simulation {
        let json = match simulation {
            Simulation::Serial(path) => {
                let input = BufReader::new(File::open(path)?);
                let summary = simulator::replay(
                    input, &request_handler, &cache_shared_object, &eviction_policy_config,
                ).await?;
                serde_json::to_string_pretty(&summary)?
            }
            Simulation::Stateful(path) => {
                let input = BufReader::new(File::open(path)?);
                let summary = stateful_replay::replay(
                    input, &request_handler, &cache_shared_object, &eviction_policy_config,
                ).await?;
                serde_json::to_string_pretty(&summary)?
            }
        };
        println!("{json}");
        return Ok(());
    }

    init_tracing();

    let listener = TcpListener::bind("0.0.0.0:7878").await?;
    tokio::spawn(async move {
        cache_policy_enforcer::run_eviction_loop(cache_shared_object, eviction_policy_config).await;
    });

    info!("listening on 127.0.0.1:7878 with tokio");

    loop {
        match listener.accept().await {
            Ok((tcp_stream, _ /*this is socket attress but I am nto usin this */)) => {
                tcp_stream.set_nodelay(true)?;
                let request_handler = Arc::clone(&request_handler);
                tokio::spawn(async move {
                    request_handler.handle_stream(tcp_stream).await;
                });
            }
            Err(error) => {
                error!(%error, "failed to accept connection");
            }
        }
    }
}

fn init_tracing() {
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    tracing_subscriber::fmt().with_env_filter(env_filter).init();
}

enum Simulation {
    Serial(PathBuf),
    Stateful(PathBuf),
}

fn parse_args() -> io::Result<(EvictionPolicyConfig, Option<Simulation>)> {
    let mut config = EvictionPolicyConfig::default();
    let mut simulation = None;
    for arg in env::args().skip(1) {
        if let Some(value) = arg.strip_prefix("--eviction-policy=") {
            config.policy_name = value.parse().map_err(invalid_arg)?;
        } else if let Some(value) = arg.strip_prefix("--high-watermark-bytes=") {
            config.high_watermark_bytes = value.parse().map_err(invalid_arg)?;
        } else if let Some(value) = arg.strip_prefix("--high-watermark-mb=") {
            config.high_watermark_bytes =
                u64::from(value.parse::<u32>().map_err(invalid_arg)?) * 1024 * 1024;
        } else if let Some(value) = arg.strip_prefix("--low-watermark-mb=") {
            config.low_watermark_bytes =
                u64::from(value.parse::<u32>().map_err(invalid_arg)?) * 1024 * 1024;
        } else if let Some(value) = arg.strip_prefix("--recent-request-window=") {
            config.recent_request_window = value.parse().map_err(invalid_arg)?;
        } else if let Some(value) = arg.strip_prefix("--simulate=") {
            simulation = Some(Simulation::Serial(PathBuf::from(value)));
        } else if let Some(value) = arg.strip_prefix("--simulate-stateful=") {
            simulation = Some(Simulation::Stateful(PathBuf::from(value)));
        } else if arg == "--help" || arg == "-h" {
            println!("Usage: tvcache [--eviction-policy=ttl_and_watermark|lru|lfu|cost_aware|none] [--high-watermark-mb=N | --high-watermark-bytes=N] [--low-watermark-mb=N] [--recent-request-window=N] [--simulate=FILE.jsonl | --simulate-stateful=FILE.json]");
            std::process::exit(0);
        } else {
            return Err(invalid_arg(format!("unknown argument {arg:?}. See --help")));
        }
    }
    Ok((config, simulation))
}

fn invalid_arg(error: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, error.to_string())
}
