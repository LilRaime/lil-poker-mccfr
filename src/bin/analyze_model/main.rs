/*!
 * Model Analyzer for Texas Hold'em MCCFR Strategy.
 * Analyzes strategy files (`.cbin`, `.bin`, `.json`, and `LP6M0001` 6-max preflop models),
 * displaying street/action distributions, pure vs mixed stats, memory footprint, and lookups.
 */

mod compact;
mod legacy;

use std::fs::File;
use std::path::Path;

use clap::Parser;
use lil_poker_mccfr::{game::config::HoldemAction, sim::resolve_holdem_strategy_path};

#[derive(Parser, Debug)]
#[command(
    name = "analyze_model",
    about = "Analyze MCCFR Strategy Model: infoset counts per street, action distributions, and stats"
)]
struct Args {
    /** Path to strategy file (.cbin, .bin, or .json; auto-detects default model if omitted) */
    strategy: Option<String>,

    /** Optional filter/search pattern for infoset keys (e.g. "P:AA", "F:B54") or preflop hand (e.g. "A5s") */
    #[arg(short, long)]
    pattern: Option<String>,

    /** Maximum number of matching infosets to display when searching */
    #[arg(long, default_value_t = 20)]
    limit: usize,
}

pub(crate) fn action_name(idx: usize) -> &'static str {
    match HoldemAction::from_code(idx as u8) {
        Some(HoldemAction::Fold) => "Fold",
        Some(HoldemAction::CallCheck) => "Check/Call",
        Some(HoldemAction::RaiseMin) => "Raise Min",
        Some(HoldemAction::RaiseThirdPot) => "Raise 50%",
        Some(HoldemAction::RaiseHalfPot) => "Raise 75%",
        Some(HoldemAction::RaisePot) => "Raise Pot",
        Some(HoldemAction::RaiseOverbet) => "Raise OB",
        Some(HoldemAction::AllIn) => "All-In",
        None => "Other",
    }
}

pub(crate) fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.2} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let strategy_path = resolve_holdem_strategy_path(args.strategy.as_deref());
    let path = Path::new(&strategy_path);

    if !path.exists() {
        eprintln!("Error: Strategy file '{strategy_path}' not found!");
        std::process::exit(1);
    }

    let file_size = File::open(path)?.metadata()?.len();

    println!("============================================================");
    println!("        LIL-POKER MCCFR MODEL ANALYZER & INSPECTOR          ");
    println!("============================================================");
    println!("File:         {strategy_path}");
    println!("File Size:    {}", format_bytes(file_size));

    if compact::has_emd_header(path) {
        return compact::analyze_emd_abstraction_model(&strategy_path, args.pattern.as_deref());
    }
    if compact::has_pf6_header(path) {
        return compact::analyze_preflop_6max_model(&strategy_path, args.pattern.as_deref());
    }
    if compact::has_pfhu_header(path) {
        return compact::analyze_preflop_hu_model(&strategy_path, args.pattern.as_deref());
    }
    if compact::has_cbin_header(path) {
        return compact::analyze_compact_model(&strategy_path, args.pattern.as_deref(), file_size);
    }
    legacy::analyze_legacy_model(&strategy_path, args.pattern.as_deref(), args.limit)
}
