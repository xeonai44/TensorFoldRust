//! Renders a `tools/template_parity.py` corpus and writes every result.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: parity <corpus.json> <results.json>");
        return Err("invalid arguments".into());
    }
    tensorfold_core::template::parity::run_files(&args[1], &args[2])
}
