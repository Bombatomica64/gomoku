use gomoku::board::Rules;
use gomoku::cli;

fn arg_val<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rules = if args.iter().any(|a| a == "--freestyle") { Rules::FREESTYLE } else { Rules::SUBJECT };
    if args.iter().any(|a| a == "--bench") {
        cli::bench(arg_val(&args, "--time", 450));
    } else if args.iter().any(|a| a == "--selfplay") {
        cli::selfplay(
            arg_val(&args, "--games", 2),
            arg_val(&args, "--time", 450),
            rules,
            args.iter().any(|a| a == "-v"),
        );
    } else if args.iter().any(|a| a == "--pbrain") {
        cli::pbrain(rules);
    } else {
        eprintln!("GUI not built yet");
    }
}
