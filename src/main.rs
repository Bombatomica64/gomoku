use gomoku::board::Rules;
use gomoku::cli;

mod gui;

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
        cli::bench(arg_val(&args, "--time", 450), &arg_val(&args, "--p", String::new()));
    } else if args.iter().any(|a| a == "--selfplay") {
        cli::selfplay(
            arg_val(&args, "--games", 2),
            arg_val(&args, "--time", 450),
            rules,
            args.iter().any(|a| a == "-v"),
        );
    } else if args.iter().any(|a| a == "--arena") {
        cli::arena(
            &arg_val(&args, "--a", String::new()),
            &arg_val(&args, "--b", String::new()),
            arg_val(&args, "--pairs", 10),
            arg_val(&args, "--time", 300),
            arg_val(&args, "--jobs", 6),
            rules,
            arg_val(&args, "--seed", 1),
        );
    } else if args.iter().any(|a| a == "--pbrain") {
        cli::pbrain(rules);
    } else {
        // GPUI panics when no display server is reachable: report it instead of a backtrace hint.
        if std::panic::catch_unwind(gui::run).is_err() {
            eprintln!("Gomoku: the graphical interface could not start (is a display available?)");
            std::process::exit(1);
        }
    }
}
