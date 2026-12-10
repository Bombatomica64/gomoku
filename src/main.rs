use gomoku::board::Rules;
use gomoku::cli;

#[cfg(feature = "gui")]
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
    if args.iter().any(|a| a == "--evalbench") {
        cli::evalbench(arg_val(&args, "--time", 2000), &arg_val(&args, "--p", String::new()));
    } else if args.iter().any(|a| a == "--bench") {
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
    } else if args.iter().any(|a| a == "--gendata") {
        gomoku::tune::gendata(
            arg_val(&args, "--games", 100),
            arg_val(&args, "--time", 50),
            arg_val(&args, "--jobs", 6),
            arg_val(&args, "--seed", 1),
            &arg_val(&args, "--p", String::new()),
            &arg_val(&args, "--out", "games.txt".to_string()),
        );
    } else if args.iter().any(|a| a == "--tfcheck") {
        // Compare the Rust transformer with PyTorch: --net tf.bin --data samples.bin
        let path = arg_val(&args, "--net", "tf.bin".to_string());
        let net = std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| gomoku::tf::Tf::parse(&b));
        match net {
            Ok(net) => {
                let ok = gomoku::tf::check(&net, &arg_val(&args, "--data", String::new()), &format!("{path}.ref"));
                std::process::exit(if ok { 0 } else { 1 });
            }
            Err(e) => {
                eprintln!("{path}: {e}");
                std::process::exit(2);
            }
        }
    } else if args.iter().any(|a| a == "--dumptf2") {
        let data: Vec<String> =
            arg_val(&args, "--data", "games.txt".to_string()).split(',').map(str::to_string).collect();
        gomoku::tune::dump_tf2(&data, &arg_val(&args, "--out", "tf2.bin".to_string()));
    } else if args.iter().any(|a| a == "--dumpnn") {
        let data: Vec<String> =
            arg_val(&args, "--data", "games.txt".to_string()).split(',').map(str::to_string).collect();
        let policy = args.iter().any(|a| a == "--policy");
        let filter_blunders = args.iter().any(|a| a == "--filter-blunders");
        gomoku::tune::dump_nn(&data, &arg_val(&args, "--out", "samples.bin".to_string()), policy, filter_blunders);
    } else if args.iter().any(|a| a == "--tune") {
        let data: Vec<String> =
            arg_val(&args, "--data", "games.txt".to_string()).split(',').map(str::to_string).collect();
        gomoku::tune::tune(
            &data,
            &arg_val(&args, "--p", String::new()),
            arg_val(&args, "--iters", 2000),
            &arg_val(&args, "--out", "tuned.txt".to_string()),
        );
    } else if args.iter().any(|a| a == "--pbrain") {
        cli::pbrain(rules);
    } else {
        #[cfg(feature = "gui")]
        {
            // GPUI panics when no display server is reachable: report it instead of a backtrace hint.
            if std::panic::catch_unwind(gui::run).is_err() {
                eprintln!("Gomoku: the graphical interface could not start (is a display available?)");
                std::process::exit(1);
            }
        }
        #[cfg(not(feature = "gui"))]
        {
            eprintln!("Gomoku: built without the `gui` feature; pass a CLI flag such as --arena or --dumptf2");
            std::process::exit(1);
        }
    }
}
