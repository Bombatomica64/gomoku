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
            &arg_val(&args, "--book", String::new()),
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
    } else if args.iter().any(|a| a == "--dumppol") {
        let data: Vec<String> =
            arg_val(&args, "--data", "games.txt".to_string()).split(',').map(str::to_string).collect();
        gomoku::tune::dump_pol(&data, &arg_val(&args, "--out", "pol.bin".to_string()));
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
    } else if args.iter().any(|a| a == "--makebook") {
        // Random openings, or with --from games.txt[,...] midgame positions
        // at plies --plies LO-HI (default 12-24), optionally only those where
        // both sides have captured at least --min-caps pairs.
        let candidates = arg_val(&args, "--candidates", 1000);
        let seed = arg_val(&args, "--seed", 1);
        let from = arg_val(&args, "--from", String::new());
        let (ops, what) = if from.is_empty() {
            (gomoku::referee::openings(candidates, rules, seed), format!("random openings (seed {seed})"))
        } else {
            let plies = arg_val(&args, "--plies", "12-24".to_string());
            let (lo, hi) = plies.split_once('-').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).unwrap_or((12, 24));
            let min_caps = arg_val(&args, "--min-caps", 0u8);
            let paths: Vec<String> = from.split(',').map(str::to_string).collect();
            (
                gomoku::referee::positions_from_games(&paths, candidates, (lo, hi), min_caps, seed),
                format!("positions at plies {lo}-{hi} of {from} (min captured pairs {min_caps}, seed {seed})"),
            )
        };
        gomoku::referee::make_book(
            arg_val(&args, "--makebook", 200),
            ops,
            rules,
            &what,
            &arg_val(&args, "--p", "nn=1,nodes=500000".to_string()),
            arg_val(&args, "--jobs", 2),
            arg_val(&args, "--band", 300),
        );
    } else if args.iter().any(|a| a == "--openings") {
        gomoku::referee::print_openings(arg_val(&args, "--openings", 50), rules, arg_val(&args, "--seed", 1));
    } else if args.iter().any(|a| a == "--referee") {
        // One game between two pbrain engines: --black "<cmd>" --white "<cmd>"
        // [--black-cwd d] [--white-cwd d] --opening "9,9 10,10 8,9" --time 500 [--forfeit 5000]
        let (b, w) = (arg_val(&args, "--black", String::new()), arg_val(&args, "--white", String::new()));
        let (bc, wc) = (arg_val(&args, "--black-cwd", String::new()), arg_val(&args, "--white-cwd", String::new()));
        let Some(opening) = gomoku::referee::parse_moves(&arg_val(&args, "--opening", String::new())) else {
            eprintln!("--opening: expected \"x,y x,y ...\" with 0 <= x,y < 19");
            std::process::exit(2);
        };
        let time_ms = arg_val(&args, "--time", 500);
        let cfg = gomoku::referee::Config {
            cmds: [&b, &w],
            cwds: [Some(bc.as_str()), Some(wc.as_str())],
            opening,
            time_ms,
            forfeit_ms: arg_val(&args, "--forfeit", time_ms * 10),
            rules,
            allow_four_three: args.iter().any(|a| a == "--allow-four-three"),
        };
        std::process::exit(gomoku::referee::run(&cfg));
    } else if args.iter().any(|a| a == "--pbrain") {
        cli::pbrain(rules, &arg_val(&args, "--p", String::new()));
    } else {
        #[cfg(feature = "gui")]
        {
            // On Linux, GPUI can hang without a display server instead of panicking.
            #[cfg(target_os = "linux")]
            if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
                eprintln!(
                    "Gomoku: no graphical display found (set DISPLAY or WAYLAND_DISPLAY, or pass a CLI flag such as --bench)"
                );
                std::process::exit(1);
            }
            // GPUI panics when a display server is unreachable: report it instead of a backtrace hint.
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
