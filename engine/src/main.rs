//! USI entry point
use kuroobi::pos::Pos;
use kuroobi::search::Search;
use std::hash::BuildHasher;
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

/// Fraction of the per-move time to use (the rest is margin for I/O)
const MOVE_TIME_SHARE: f64 = 0.97;
/// Random seed for fixed-depth commands (identical behavior gives identical node counts)
const FIXED_SEED: u64 = 12345;
const BENCH_LINE: &str = "2g2f 7a6b 2f2e 3a3b 2e2d 2c2d 2h2d P*2c 2d2h 6a5b 6i7h 4a4b 3i4h 1c1d 3g3f 3c3d 7g7f 2b8h+ 7i8h 2a1c B*2b B*4d 2b4d+ 4c4d B*2b B*3c 2b3c+ 4b3c B*2b 3d3e 3f3e 1a1b 2b3c+ 3b3c P*2e 5b4b 5i6h B*4c 2e2d 2c2d G*2c B*5e 4g4f 4c2a";

/// "startpos [moves ...]" or "sfen <board> <side> <hand> <ply> [moves ...]"
fn parse_position(words: &[&str]) -> Option<Pos> {
    let (mut p, rest) = match words.first()? {
        &"startpos" => (Pos::start(), &words[1..]),
        &"sfen" if words.len() >= 4 => (Pos::from_sfen(words[1], words[2], words[3])?, &words[4.min(words.len())..]),
        _ => return None,
    };
    let moves = rest.iter().position(|&w| w == "moves").map_or(&[][..], |i| &rest[i + 1..]);
    for usi in moves {
        let m = p.parse_usi(usi)?;
        p.do_move(m);
    }
    // Game moves are never undone, so keep evaluation intermediates for the current position only
    p.nnue.keep_last();
    Some(p)
}

fn searcher(pos: Pos, seed: u64, max_depth: Option<i32>) -> Search {
    let mut s = Search::new(pos);
    s.seed = seed;
    if let Some(d) = max_depth {
        s.max_depth = d;
        s.silent = true;
    }
    s
}

fn main() {
    kuroobi::nnue::init();
    let seed = std::collections::hash_map::RandomState::new().hash_one(0x5EED_u64);
    let mut search = searcher(Pos::start(), seed, None);
    // Time the position command arrived. The move's clock starts here
    let mut turn_start = Instant::now();
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first().copied() {
            Some("usi") => println!("id name kuroobi-shogi\nid author claude\nusiok"),
            Some("isready") => println!("readyok"),
            Some("usinewgame") => search = searcher(Pos::start(), seed, None),
            Some("position") => {
                turn_start = Instant::now();
                if let Some(p) = parse_position(&words[1..]) {
                    search.pos = p;
                }
            }
            Some("go") => {
                let byoyomi = words.iter().position(|&w| w == "byoyomi").and_then(|i| words.get(i + 1)).and_then(|w| w.parse::<u64>().ok()).unwrap_or(100);
                let budget = Duration::from_secs_f64(byoyomi.max(10) as f64 / 1000.0 * MOVE_TIME_SHARE).saturating_sub(turn_start.elapsed());
                if search.pos.can_declare_win() {
                    println!("bestmove win");
                } else if let Some(m) = kuroobi::book::probe(&search.pos, seed) {
                    println!("info string book\nbestmove {}", m.usi());
                } else {
                    match search.best_move(budget) {
                        Some(m) => println!("bestmove {}", m.usi()),
                        None => println!("bestmove resign"),
                    }
                }
            }
            // For benchmarking
            Some("bench") => {
                // Search 5 fixed positions for 500ms each (or to a fixed depth with `bench <depth>`)
                let fixed: Option<i32> = words.get(1).and_then(|w| w.parse().ok());
                let line: Vec<&str> = BENCH_LINE.split(' ').collect();
                let t0 = Instant::now();
                let mut total = 0;
                for n in [0, 10, 20, 30, 40] {
                    let mut args = vec!["startpos", "moves"];
                    args.extend_from_slice(&line[..n]);
                    let mut s = searcher(parse_position(&args).unwrap(), if fixed.is_some() { FIXED_SEED } else { seed }, fixed);
                    s.silent = true;
                    s.best_move(if fixed.is_some() { Duration::from_secs(600) } else { Duration::from_millis(500) });
                    total += s.nodes;
                }
                let ms = t0.elapsed().as_millis().max(1);
                println!("bench nodes {total} ms {ms} nps {}", total as u128 * 1000 / ms);
            }
            Some("quit") => break,
            _ => {}
        }
        let _ = io::stdout().flush();
    }
}
