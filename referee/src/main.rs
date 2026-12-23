// Referee that plays two native USI engines against each other
// Usage: referee <engineA> <engineB> <games> <byoyomi_ms>
// Engines are restarted for every game (as in the arena), and colors alternate
#[path = "rules.rs"]
mod rules;

use rules::*;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

struct Eng {
    child: Child,
    inp: ChildStdin,
    out: BufReader<ChildStdout>,
}

impl Eng {
    fn start(path: &str) -> Eng {
        let mut child = Command::new(path).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("failed to start engine");
        let inp = child.stdin.take().unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        let mut e = Eng { child, inp, out };
        e.send("usi");
        e.wait_for("usiok");
        e.send("isready");
        e.wait_for("readyok");
        e
    }
    fn send(&mut self, s: &str) {
        let _ = writeln!(self.inp, "{s}");
        let _ = self.inp.flush();
    }
    fn wait_for(&mut self, prefix: &str) -> String {
        let mut line = String::new();
        loop {
            line.clear();
            if self.out.read_line(&mut line).unwrap_or(0) == 0 {
                return String::new();
            }
            if line.starts_with(prefix) {
                return line.trim().to_string();
            }
        }
    }
}

impl Drop for Eng {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 1 = black wins, -1 = white wins, 0 = draw
fn play_game(black: &str, white: &str, byoyomi: u64, max_ms: &mut [u128; 2], moves: &mut Vec<String>) -> (i32, String, usize) {
    let mut engines = [Eng::start(black), Eng::start(white)];
    let mut p = Pos::start();
    let mut seen = vec![p.key];
    loop {
        let side = if p.black { 0 } else { 1 };
        let sign = if p.black { 1 } else { -1 };
        if moves.len() >= 256 {
            return (0, "256 plies".into(), moves.len());
        }
        let e = &mut engines[side];
        let pos_cmd = if moves.is_empty() { "position startpos".to_string() } else { format!("position startpos moves {}", moves.join(" ")) };
        e.send(&pos_cmd);
        let t0 = Instant::now();
        e.send(&format!("go btime 0 wtime 0 byoyomi {byoyomi}"));
        let line = e.wait_for("bestmove");
        let el = t0.elapsed().as_millis();
        max_ms[side] = max_ms[side].max(el);
        let mv = line.split_whitespace().nth(1).unwrap_or("").to_string();
        if mv == "win" {
            // Entering-king declaration (27-point rule): king in the enemy camp, not in check, at least 10 other pieces in the enemy camp, and points (major piece 5, minor 1; pieces in the enemy camp + pieces in hand) at least 28 for black / 27 for white
            let ksq = p.king[side] as usize;
            let in_zone = |sq: usize| if p.black { sq / 9 < 3 } else { sq / 9 > 5 };
            let (mut n, mut pts) = (0, 0);
            for sq in 0..81 {
                let x = p.b[sq];
                if x != 0 && x.signum() as i32 == sign && sq != ksq && in_zone(sq) {
                    n += 1;
                    let t = x.abs();
                    pts += if t == B || t == R || t == HORSE || t == DRAGON { 5 } else { 1 };
                }
            }
            for t in 1..8 {
                pts += p.hand[side][t] as i32 * if t as i8 == B || t as i8 == R { 5 } else { 1 };
            }
            let ok = in_zone(ksq) && !p.in_check() && n >= 10 && pts >= if p.black { 28 } else { 27 };
            return if ok { (sign, format!("entering-king declaration {pts} pts"), moves.len()) } else { (-sign, format!("illegal declaration {n} pieces {pts} pts"), moves.len()) };
        }
        if mv == "resign" || mv.is_empty() {
            let why = if p.has_legal_move() { "resign" } else { "checkmate" };
            return (-sign, why.into(), moves.len());
        }
        let Some(m) = p.parse_usi(&mv) else { return (-sign, format!("illegal move {mv}"), moves.len()) };
        let Some(next) = p.play(m) else { return (-sign, format!("illegal {mv}"), moves.len()) };
        p = next;
        moves.push(mv);
        seen.push(p.key);
        if seen.iter().filter(|&&k| k == p.key).count() >= 4 {
            return (0, "repetition".into(), moves.len());
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (ea, eb) = (&a[1], &a[2]);
    let games: usize = a[3].parse().unwrap();
    let byoyomi: u64 = a[4].parse().unwrap();
    let (mut wa, mut wb, mut d) = (0, 0, 0);
    let mut max_ms = [0u128; 2];
    for g in 0..games {
        let a_black = g % 2 == 0;
        let (bl, wh) = if a_black { (ea, eb) } else { (eb, ea) };
        let mut mm = [0u128; 2];
        let mut kifu = Vec::new();
        let (r, why, n) = play_game(bl, wh, byoyomi, &mut mm, &mut kifu);
        // With REFEREE_KIFU set, also print the game record
        if std::env::var_os("REFEREE_KIFU").is_some() {
            println!("kifu {}", kifu.join(" "));
        }
        let a_res = if a_black { r } else { -r };
        match a_res {
            1 => wa += 1,
            -1 => wb += 1,
            _ => d += 1,
        }
        let ia = if a_black { 0 } else { 1 };
        max_ms[0] = max_ms[0].max(mm[ia]);
        max_ms[1] = max_ms[1].max(mm[1 - ia]);
        println!("Game {} A={} result={} ({}, {} plies)", g + 1, if a_black { "black" } else { "white" },
            match a_res { 1 => "A wins", -1 => "B wins", _ => "draw" }, why, n);
    }
    println!("Total: A {wa} wins / B {wb} wins / draws {d}  (max time per move A {}ms, B {}ms)", max_ms[0], max_ms[1]);
}
