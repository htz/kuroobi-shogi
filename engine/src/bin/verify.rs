// Checks the board, move generation, do/undo, keys, and check detection against an independent rules implementation (referee).
// Usage: verify [games] [perft depth]
#[path = "../../../referee/src/rules.rs"]
mod rules;

use kuroobi::bb::*;
use kuroobi::movegen::*;
use kuroobi::pos::Pos;
use kuroobi::types::*;
use std::collections::BTreeSet;
use std::time::Instant;

fn perft(p: &mut Pos, depth: u32) -> u64 {
    let list = p.legal_moves(true);
    if depth == 1 {
        return list.len() as u64;
    }
    let mut n = 0;
    for sm in list {
        p.do_move(sm.mv);
        n += perft(p, depth - 1);
        p.undo_move();
    }
    n
}

fn from_rules(r: &rules::Pos) -> Pos {
    let mut b = [0u8; 81];
    for i in 0..81 {
        let v = r.b[i];
        if v != 0 {
            b[sq_of(i % 9, i / 9)] = (v.unsigned_abs() as usize | ((v < 0) as usize) << 4) as u8;
        }
    }
    Pos::from_board(&b, &r.hand, (!r.black) as usize).unwrap()
}

fn usis(v: &[SMove]) -> BTreeSet<String> {
    v.iter().map(|s| s.mv.usi()).collect()
}

fn gen(p: &Pos, kind: Gen, full: bool) -> Vec<SMove> {
    let mut v = Vec::new();
    generate(p, kind, full, &mut v);
    v
}

fn check_position(p: &mut Pos, r: &rules::Pos, rng: &mut impl FnMut() -> u64) {
    let fresh = from_rules(r);
    assert_eq!(p.board, fresh.board, "board mismatch");
    assert_eq!(p.key, p.compute_key(), "incremental key update mismatch");
    assert_eq!(p.part_keys, fresh.part_keys, "board key mismatch");
    assert_eq!(p.in_check(), r.in_check(), "check detection mismatch");
    assert_eq!(p.checkers, p.attackers(p.king[p.side], 1 - p.side, p.occupied()), "checkers mismatch");

    let legal = p.legal_moves(true);
    let expect: BTreeSet<String> = r.legal_moves().iter().map(|m| m.usi()).collect();
    assert_eq!(usis(&legal), expect, "legal moves mismatch");
    assert_eq!(legal.len(), usis(&legal).len(), "generated the same move twice");

    let short = p.legal_moves(false);
    let skipped: BTreeSet<String> = usis(&legal).difference(&usis(&short)).cloned().collect();
    for m in legal.iter().map(|s| s.mv).filter(|m| skipped.contains(&m.usi())) {
        assert!(!m.is_promotion() && matches!(m.piece(), P | L | B | R), "omitted a non-promotion that must be kept: {}", m.usi());
    }
    if p.in_check() {
        assert_eq!(usis(&gen(p, Gen::Evasions, true)), expect);
    } else {
        let caps = gen(p, Gen::Captures, true);
        assert!(caps.iter().all(|s| s.mv.is_capture()));
        let mut all = usis(&caps);
        all.extend(usis(&gen(p, Gen::Quiets, true)));
        assert_eq!(all, expect, "captures + non-captures differ from legal moves");
        let qp = gen(p, Gen::CapturesAndPawnPromotions, false);
        for s in &qp {
            assert!(s.mv.is_capture() || (s.mv.piece() == P && s.mv.is_promotion()));
        }
        let checks = usis(&gen(p, Gen::QuietChecks, false));
        assert!(checks.is_subset(&usis(&short)), "check candidates contain an illegal move");
        for s in &short {
            if !s.mv.is_capture() && p.gives_check(s.mv) {
                assert!(checks.contains(&s.mv.usi()), "check candidates are missing {}", s.mv.usi());
            }
        }
        let found = kuroobi::mate::mate1(p);
        if let Some(m) = found {
            assert!(expect.contains(&m.usi()));
            let n = r.play(r.parse_usi(&m.usi()).unwrap()).unwrap();
            assert!(n.in_check() && !n.has_legal_move(), "not a mate in one: {}", m.usi());
        } else {
            // Make sure no mating check onto a square adjacent to the enemy king was missed
            let near = KING[p.king[1 - p.side]];
            for s in &short {
                let m = s.mv;
                let occ = if m.is_drop() { p.occupied() | bit(m.to()) } else { (p.occupied() ^ bit(m.from())) | bit(m.to()) };
                let direct = Pos::checks_from(m.piece_after(), p.side, m.to(), p.king[1 - p.side], occ);
                if near.has(m.to()) && direct && m.piece() != K {
                    p.do_move(m);
                    let mated = p.legal_moves(true).is_empty();
                    p.undo_move();
                    assert!(!mated, "missed mate in one {}", m.usi());
                }
            }
        }
    }

    for s in &legal {
        let m = s.mv;
        assert_eq!(p.validate(m.m16()), Some(m), "validate rejected legal move {}", m.usi());
        let key = p.key;
        let after = p.key_after(m);
        let check = p.gives_check(m);
        p.do_move(m);
        assert_eq!(p.key, after, "key_after mismatch: {}", m.usi());
        assert_eq!(p.in_check(), check, "gives_check mismatch: {}", m.usi());
        p.undo_move();
        assert_eq!(p.key, key);
    }
    for _ in 0..64 {
        let m16 = (rng() & 0x7FFF) as u16;
        if let Some(m) = p.validate(m16) {
            assert!(expect.contains(&m.usi()), "validate accepted illegal move {}", m.usi());
        }
    }
    let _ = kuroobi::eval::evaluate(p);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let games: u64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(300);
    let pdepth: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut rng = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let t = Instant::now();
    let mut positions = 0u64;
    for _ in 0..games {
        let mut r = rules::Pos::start();
        let mut p = Pos::start();
        for _ in 0..300 {
            check_position(&mut p, &r, &mut rng);
            positions += 1;
            let legal = p.legal_moves(true);
            if legal.is_empty() {
                break;
            }
            // Favor captures so positions with many pieces in hand also occur
            let caps: Vec<&SMove> = legal.iter().filter(|s| s.mv.is_capture() || s.mv.is_drop()).collect();
            let m = if !caps.is_empty() && rng() % 3 == 0 { caps[rng() as usize % caps.len()].mv } else { legal[rng() as usize % legal.len()].mv };
            r = r.play(r.parse_usi(&m.usi()).unwrap()).unwrap();
            p.do_move(m);
            if rng() % 8 == 0 {
                p.nnue.keep_last();
            }
        }
    }
    println!("{games} games {positions} positions match ({:.1}s)", t.elapsed().as_secs_f64());
    let mut p = Pos::start();
    for d in 1..=pdepth {
        let t = Instant::now();
        println!("perft {d} = {} ({:.1}s)", perft(&mut p, d), t.elapsed().as_secs_f64());
    }
}
