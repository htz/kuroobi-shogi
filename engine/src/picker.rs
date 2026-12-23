//! Yields moves one at a time, most promising first.
//! Not in check: TT move -> good captures -> quiets (best first) -> bad captures -> quiets with poor statistics.
//! In check: TT move -> evasions
use crate::bb::*;
use crate::history::{ContRows, History, LOW_PLY};
use crate::movegen::*;
use crate::pos::Pos;
use crate::search::Search;
use crate::types::*;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    TtMove,
    MakeCaptures,
    GoodCaptures,
    MakeQuiets,
    Quiets,
    /// Bad captures, then the remaining quiets
    BadMoves,
    EvasionTtMove,
    MakeEvasions,
    Evasions,
    Done,
}

pub struct Picker {
    stage: Stage,
    tt_move: Move,
    ply: usize,
    depth: i32,
    /// Start of the range of moves used by this node
    pub start: usize,
    cur: usize,
    end: usize,
    bad_cur: usize,
    bad_end: usize,
    quiets: usize,
    /// No more quiets after this
    pub skip_quiets: bool,
}

/// Quiets scoring below this are deferred until after bad captures
const BAD_QUIET: i32 = -14000;

impl Search {
    pub(crate) fn picker(&self, tt_move: Move, ply: usize, depth: i32) -> Picker {
        let n = self.moves.len();
        let stage = if self.pos.in_check() { Stage::EvasionTtMove } else { Stage::TtMove };
        Picker { stage, tt_move, ply, depth, start: n, cur: n, end: n, bad_cur: n, bad_end: n, quiets: n, skip_quiets: false }
    }

    /// Move the highest-scoring move in [cur, end) to cur
    pub(crate) fn select_best(&mut self, cur: usize, end: usize) {
        let best = (cur + 1..end).fold(cur, |b, j| if self.moves[j].key() > self.moves[b].key() { j } else { b });
        self.moves.swap(cur, best);
    }

    pub(crate) fn next_move(&mut self, p: &mut Picker) -> Option<Move> {
        loop {
            match p.stage {
                Stage::TtMove | Stage::EvasionTtMove => {
                    p.stage = if p.stage == Stage::TtMove { Stage::MakeCaptures } else { Stage::MakeEvasions };
                    if !p.tt_move.is_none() {
                        return Some(p.tt_move);
                    }
                }
                Stage::MakeCaptures => {
                    generate(&self.pos, Gen::Captures, false, &mut self.moves);
                    self.score_captures(p.start, p.ply);
                    p.end = self.moves.len();
                    p.stage = Stage::GoodCaptures;
                }
                Stage::GoodCaptures => {
                    if p.cur == p.end {
                        p.stage = Stage::MakeQuiets;
                        continue;
                    }
                    self.select_best(p.cur, p.end);
                    let sm = self.moves[p.cur];
                    p.cur += 1;
                    if sm.mv == p.tt_move {
                        continue;
                    }
                    if self.pos.see_ge(sm.mv, -sm.score / 18) {
                        return Some(sm.mv);
                    }
                    // Bad captures are packed into slots of already yielded moves and yielded later
                    self.moves[p.bad_end] = sm;
                    p.bad_end += 1;
                }
                Stage::MakeQuiets => {
                    p.stage = Stage::Quiets;
                    p.quiets = self.moves.len();
                    if !p.skip_quiets {
                        generate(&self.pos, Gen::Quiets, false, &mut self.moves);
                        self.score_quiets(p.quiets, p.ply);
                        partial_sort(&mut self.moves.0[p.quiets..], -3560 * p.depth);
                    }
                    p.cur = p.quiets;
                    p.end = self.moves.len();
                }
                Stage::Quiets => {
                    // Yield in descending score order; from the first move scoring at or below BAD_QUIET on, defer the rest until after bad captures
                    if p.cur < p.end && !p.skip_quiets && self.moves[p.cur].score > BAD_QUIET {
                        let m = self.moves[p.cur].mv;
                        p.cur += 1;
                        if m != p.tt_move {
                            return Some(m);
                        }
                    } else {
                        p.stage = Stage::BadMoves;
                    }
                }
                Stage::BadMoves => {
                    if p.bad_cur < p.bad_end {
                        p.bad_cur += 1;
                        return Some(self.moves[p.bad_cur - 1].mv);
                    }
                    if p.skip_quiets || p.cur >= p.end {
                        p.stage = Stage::Done;
                        continue;
                    }
                    let m = self.moves[p.cur].mv;
                    p.cur += 1;
                    if m != p.tt_move {
                        return Some(m);
                    }
                }
                Stage::MakeEvasions => {
                    generate(&self.pos, Gen::Evasions, false, &mut self.moves);
                    self.score_evasions(p.start);
                    p.end = self.moves.len();
                    p.stage = Stage::Evasions;
                }
                Stage::Evasions => {
                    if p.cur == p.end {
                        p.stage = Stage::Done;
                        continue;
                    }
                    self.select_best(p.cur, p.end);
                    let m = self.moves[p.cur].mv;
                    p.cur += 1;
                    if m != p.tt_move {
                        return Some(m);
                    }
                }
                Stage::Done => return None,
            }
        }
    }

    /// Captures: capture history + value of the captured piece
    pub(crate) fn score_captures(&mut self, from: usize, ply: usize) {
        if from == self.moves.len() {
            return;
        }
        let threats = self.threats(ply);
        let us = self.pos.side;
        for i in from..self.moves.len() {
            let m = self.moves[i].mv;
            self.moves[i].score = self.hist.capture(us, m, threats.has(m.to())) + 7 * VALUE[m.captured()];
        }
    }

    /// Evasions: captures first (captured piece value, cheapness of the capturer), the rest by main history
    fn score_evasions(&mut self, from: usize) {
        let us = self.pos.side;
        for i in from..self.moves.len() {
            let m = self.moves[i].mv;
            self.moves[i].score = if m.is_capture() { 1_000_000 + SEE_VALUE[m.captured()] * 16 - SEE_VALUE[m.piece()] / 8 } else { self.hist.main(us, m) };
        }
    }

    /// Quiets: statistics (main, pawn structure, continuation, near-root) plus bonuses for checking moves
    /// and penalties/bonuses for moving out of or into squares attacked by cheaper pieces
    fn score_quiets(&mut self, from: usize, ply: usize) {
        let pos = &self.pos;
        let us = pos.side;
        let them = 1 - us;
        let rows = ContRows::new(&self.prev(ply));
        let pawn_row = History::pawn_row(pos);
        let occ = pos.occupied();
        let tk = pos.king[them];
        let lesser = cheaper_attacks(pos, them, occ);
        // Per piece type, squares where moving (or dropping) gives direct check to the opponent king
        let mut checking = [BB::ZERO; 15];
        let (diag, orth, gold) = (bishop_attacks(tk, occ), rook_attacks(tk, occ), GOLD[them][tk]);
        checking[P] = PAWN[them][tk];
        checking[L] = lance_attacks(them, tk, occ);
        checking[N] = KNIGHT[them][tk];
        checking[S] = SILVER[them][tk];
        checking[B] = diag;
        checking[R] = orth;
        for t in [G, PRO_P, PRO_L, PRO_N, PRO_S] {
            checking[t] = gold;
        }
        checking[HORSE] = diag | KING[tk];
        checking[DRAGON] = orth | KING[tk];
        for i in from..self.moves.len() {
            let m = self.moves[i].mv;
            let t = m.piece_after();
            let h = &self.hist;
            let mut v = 2 * h.main(us, m) + 2 * h.pawn(pawn_row, us, m) + h.cont_sum(&rows, m);
            if checking[t].has(m.to()) && pos.see_ge(m, -75) {
                v += 16384;
            }
            let escapes = !m.is_drop() && lesser[CLASS[m.piece()]].has(m.from());
            let enters = lesser[CLASS[t]].has(m.to());
            v += VALUE[t] * 20 * (escapes as i32 - enters as i32);
            if ply < LOW_PLY {
                v += 8 * h.low_ply(ply, us, m) / (1 + ply as i32);
            }
            self.moves[i].score = v;
        }
    }
}

/// Gather moves scoring at least limit to the front in original order, then sort that range by descending score (stable)
fn partial_sort(v: &mut [SMove], limit: i32) {
    let mut n = 0;
    for i in 0..v.len() {
        if v[i].score >= limit {
            v.swap(i, n);
            n += 1;
        }
    }
    v[..n].sort_by(|a, b| b.score.cmp(&a.score));
}

/// Piece class (order of Pos::attacks_by_class)
const CLASS: [usize; 15] = [0, 0, 1, 2, 3, 4, 5, 7, 0, 4, 4, 4, 4, 6, 8];

/// [class] -> squares attacked by color c's pieces (king excluded) cheaper than that class
fn cheaper_attacks(pos: &Pos, c: usize, occ: BB) -> [BB; 9] {
    let by_class = pos.attacks_by_class(c, occ);
    let mut lesser = [BB::ZERO; 9];
    for k in 1..9 {
        lesser[k] = lesser[k - 1] | by_class[k - 1];
    }
    lesser
}
