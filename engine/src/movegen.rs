//! Move generation. Only legal moves are produced
use crate::bb::*;
use crate::pos::Pos;
use crate::types::*;

#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub struct SMove {
    pub mv: Move,
    pub score: i32,
}
impl SMove {
    /// Sort key: compares by score, then by move value on ties
    #[inline(always)]
    pub fn key(&self) -> i64 {
        ((self.score as i64) << 32) | self.mv.0 as i64
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Gen {
    /// Captures
    Captures,
    /// Non-captures
    Quiets,
    /// Captures, plus non-capturing pawn promotions
    CapturesAndPawnPromotions,
    /// Check evasions
    Evasions,
    /// Non-captures that may give check (some non-checking moves are included)
    QuietChecks,
}

/// Slightly more than the maximum number of legal moves in a position
pub const MAX_MOVES: usize = 600;

struct Out {
    p: *mut SMove,
    n: usize,
    #[cfg(debug_assertions)]
    cap: usize,
}
impl Out {
    fn new(v: &mut Vec<SMove>) -> Out {
        v.reserve(MAX_MOVES);
        Out {
            p: v.as_mut_ptr(),
            n: v.len(),
            #[cfg(debug_assertions)]
            cap: v.capacity(),
        }
    }
    #[inline(always)]
    fn push(&mut self, mv: Move) {
        #[cfg(debug_assertions)]
        assert!(self.n < self.cap);
        // SAFETY: room for MAX_MOVES moves was reserved in advance
        unsafe { self.p.add(self.n).write(SMove { mv, score: 0 }) };
        self.n += 1;
    }
    fn finish(self, v: &mut Vec<SMove>) {
        // SAFETY: the first n moves have been written
        unsafe { v.set_len(self.n) };
    }
}

#[inline(always)]
fn must_promote(t: usize, rr: usize) -> bool {
    ((t == P || t == L) && rr == 0) || (t == N && rr <= 1)
}
/// Non-promotions (where promotion is possible) that the search does not consider
#[inline(always)]
fn pointless_non_promotion(t: usize, rr: usize) -> bool {
    t == P || t == B || t == R || (t == L && rr == 1)
}

#[inline(always)]
fn push_board_move(out: &mut Out, us: usize, t: usize, from: usize, to: usize, cap: usize, full: bool) {
    let rr = rel_rank(us, to);
    if promotable(t) && (rr < 3 || rel_rank(us, from) < 3) {
        out.push(Move::new(from, to, true, t, cap));
        if !must_promote(t, rr) && (full || !pointless_non_promotion(t, rr)) {
            out.push(Move::new(from, to, false, t, cap));
        }
    } else {
        out.push(Move::new(from, to, false, t, cap));
    }
}

/// Squares where piece t can be dropped (emptiness is not checked)
fn drop_targets(pos: &Pos, t: usize) -> BB {
    let us = pos.side;
    match t {
        P => {
            let mut b = !LAST_RANK[us];
            for s in pos.pieces(us, P).sqs() {
                b &= !FILE_OF[s];
            }
            let head = PAWN[1 - us][pos.king[1 - us]];
            if (b & head).any() && pos.board[head.first()] == 0 && pos.pawn_drop_mates(head.first()) {
                b &= !head;
            }
            b
        }
        L => !LAST_RANK[us],
        N => !LAST_TWO_RANKS[us],
        _ => ALL,
    }
}

pub fn generate(pos: &Pos, kind: Gen, full: bool, v: &mut Vec<SMove>) {
    if kind == Gen::QuietChecks {
        return quiet_checks(pos, v);
    }
    let mut out = Out::new(v);
    let us = pos.side;
    let them = 1 - us;
    let occ = pos.occupied();
    let empty = !occ;
    let enemy = pos.by_color[them];
    let ksq = pos.king[us];
    let (target, pawn_target, king_target, drop_target) = match kind {
        Gen::Captures => (enemy, enemy, enemy, BB::ZERO),
        Gen::Quiets => (empty, empty, empty, empty),
        Gen::CapturesAndPawnPromotions => (enemy, enemy | (empty & PROMOTION_ZONE[us]), enemy, BB::ZERO),
        _ if pos.checkers.several() => (BB::ZERO, BB::ZERO, !pos.by_color[us], BB::ZERO),
        _ => {
            let block = between(pos.checkers.first(), ksq);
            (block | pos.checkers, block | pos.checkers, !pos.by_color[us], block)
        }
    };
    if (target | pawn_target).any() {
        let pinned = pos.pinned(us);
        let ok = |from: usize, to: usize| !pinned.has(from) || Pos::stays_on_line(ksq, from, to);
        let pawns = pos.pieces(us, P);
        for to in (pawns.forward(us) & pawn_target).sqs() {
            let from = if us == 0 { to + 1 } else { to - 1 };
            if ok(from, to) {
                push_board_move(&mut out, us, P, from, to, pos.piece_on(to), full);
            }
        }
        for from in (pos.by_color[us] & !pawns & !bit(ksq)).sqs() {
            let t = pos.piece_on(from);
            for to in (Pos::attacks(t, us, from, occ) & target).sqs() {
                if ok(from, to) {
                    push_board_move(&mut out, us, t, from, to, pos.piece_on(to), full);
                }
            }
        }
    }
    let occ_without_king = occ ^ bit(ksq);
    for to in (KING[ksq] & king_target).sqs() {
        if pos.attackers(to, them, occ_without_king).none() {
            out.push(Move::new(ksq, to, false, K, pos.piece_on(to)));
        }
    }
    if drop_target.any() {
        for t in (P..=R).rev() {
            if pos.hand[us][t] != 0 {
                for to in (drop_target & drop_targets(pos, t)).sqs() {
                    out.push(Move::drop(t, to));
                }
            }
        }
    }
    out.finish(v);
}

fn quiet_checks(pos: &Pos, v: &mut Vec<SMove>) {
    let mut out = Out::new(v);
    let us = pos.side;
    let them = 1 - us;
    let occ = pos.occupied();
    let empty = !occ;
    let ksq = pos.king[us];
    let tk = pos.king[them];
    let pinned = pos.pinned(us);
    let discoverers = pos.discoverers(us);
    // checking[t]: empty squares from which our piece t would attack the enemy king
    let checking: [BB; 15] = core::array::from_fn(|t| if t == 0 || t == K { BB::ZERO } else { Pos::attacks(t, them, tk, occ) & empty });
    for from in (pos.by_color[us] & !bit(ksq)).sqs() {
        let t = pos.piece_on(from);
        let targets = if discoverers.has(from) {
            empty
        } else if promotable(t) {
            empty & (checking[t] | checking[promote(t)])
        } else {
            empty & checking[t]
        };
        for to in (Pos::attacks(t, us, from, occ) & targets).sqs() {
            if !pinned.has(from) || Pos::stays_on_line(ksq, from, to) {
                push_board_move(&mut out, us, t, from, to, 0, false);
            }
        }
    }
    if discoverers.has(ksq) {
        for to in (KING[ksq] & empty).sqs() {
            if !Pos::stays_on_line(tk, ksq, to) && pos.attackers(to, them, occ ^ bit(ksq)).none() {
                out.push(Move::new(ksq, to, false, K, 0));
            }
        }
    }
    for t in (P..=R).rev() {
        if pos.hand[us][t] != 0 {
            for to in (checking[t] & drop_targets(pos, t)).sqs() {
                out.push(Move::drop(t, to));
            }
        }
    }
    out.finish(v);
}

impl Pos {
    /// If a 16-bit move is legal in the current position, returns it as a full move
    pub fn validate(&self, m16: u16) -> Option<Move> {
        let to = (m16 & 127) as usize;
        let from = (m16 >> 7 & 127) as usize;
        let promo = m16 & 1 << 14 != 0;
        if to >= 81 || m16 & 1 << 15 != 0 {
            return None;
        }
        let us = self.side;
        let ksq = self.king[us];
        let checker = (self.checkers.any() && !self.checkers.several()).then(|| self.checkers.first());
        if from >= 81 {
            let t = from - 81;
            let blocks = self.checkers.none() || checker.is_some_and(|c| between(c, ksq).has(to));
            let ok = (P..=R).contains(&t) && !promo && self.hand[us][t] != 0 && self.board[to] == 0 && blocks && drop_targets(self, t).has(to);
            return ok.then(|| Move::drop(t, to));
        }
        let pc = self.board[from] as usize;
        let cap = self.board[to] as usize;
        if pc == 0 || pc >> 4 != us || (cap != 0 && cap >> 4 == us) || !Pos::attacks(pc & 15, us, from, self.occupied()).has(to) {
            return None;
        }
        let t = pc & 15;
        let rr = rel_rank(us, to);
        if promo && !(promotable(t) && (rr < 3 || rel_rank(us, from) < 3)) || !promo && must_promote(t, rr) {
            return None;
        }
        let legal = if t == K {
            self.attackers(to, 1 - us, self.occupied() ^ bit(ksq)).none()
        } else {
            let evades = self.checkers.none() || checker.is_some_and(|c| (bit(c) | between(c, ksq)).has(to));
            evades && (!self.pinned(us).has(from) || Pos::stays_on_line(ksq, from, to))
        };
        legal.then(|| Move::new(from, to, promo, t, cap & 15))
    }

    pub fn legal_moves(&self, full: bool) -> Vec<SMove> {
        let mut v = Vec::with_capacity(MAX_MOVES);
        if self.in_check() {
            generate(self, Gen::Evasions, full, &mut v);
        } else {
            generate(self, Gen::Captures, full, &mut v);
            generate(self, Gen::Quiets, full, &mut v);
        }
        v
    }

    pub fn parse_usi(&self, s: &str) -> Option<Move> {
        let b = s.as_bytes();
        let want: Box<dyn Fn(Move) -> bool> = if b.len() == 4 && b[1] == b'*' {
            let t = 1 + PIECE_CHARS[..7].iter().position(|&c| c == b[0])?;
            let to = parse_square(b[2], b[3])?;
            Box::new(move |m: Move| m.is_drop() && m.piece() == t && m.to() == to)
        } else if b.len() == 4 || (b.len() == 5 && b[4] == b'+') {
            let (from, to) = (parse_square(b[0], b[1])?, parse_square(b[2], b[3])?);
            let promo = b.len() == 5;
            Box::new(move |m: Move| !m.is_drop() && m.from() == from && m.to() == to && m.is_promotion() == promo)
        } else {
            return None;
        };
        self.legal_moves(true).into_iter().map(|s| s.mv).find(|&m| want(m))
    }
}
