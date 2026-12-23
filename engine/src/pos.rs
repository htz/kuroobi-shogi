//! Position
use crate::bb::*;
use crate::nnue::Accumulators;
use crate::types::*;
use crate::util::{Tbl, UVec};

const fn xorshift(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}
// Random keys are drawn in square order rank * 9 + file, because the book file's hashes were built in this order
static PIECE_KEY: Tbl<Tbl<Tbl<u64, 81>, 15>, 2> = {
    let mut t = [Tbl([Tbl([0u64; 81]); 15]); 2];
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut i = 0;
    while i < 2 * 15 * 81 {
        x = xorshift(x);
        let s = i % 81;
        t[i / (15 * 81)].0[i / 81 % 15].0[sq_of(s % 9, s / 9)] = x;
        i += 1;
    }
    Tbl(t)
};
static HAND_KEY: Tbl<Tbl<Tbl<u64, 19>, 8>, 2> = {
    let mut t = [Tbl([Tbl([0u64; 19]); 8]); 2];
    let mut x: u64 = 0x1234_5678_9ABC_DEF1;
    let mut i = 0;
    while i < 2 * 8 * 18 {
        x = xorshift(x);
        t[i / (8 * 18)].0[i / 18 % 8].0[i % 18 + 1] = x;
        i += 1;
    }
    Tbl(t)
};
const SIDE_KEY: u64 = 0xD1B5_4A32_D192_ED03;

/// Keys over board pieces only: pawns, minors (lance/knight/silver/gold and promoted minors), Black's non-pawns, White's non-pawns
pub const PAWN_KEY: usize = 0;
pub const MINOR_KEY: usize = 1;
pub const NONPAWN_KEY: usize = 2;
const MINORS: u32 = 1 << L | 1 << N | 1 << S | 1 << G | 1 << PRO_P | 1 << PRO_L | 1 << PRO_N | 1 << PRO_S;

/// State before a move is played
#[derive(Clone, Copy)]
pub struct State {
    pub key: u64,
    pub board_key: u64,
    /// Side to move's pieces in hand packed into one word
    pub hand: u64,
    pub checkers: BB,
    /// Move played from here (NONE for a pass)
    pub mv: Move,
}

#[derive(Clone)]
pub struct Pos {
    /// piece | color << 4 (0 if empty)
    pub board: Tbl<u8, 81>,
    pub by_color: Tbl<BB, 2>,
    pub by_type: Tbl<BB, 15>,
    pub hand: Tbl<Tbl<u8, 8>, 2>,
    pub king: Tbl<usize, 2>,
    pub side: usize,
    pub key: u64,
    pub part_keys: Tbl<u64, 4>,
    pub checkers: BB,
    pub history: UVec<State>,
    pub nnue: Accumulators,
}

impl Pos {
    pub fn start() -> Pos {
        Pos::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL", "b", "-").unwrap()
    }

    pub fn from_sfen(board: &str, side: &str, hand: &str) -> Option<Pos> {
        let kind = |c: char| PIECE_CHARS.iter().position(|&x| x == c.to_ascii_uppercase() as u8).map(|i| i + 1);
        let mut b = [0u8; 81];
        let (mut rank, mut col, mut plus) = (0, 0, false);
        for c in board.chars() {
            match c {
                '/' => (rank, col) = (rank + 1, 0),
                '+' => plus = true,
                '1'..='9' => col += c as usize - '0' as usize,
                _ => {
                    let t = kind(c)?;
                    if rank > 8 || col > 8 {
                        return None;
                    }
                    b[sq_of(8 - col, rank)] = ((if plus { promote(t) } else { t }) | (c.is_ascii_lowercase() as usize) << 4) as u8;
                    col += 1;
                    plus = false;
                }
            }
        }
        let mut h = [[0u8; 8]; 2];
        let mut n = 0;
        for c in hand.chars() {
            if let Some(d) = c.to_digit(10) {
                n = n * 10 + d as u8;
            } else if c != '-' {
                h[c.is_ascii_lowercase() as usize][kind(c)?] += n.max(1);
                n = 0;
            }
        }
        Pos::from_board(&b, &h, (side == "w") as usize)
    }

    /// board[square] = piece | color << 4, hand[color][piece]. None unless each side has exactly one king
    pub fn from_board(board: &[u8; 81], hand: &[[u8; 8]; 2], side: usize) -> Option<Pos> {
        let mut p = Pos {
            board: Tbl([0; 81]),
            by_color: Tbl([BB::ZERO; 2]),
            by_type: Tbl([BB::ZERO; 15]),
            hand: Tbl([Tbl(hand[0]), Tbl(hand[1])]),
            king: Tbl([0; 2]),
            side,
            key: 0,
            part_keys: Tbl([0; 4]),
            checkers: BB::ZERO,
            history: UVec(Vec::with_capacity(512)),
            nnue: Accumulators::default(),
        };
        let mut kings = [0; 2];
        for (sq, &pc) in board.iter().enumerate() {
            let (c, t) = (pc as usize >> 4, pc as usize & 15);
            if pc == 0 {
                continue;
            }
            if c > 1 || t == 0 {
                return None;
            }
            if t == K {
                kings[c] += 1;
                p.king[c] = sq;
            }
            p.put(c, t, sq);
        }
        if kings != [1, 1] || p.hand.iter().any(|h| h[0] != 0) {
            return None;
        }
        p.key = p.compute_key();
        p.checkers = p.attackers(p.king[side], 1 - side, p.occupied());
        p.nnue = Accumulators::new(&p);
        Some(p)
    }

    pub fn compute_key(&self) -> u64 {
        let mut k = if self.side == 1 { SIDE_KEY } else { 0 };
        for sq in self.occupied().sqs() {
            k ^= PIECE_KEY[self.board[sq] as usize >> 4][self.piece_on(sq)][sq];
        }
        for c in 0..2 {
            for t in P..=R {
                k ^= HAND_KEY[c][t][self.hand[c][t] as usize];
            }
        }
        k
    }

    #[inline(always)]
    pub fn occupied(&self) -> BB {
        self.by_color[0] | self.by_color[1]
    }
    #[inline(always)]
    pub fn piece_on(&self, sq: usize) -> usize {
        (self.board[sq] & 15) as usize
    }
    #[inline(always)]
    pub fn pieces(&self, c: usize, t: usize) -> BB {
        self.by_color[c] & self.by_type[t]
    }
    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.checkers.any()
    }
    #[inline(always)]
    pub fn board_key(&self) -> u64 {
        self.part_keys[PAWN_KEY] ^ self.part_keys[NONPAWN_KEY] ^ self.part_keys[NONPAWN_KEY + 1]
    }
    #[inline(always)]
    pub fn hand_word(&self, c: usize) -> u64 {
        u64::from_le_bytes(self.hand[c].0)
    }
    pub fn hand_count(&self) -> usize {
        self.hand.iter().map(|h| h.iter().map(|&n| n as usize).sum::<usize>()).sum()
    }
    pub fn last_move(&self) -> Move {
        self.history.last().map_or(Move::NONE, |s| s.mv)
    }

    fn toggle(&mut self, c: usize, t: usize, sq: usize) {
        self.by_color[c] ^= bit(sq);
        self.by_type[t] ^= bit(sq);
        let k = PIECE_KEY[c][t][sq];
        self.key ^= k;
        if t == P {
            self.part_keys[PAWN_KEY] ^= k;
        } else {
            self.part_keys[NONPAWN_KEY + c] ^= k;
            if MINORS >> t & 1 != 0 {
                self.part_keys[MINOR_KEY] ^= k;
            }
        }
    }
    fn put(&mut self, c: usize, t: usize, sq: usize) {
        self.board[sq] = (t | c << 4) as u8;
        self.toggle(c, t, sq);
    }
    fn remove(&mut self, c: usize, t: usize, sq: usize) {
        self.board[sq] = 0;
        self.toggle(c, t, sq);
    }

    /// Squares attacked by piece t of color c from sq
    #[inline(always)]
    pub fn attacks(t: usize, c: usize, sq: usize, occ: BB) -> BB {
        match t {
            P => PAWN[c][sq],
            L => lance_attacks(c, sq, occ),
            N => KNIGHT[c][sq],
            S => SILVER[c][sq],
            B => bishop_attacks(sq, occ),
            R => rook_attacks(sq, occ),
            K => KING[sq],
            HORSE => bishop_attacks(sq, occ) | KING[sq],
            DRAGON => rook_attacks(sq, occ) | KING[sq],
            _ => GOLD[c][sq],
        }
    }

    #[inline(always)]
    fn golds(&self) -> BB {
        let t = &self.by_type;
        t[G] | t[PRO_P] | t[PRO_L] | t[PRO_N] | t[PRO_S]
    }

    /// Pieces of both colors attacking sq. Pawn, knight, silver and gold point differently per color, so they are computed separately
    pub fn attackers_both(&self, sq: usize, occ: BB) -> BB {
        let t = &self.by_type;
        let golds = self.golds();
        let step = |c: usize| (PAWN[1 - c][sq] & t[P]) | (KNIGHT[1 - c][sq] & t[N]) | (SILVER[1 - c][sq] & t[S]) | (GOLD[1 - c][sq] & golds);
        let mut a = (step(0) & self.by_color[0]) | (step(1) & self.by_color[1]) | (KING[sq] & (t[K] | t[HORSE] | t[DRAGON]));
        let diag = (t[B] | t[HORSE]) & BISHOP_LINES[sq];
        if diag.any() {
            a |= bishop_attacks(sq, occ) & diag;
        }
        let orth = (t[R] | t[DRAGON]) & ROOK_LINES[sq];
        if orth.any() {
            a |= rook_attacks(sq, occ) & orth;
        }
        let lances = t[L] & FILE_OF[sq];
        if lances.any() {
            a |= ((lance_attacks(1, sq, occ) & self.by_color[0]) | (lance_attacks(0, sq, occ) & self.by_color[1])) & lances;
        }
        a
    }

    /// Pieces of color c attacking sq
    #[inline]
    pub fn attackers(&self, sq: usize, c: usize, occ: BB) -> BB {
        let o = 1 - c;
        let t = &self.by_type;
        let mine = self.by_color[c];
        let mut a = (PAWN[o][sq] & t[P]) | (KNIGHT[o][sq] & t[N]) | (SILVER[o][sq] & t[S]) | (GOLD[o][sq] & self.golds()) | (KING[sq] & (t[K] | t[HORSE] | t[DRAGON]));
        let diag = (t[B] | t[HORSE]) & mine & BISHOP_LINES[sq];
        if diag.any() {
            a |= bishop_attacks(sq, occ) & diag;
        }
        let orth = (t[R] | t[DRAGON]) & mine & ROOK_LINES[sq];
        if orth.any() {
            a |= rook_attacks(sq, occ) & orth;
        }
        let lances = t[L] & mine & RAY[o][sq];
        if lances.any() {
            a |= lance_attacks(o, sq, occ) & lances;
        }
        a & mine
    }

    /// Attacks of color c's non-king pieces, grouped by class (pawn, lance, knight, silver, gold/promoted minors, bishop, horse, rook, dragon)
    pub fn attacks_by_class(&self, c: usize, occ: BB) -> [BB; 9] {
        let t = &self.by_type;
        let mine = self.by_color[c];
        let mut a = [BB::ZERO; 9];
        for s in (t[P] & mine).sqs() {
            a[0] |= PAWN[c][s];
        }
        for s in (t[L] & mine).sqs() {
            a[1] |= lance_attacks(c, s, occ);
        }
        for s in (t[N] & mine).sqs() {
            a[2] |= KNIGHT[c][s];
        }
        for s in (t[S] & mine).sqs() {
            a[3] |= SILVER[c][s];
        }
        for s in (self.golds() & mine).sqs() {
            a[4] |= GOLD[c][s];
        }
        for s in (t[B] & mine).sqs() {
            a[5] |= bishop_attacks(s, occ);
        }
        for s in (t[HORSE] & mine).sqs() {
            a[6] |= bishop_attacks(s, occ) | KING[s];
        }
        for s in (t[R] & mine).sqs() {
            a[7] |= rook_attacks(s, occ);
        }
        for s in (t[DRAGON] & mine).sqs() {
            a[8] |= rook_attacks(s, occ) | KING[s];
        }
        a
    }

    /// Color c's sliders on a line that can reach sq
    pub fn snipers(&self, c: usize, sq: usize) -> BB {
        let t = &self.by_type;
        ((BISHOP_LINES[sq] & (t[B] | t[HORSE])) | (ROOK_LINES[sq] & (t[R] | t[DRAGON])) | (RAY[1 - c][sq] & t[L])) & self.by_color[c]
    }
    /// Pieces in mask that are the only piece between sq and a slider of color by (board occ)
    pub fn blockers(&self, sq: usize, by: usize, mask: BB, occ: BB) -> BB {
        let mut r = BB::ZERO;
        for s in (self.snipers(by, sq) & occ).sqs() {
            let b = between(s, sq) & occ;
            if b.any() && !b.several() && (b & mask).any() {
                r |= b;
            }
        }
        r
    }
    /// Color c's pieces whose move would expose their own king to check
    pub fn pinned(&self, c: usize) -> BB {
        self.blockers(self.king[c], 1 - c, self.by_color[c], self.occupied())
    }
    /// Color c's pieces whose move may give discovered check to the opponent king
    pub fn discoverers(&self, c: usize) -> BB {
        self.blockers(self.king[1 - c], c, self.by_color[c], self.occupied())
    }
    /// Whether pinned piece from stays on the line with king ksq when moving to to
    #[inline(always)]
    pub fn stays_on_line(ksq: usize, from: usize, to: usize) -> bool {
        DIRECTION[ksq][from] == DIRECTION[ksq][to]
    }

    /// Whether piece t of color c on sq attacks king ksq
    pub fn checks_from(t: usize, c: usize, sq: usize, ksq: usize, occ: BB) -> bool {
        let line = |diag: bool| {
            let d = DIRECTION[sq][ksq];
            d != NO_DIR && is_diagonal(d as usize) == diag && (between(sq, ksq) & occ).none()
        };
        match t {
            L => DIRECTION[sq][ksq] as usize == c && (between(sq, ksq) & occ).none(),
            B => line(true),
            R => line(false),
            HORSE => line(true) || KING[sq].has(ksq),
            DRAGON => line(false) || KING[sq].has(ksq),
            _ => Pos::attacks(t, c, sq, occ).has(ksq),
        }
    }

    /// Color c's sliders that attack king ksq from behind from, on board occ after the piece on from moves to to
    fn discovered_checker(&self, c: usize, from: usize, to: usize, ksq: usize, occ: BB) -> Option<usize> {
        let d = DIRECTION[ksq][from];
        if d == NO_DIR || DIRECTION[ksq][to] == d {
            return None;
        }
        let s = first_hit(d as usize, ksq, occ)?;
        let pc = self.board[s] as usize;
        let t = pc & 15;
        let aims = if is_diagonal(d as usize) { t == B || t == HORSE } else { t == R || t == DRAGON || (t == L && d as usize == 1 - c) };
        (pc >> 4 == c && aims).then_some(s)
    }

    pub fn gives_check(&self, m: Move) -> bool {
        let us = self.side;
        let ksq = self.king[1 - us];
        if m.is_drop() {
            return Pos::checks_from(m.piece(), us, m.to(), ksq, self.occupied());
        }
        let occ = (self.occupied() ^ bit(m.from())) | bit(m.to());
        Pos::checks_from(m.piece_after(), us, m.to(), ksq, occ) || self.discovered_checker(us, m.from(), m.to(), ksq, occ).is_some()
    }

    pub fn key_after(&self, m: Move) -> u64 {
        let us = self.side;
        let mut k = self.key ^ SIDE_KEY ^ PIECE_KEY[us][m.piece_after()][m.to()];
        if m.is_drop() {
            let n = self.hand[us][m.piece()] as usize;
            k ^= HAND_KEY[us][m.piece()][n] ^ HAND_KEY[us][m.piece()][n - 1];
        } else {
            k ^= PIECE_KEY[us][m.piece()][m.from()];
            if m.is_capture() {
                let t = demote(m.captured());
                let n = self.hand[us][t] as usize;
                k ^= PIECE_KEY[1 - us][m.captured()][m.to()] ^ HAND_KEY[us][t][n] ^ HAND_KEY[us][t][n + 1];
            }
        }
        k
    }

    fn push_state(&mut self, mv: Move) {
        let s = State { key: self.key, board_key: self.board_key(), hand: self.hand_word(self.side), checkers: self.checkers, mv };
        self.history.push(s);
    }

    pub fn do_move(&mut self, m: Move) {
        let us = self.side;
        self.push_state(m);
        self.nnue.push(m, &self.board, &self.hand, self.king.0, us, self.by_color[0] | self.by_color[1]);
        let to = m.to();
        if m.is_drop() {
            let n = self.hand[us][m.piece()] as usize;
            self.hand[us][m.piece()] -= 1;
            self.key ^= HAND_KEY[us][m.piece()][n] ^ HAND_KEY[us][m.piece()][n - 1];
        } else {
            if m.is_capture() {
                self.remove(1 - us, m.captured(), to);
                let t = demote(m.captured());
                let n = self.hand[us][t] as usize;
                self.hand[us][t] += 1;
                self.key ^= HAND_KEY[us][t][n] ^ HAND_KEY[us][t][n + 1];
            }
            self.remove(us, m.piece(), m.from());
            if m.piece() == K {
                self.king[us] = to;
            }
        }
        self.put(us, m.piece_after(), to);
        self.side = 1 - us;
        self.key ^= SIDE_KEY;
        let ksq = self.king[1 - us];
        let occ = self.occupied();
        self.checkers = if Pos::checks_from(m.piece_after(), us, to, ksq, occ) { bit(to) } else { BB::ZERO };
        if !m.is_drop() {
            if let Some(s) = self.discovered_checker(us, m.from(), to, ksq, occ) {
                self.checkers |= bit(s);
            }
        }
        debug_assert_eq!(self.checkers, self.attackers(ksq, us, occ));
    }

    pub fn undo_move(&mut self) {
        self.nnue.pop();
        let s = self.history.pop().unwrap();
        let m = s.mv;
        let us = 1 - self.side;
        self.side = us;
        self.remove(us, m.piece_after(), m.to());
        if m.is_drop() {
            self.hand[us][m.piece()] += 1;
        } else {
            self.put(us, m.piece(), m.from());
            if m.piece() == K {
                self.king[us] = m.from();
            }
            if m.is_capture() {
                self.put(1 - us, m.captured(), m.to());
                self.hand[us][demote(m.captured())] -= 1;
            }
        }
        self.key = s.key;
        self.checkers = s.checkers;
    }

    pub fn do_null(&mut self) {
        self.push_state(Move::NONE);
        self.side ^= 1;
        self.key ^= SIDE_KEY;
    }
    pub fn undo_null(&mut self) {
        let s = self.history.pop().unwrap();
        self.side ^= 1;
        self.key = s.key;
    }

    /// Whether dropping a pawn on sq in front of the opponent king is an illegal pawn-drop mate
    pub fn pawn_drop_mates(&self, sq: usize) -> bool {
        let us = self.side;
        let them = 1 - us;
        let ksq = self.king[them];
        let occ = self.occupied() | bit(sq);
        if self.attackers(sq, us, occ).none() {
            return false;
        }
        let pinned = self.pinned(them);
        if (self.attackers(sq, them, occ) & !bit(ksq)).sqs().any(|s| !pinned.has(s) || Pos::stays_on_line(ksq, s, sq)) {
            return false;
        }
        let occ = occ ^ bit(ksq);
        (KING[ksq] & !self.by_color[them] & !bit(sq)).sqs().all(|s| self.attackers(s, us, occ).any())
    }

    /// Whether the exchange gains at least threshold. Stops as soon as the outcome is decided
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        let to = m.to();
        let mut occ = self.occupied() | bit(to);
        let mut swap = SEE_VALUE[m.captured()] + SEE_VALUE[m.piece_after()] - SEE_VALUE[m.piece()] - threshold;
        if swap < 0 {
            return false;
        }
        swap = SEE_VALUE[m.piece_after()] - swap;
        if swap <= 0 {
            return true;
        }
        if !m.is_drop() {
            occ ^= bit(m.from());
        }
        let t = &self.by_type;
        let mut attackers = self.attackers_both(to, occ);
        let mut stm = self.side;
        let mut res = true;
        loop {
            stm ^= 1;
            attackers &= occ;
            let mine = attackers & self.by_color[stm];
            if mine.none() {
                return res;
            }
            res = !res;
            // Recapture with the cheapest piece
            const ORDER: [usize; 14] = [P, L, N, S, PRO_P, PRO_L, PRO_N, PRO_S, G, B, R, HORSE, DRAGON, K];
            let pt = *ORDER.iter().find(|&&x| (mine & t[x]).any()).unwrap();
            let from = (mine & t[pt]).first();
            if pt == K {
                return if (self.attackers(to, stm ^ 1, occ ^ bit(from)) & occ).any() { !res } else { res };
            }
            swap = SEE_VALUE[pt] - swap;
            if swap < res as i32 {
                return res;
            }
            occ ^= bit(from);
            let d = DIRECTION[to][from] as usize;
            if d != NO_DIR as usize {
                let sliders = if is_diagonal(d) { t[B] | t[HORSE] } else if d < 2 { t[R] | t[DRAGON] | (t[L] & self.by_color[1 - d]) } else { t[R] | t[DRAGON] };
                attackers |= slide(d, to, occ) & sliders;
            }
        }
    }

    /// Entering-king declaration points (non-king pieces in the enemy camp plus pieces in hand; 5 per major, 1 per minor) and the number of pieces in the enemy camp
    pub fn entering(&self, c: usize) -> (i32, i32) {
        let mine = self.by_color[c] & PROMOTION_ZONE[c] & !bit(self.king[c]);
        let t = &self.by_type;
        let big = |b: BB| (b & (t[B] | t[R] | t[HORSE] | t[DRAGON])).count();
        let h = &self.hand[c];
        let hand = h.iter().sum::<u8>() as i32 + 4 * (h[B] + h[R]) as i32;
        (mine.count() + 4 * big(mine) + hand, mine.count())
    }
    /// Whether the side to move wins by entering-king declaration (27-point rule)
    pub fn can_declare_win(&self) -> bool {
        let us = self.side;
        if self.in_check() || !PROMOTION_ZONE[us].has(self.king[us]) {
            return false;
        }
        let (points, pieces) = self.entering(us);
        pieces >= 10 && points >= 28 - us as i32
    }
}
