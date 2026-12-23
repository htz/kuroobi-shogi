// SPDX-License-Identifier: MIT
// See referee/LICENSE-MIT.
// Board and legal move generation (based on tinyai.run's starter-shogi (MIT), with Zobrist hashing and capture-only generation added)
// Square = file + 9 * rank (0-based). File 0 is "1", rank 0 is "a". Black moves toward rank 0. Black pieces are positive, white negative.
#![allow(dead_code)]

pub const P: i8 = 1;
pub const L: i8 = 2;
pub const N: i8 = 3;
pub const S: i8 = 4;
pub const G: i8 = 5;
pub const B: i8 = 6;
pub const R: i8 = 7;
pub const K: i8 = 8;
pub const PROMOTED_P: i8 = 9;
pub const PROMOTED_S: i8 = 12;
pub const HORSE: i8 = 13;
pub const DRAGON: i8 = 14;
pub const IN_HAND: u8 = 81;

pub fn promoted(t: i8) -> i8 {
    match t { B => HORSE, R => DRAGON, _ => t + 8 }
}

pub fn unpromoted(t: i8) -> i8 {
    match t { HORSE => B, DRAGON => R, PROMOTED_P..=PROMOTED_S => t - 8, _ => t }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    pub drop: i8,
    pub promote: bool,
}

pub const NO_MOVE: Move = Move { from: 0, to: 0, drop: 0, promote: false };

impl Move {
    pub fn usi(&self) -> String {
        let name = |sq: u8| format!("{}{}", sq % 9 + 1, (b'a' + sq / 9) as char);
        if self.from == IN_HAND {
            return format!("{}*{}", "PLNSGBR".as_bytes()[self.drop as usize - 1] as char, name(self.to));
        }
        format!("{}{}{}", name(self.from), name(self.to), if self.promote { "+" } else { "" })
    }
    pub fn is_null(&self) -> bool {
        self.from == 0 && self.to == 0
    }
}

// ---- Zobrist ----
const fn xorshift(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}

/// Piece (-14..=14 mapped to 0..29) x 81 squares
const fn make_board_keys() -> [[u64; 81]; 29] {
    let mut t = [[0u64; 81]; 29];
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut i = 0;
    while i < 29 {
        let mut j = 0;
        while j < 81 {
            s = xorshift(s);
            t[i][j] = s;
            j += 1;
        }
        i += 1;
    }
    t
}

/// Pieces in hand: per-piece increment for [side][piece type]
const fn make_hand_keys() -> [[u64; 8]; 2] {
    let mut t = [[0u64; 8]; 2];
    let mut s: u64 = 0x1234_5678_9ABC_DEF1;
    let mut i = 0;
    while i < 2 {
        let mut j = 0;
        while j < 8 {
            s = xorshift(s);
            t[i][j] = s;
            j += 1;
        }
        i += 1;
    }
    t
}

pub static BOARD_KEYS: [[u64; 81]; 29] = make_board_keys();
pub static HAND_KEYS: [[u64; 8]; 2] = make_hand_keys();
pub const SIDE_KEY: u64 = 0xD1B5_4A32_D192_ED03;

#[inline]
fn bkey(piece: i8, sq: usize) -> u64 {
    BOARD_KEYS[(piece + 14) as usize][sq]
}

#[derive(Clone)]
pub struct Pos {
    pub b: [i8; 81],
    pub hand: [[u8; 8]; 2],
    pub king: [u8; 2],
    pub black: bool,
    pub key: u64,
}

impl Pos {
    pub fn start() -> Pos {
        const BACK: [i8; 9] = [L, N, S, G, K, G, S, N, L];
        let mut b = [0i8; 81];
        for f in 0..9 {
            b[f] = -BACK[f];
            b[18 + f] = -P;
            b[54 + f] = P;
            b[72 + f] = BACK[f];
        }
        b[10] = -B;
        b[16] = -R;
        b[64] = R;
        b[70] = B;
        let mut p = Pos { b, hand: [[0; 8]; 2], king: [76, 4], black: true, key: 0 };
        p.key = p.compute_key();
        p
    }

    pub fn compute_key(&self) -> u64 {
        let mut k = 0u64;
        for sq in 0..81 {
            if self.b[sq] != 0 {
                k ^= bkey(self.b[sq], sq);
            }
        }
        for s in 0..2 {
            for t in 1..8 {
                k = k.wrapping_add(HAND_KEYS[s][t].wrapping_mul(self.hand[s][t] as u64));
            }
        }
        if !self.black {
            k ^= SIDE_KEY;
        }
        k
    }

    pub fn make(&self, m: Move) -> Pos {
        let mut n = self.clone();
        let side = if self.black { 0 } else { 1 };
        let sign: i8 = if self.black { 1 } else { -1 };
        let (from, to) = (m.from as usize, m.to as usize);
        if m.from == IN_HAND {
            n.hand[side][m.drop as usize] -= 1;
            n.key = n.key.wrapping_sub(HAND_KEYS[side][m.drop as usize]);
            n.b[to] = sign * m.drop;
            n.key ^= bkey(n.b[to], to);
        } else {
            let captured = self.b[to];
            if captured != 0 {
                let u = unpromoted(captured.abs()) as usize;
                n.hand[side][u] += 1;
                n.key = n.key.wrapping_add(HAND_KEYS[side][u]);
                n.key ^= bkey(captured, to);
            }
            let t = self.b[from].abs();
            n.key ^= bkey(self.b[from], from);
            n.b[from] = 0;
            n.b[to] = sign * if m.promote { promoted(t) } else { t };
            n.key ^= bkey(n.b[to], to);
            if t == K {
                n.king[side] = m.to;
            }
        }
        n.black = !self.black;
        n.key ^= SIDE_KEY;
        n
    }

    /// Pass (null move)
    pub fn make_null(&self) -> Pos {
        let mut n = self.clone();
        n.black = !self.black;
        n.key ^= SIDE_KEY;
        n
    }
}

const FORWARD: [(i32, i32); 1] = [(-1, 0)];
const SILVER: [(i32, i32); 5] = [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 1)];
const GOLD: [(i32, i32); 6] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0)];
const DIAG: [(i32, i32); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
const ORTHO: [(i32, i32); 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];
pub const ALL_DIRECTIONS: [(i32, i32); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];
const KNIGHT: [(i32, i32); 2] = [(-2, -1), (-2, 1)];

pub fn steps(t: i8) -> &'static [(i32, i32)] {
    match t {
        P => &FORWARD,
        N => &KNIGHT,
        S => &SILVER,
        G | PROMOTED_P..=PROMOTED_S => &GOLD,
        K => &ALL_DIRECTIONS,
        HORSE => &ORTHO,
        DRAGON => &DIAG,
        _ => &[],
    }
}

pub fn slides(t: i8) -> &'static [(i32, i32)] {
    match t {
        L => &FORWARD,
        B | HORSE => &DIAG,
        R | DRAGON => &ORTHO,
        _ => &[],
    }
}

fn min_rank_from_far_side(t: i8) -> i32 {
    match t { P | L => 1, N => 2, _ => 0 }
}

#[inline]
pub fn add(sq: usize, d: (i32, i32)) -> Option<usize> {
    let r = (sq / 9) as i32 + d.0;
    let f = (sq % 9) as i32 + d.1;
    if (0..9).contains(&r) && (0..9).contains(&f) { Some((r * 9 + f) as usize) } else { None }
}

#[inline]
pub fn turned(d: (i32, i32), black: bool) -> (i32, i32) {
    if black { d } else { (-d.0, -d.1) }
}

impl Pos {
    pub fn attacked(&self, sq: usize, by_black: bool) -> bool {
        let sign = if by_black { 1 } else { -1 };
        for d in ALL_DIRECTIONS {
            let back = turned((-d.0, -d.1), by_black);
            let mut at = sq;
            let mut distance = 0;
            while let Some(next) = add(at, d) {
                at = next;
                distance += 1;
                let piece = self.b[at];
                if piece == 0 {
                    continue;
                }
                if piece.signum() == sign {
                    let t = piece.abs();
                    if slides(t).contains(&back) || (distance == 1 && steps(t).contains(&back)) {
                        return true;
                    }
                }
                break;
            }
        }
        KNIGHT.iter().any(|&(dr, df)| add(sq, turned((-dr, -df), by_black)).is_some_and(|at| self.b[at] == sign * N))
    }

    pub fn in_check(&self) -> bool {
        self.attacked(self.king[if self.black { 0 } else { 1 }] as usize, !self.black)
    }

    pub fn far_rank(&self, sq: usize) -> i32 {
        if self.black { (sq / 9) as i32 } else { 8 - (sq / 9) as i32 }
    }

    fn push_move(&self, out: &mut Vec<Move>, from: usize, to: usize, captures_only: bool) {
        let t = self.b[from].abs();
        let m = Move { from: from as u8, to: to as u8, drop: 0, promote: false };
        let can_promote = t <= R && t != G && (self.far_rank(from) < 3 || self.far_rank(to) < 3);
        if can_promote {
            out.push(Move { promote: true, ..m });
            // In quiescence search, non-promotions of pawn, bishop and rook that can promote are skipped
            if captures_only && (t == P || t == B || t == R) {
                return;
            }
        }
        if self.far_rank(to) >= min_rank_from_far_side(t) {
            out.push(m);
        }
    }

    /// captures_only: only captures and (non-capturing) promotions. Drops are excluded
    pub fn gen_moves(&self, out: &mut Vec<Move>, captures_only: bool) {
        let sign = if self.black { 1 } else { -1 };
        for from in 0..81 {
            let piece = self.b[from];
            if piece == 0 || piece.signum() != sign {
                continue;
            }
            let t = piece.abs();
            for &d in steps(t) {
                if let Some(to) = add(from, turned(d, self.black)) {
                    let target = self.b[to];
                    if target.signum() != sign {
                        if captures_only && target == 0 {
                            if t == P && self.far_rank(to) < 3 {
                                self.push_move(out, from, to, true);
                            }
                            continue;
                        }
                        self.push_move(out, from, to, captures_only);
                    }
                }
            }
            for &d in slides(t) {
                let mut at = from;
                while let Some(to) = add(at, turned(d, self.black)) {
                    let target = self.b[to];
                    if target.signum() == sign {
                        break;
                    }
                    if !captures_only || target != 0 {
                        self.push_move(out, from, to, captures_only);
                    }
                    if target != 0 {
                        break;
                    }
                    at = to;
                }
            }
        }
        if !captures_only {
            self.drops(out);
        }
    }

    pub fn pseudo_moves(&self) -> Vec<Move> {
        let mut out = Vec::with_capacity(128);
        self.gen_moves(&mut out, false);
        out
    }

    fn drops(&self, out: &mut Vec<Move>) {
        let side = if self.black { 0 } else { 1 };
        let sign = if self.black { 1 } else { -1 };
        let mut pawn_on_file = [false; 9];
        for sq in 0..81 {
            if self.b[sq] == sign * P {
                pawn_on_file[sq % 9] = true;
            }
        }
        for t in (P..=R).rev() {
            if self.hand[side][t as usize] == 0 {
                continue;
            }
            for to in 0..81 {
                if self.b[to] == 0 && self.far_rank(to) >= min_rank_from_far_side(t) && !(t == P && pawn_on_file[to % 9]) {
                    out.push(Move { from: IN_HAND, to: to as u8, drop: t, promote: false });
                }
            }
        }
    }

    /// Returns None for moves that leave the own king in check and for pawn-drop mate
    pub fn play(&self, m: Move) -> Option<Pos> {
        let n = self.make(m);
        let own_king = n.king[if self.black { 0 } else { 1 }] as usize;
        if n.attacked(own_king, n.black) {
            return None;
        }
        if m.drop == P && n.in_check() && !n.has_legal_move() {
            return None;
        }
        Some(n)
    }

    /// Same result as play, but may skip attack computation when not in check (in_check = false)
    pub fn play_fast(&self, m: Move, in_check: bool) -> Option<Pos> {
        if in_check {
            return self.play(m);
        }
        let own = self.king[if self.black { 0 } else { 1 }] as usize;
        let safe = if m.from == IN_HAND {
            m.drop != P // Drops other than pawns cannot affect the own king (only pawn-drop mate needs checking)
        } else if m.from as usize == own {
            false
        } else {
            let f = m.from as usize;
            let dr = (f / 9) as i32 - (own / 9) as i32;
            let df = (f % 9) as i32 - (own % 9) as i32;
            !(dr == 0 || df == 0 || dr.abs() == df.abs())
        };
        if safe {
            return Some(self.make(m));
        }
        if m.from == IN_HAND {
            // Pawn drop: own king is safe; only check for pawn-drop mate
            let n = self.make(m);
            if n.in_check() && !n.has_legal_move() {
                return None;
            }
            return Some(n);
        }
        self.play(m)
    }

    pub fn has_legal_move(&self) -> bool {
        self.pseudo_moves().into_iter().any(|m| self.play(m).is_some())
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        self.pseudo_moves().into_iter().filter(|&m| self.play(m).is_some()).collect()
    }

    /// Find the (pseudo-)legal move matching a USI move string
    pub fn parse_usi(&self, s: &str) -> Option<Move> {
        self.pseudo_moves().into_iter().find(|m| m.usi() == s)
    }
}
