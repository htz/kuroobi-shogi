//! File-major bitboard. square = file * 9 + rank (0-based; file 0 is the 1-file, rank 0 is the first rank).
//! Files 1-7 live in the first u64 and files 8-9 in the second, so a file never spans two words.
//! Black (color 0) moves toward lower ranks.
use crate::util::Tbl;

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct BB(pub u64, pub u64);

pub const ALL: BB = BB((1 << 63) - 1, (1 << 18) - 1);

#[inline(always)]
pub const fn sq_of(file: usize, rank: usize) -> usize {
    file * 9 + rank
}
#[inline(always)]
pub const fn file_of(sq: usize) -> usize {
    sq / 9
}
#[inline(always)]
pub const fn rank_of(sq: usize) -> usize {
    sq % 9
}
/// Rank as seen from color c (0 is the far end of the enemy camp). Looked up from a table because remainder is expensive in WASM
#[inline(always)]
pub fn rel_rank(c: usize, sq: usize) -> usize {
    REL_RANK[c][sq] as usize
}

impl BB {
    pub const ZERO: BB = BB(0, 0);

    const fn sq(sq: usize) -> BB {
        if sq < 63 { BB(1 << sq, 0) } else { BB(0, 1 << (sq - 63)) }
    }
    const fn or(self, o: BB) -> BB {
        BB(self.0 | o.0, self.1 | o.1)
    }
    #[inline(always)]
    pub fn any(self) -> bool {
        self.0 | self.1 != 0
    }
    #[inline(always)]
    pub fn none(self) -> bool {
        self.0 | self.1 == 0
    }
    #[inline(always)]
    pub fn has(self, sq: usize) -> bool {
        (self & bit(sq)).any()
    }
    #[inline(always)]
    pub fn count(self) -> i32 {
        (self.0.count_ones() + self.1.count_ones()) as i32
    }
    #[inline(always)]
    pub fn several(self) -> bool {
        (self.0 & self.0.wrapping_sub(1)) | (self.1 & self.1.wrapping_sub(1)) != 0 || (self.0 != 0 && self.1 != 0)
    }
    #[inline(always)]
    pub fn first(self) -> usize {
        if self.0 != 0 { self.0.trailing_zeros() as usize } else { 63 + self.1.trailing_zeros() as usize }
    }
    #[inline(always)]
    pub fn last(self) -> usize {
        if self.1 != 0 { 126 - self.1.leading_zeros() as usize } else { 63 - self.0.leading_zeros() as usize }
    }
    #[inline(always)]
    pub fn sqs(self) -> Sqs {
        Sqs(self.0, self.1)
    }
    /// Squares one step forward for color c's pawns (never wraps from the first or ninth rank)
    #[inline(always)]
    pub fn forward(self, c: usize) -> BB {
        if c == 0 {
            let b = self & !RANK_BB[0];
            BB(b.0 >> 1, b.1 >> 1)
        } else {
            let b = self & !RANK_BB[8];
            BB(b.0 << 1, b.1 << 1)
        }
    }
}

macro_rules! op {
    ($t:ident, $f:ident, $ta:ident, $fa:ident, $o:tt) => {
        impl core::ops::$t for BB {
            type Output = BB;
            #[inline(always)]
            fn $f(self, o: BB) -> BB {
                BB(self.0 $o o.0, self.1 $o o.1)
            }
        }
        impl core::ops::$ta for BB {
            #[inline(always)]
            fn $fa(&mut self, o: BB) {
                *self = *self $o o;
            }
        }
    };
}
op!(BitAnd, bitand, BitAndAssign, bitand_assign, &);
op!(BitOr, bitor, BitOrAssign, bitor_assign, |);
op!(BitXor, bitxor, BitXorAssign, bitxor_assign, ^);
impl core::ops::Not for BB {
    type Output = BB;
    #[inline(always)]
    fn not(self) -> BB {
        BB(!self.0, !self.1) & ALL
    }
}

pub struct Sqs(u64, u64);
impl Iterator for Sqs {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.0 != 0 {
            let s = self.0.trailing_zeros() as usize;
            self.0 &= self.0 - 1;
            Some(s)
        } else if self.1 != 0 {
            let s = 63 + self.1.trailing_zeros() as usize;
            self.1 &= self.1 - 1;
            Some(s)
        } else {
            None
        }
    }
}

/// Builds, in a const context, an array of the expression evaluated for each i in 0..N
macro_rules! build {
    ($n:expr, $ty:ty, $zero:expr, $i:ident => $e:expr) => {{
        let mut t: [$ty; $n] = [$zero; $n];
        let mut $i = 0;
        while $i < $n {
            t[$i] = $e;
            $i += 1;
        }
        t
    }};
}
pub(crate) use build;

static SQ: Tbl<BB, 81> = Tbl(build!(81, BB, BB::ZERO, s => BB::sq(s)));
#[inline(always)]
pub fn bit(sq: usize) -> BB {
    SQ[sq]
}

const fn rank_bb(r: usize) -> BB {
    let mut b = BB::ZERO;
    let mut f = 0;
    while f < 9 {
        b = b.or(BB::sq(sq_of(f, r)));
        f += 1;
    }
    b
}
const fn file_bb(f: usize) -> BB {
    if f < 7 { BB(0x1FF << (f * 9), 0) } else { BB(0, 0x1FF << ((f - 7) * 9)) }
}
const RANK_BB: [BB; 9] = build!(9, BB, BB::ZERO, r => rank_bb(r));
/// File containing square sq
pub static FILE_OF: Tbl<BB, 81> = Tbl(build!(81, BB, BB::ZERO, s => file_bb(file_of(s))));
static REL_RANK: Tbl<Tbl<u8, 81>, 2> = Tbl([Tbl(build!(81, u8, 0, s => rank_of(s) as u8)), Tbl(build!(81, u8, 0, s => 8 - rank_of(s) as u8))]);
/// The three ranks where color c can promote
pub const PROMOTION_ZONE: Tbl<BB, 2> = Tbl([rank_bb(0).or(rank_bb(1)).or(rank_bb(2)), rank_bb(6).or(rank_bb(7)).or(rank_bb(8))]);
/// Ranks color c's pawns and lances cannot move to / ranks knights cannot move to
pub const LAST_RANK: Tbl<BB, 2> = Tbl([rank_bb(0), rank_bb(8)]);
pub const LAST_TWO_RANKS: Tbl<BB, 2> = Tbl([rank_bb(0).or(rank_bb(1)), rank_bb(7).or(rank_bb(8))]);

/// (rank delta, file delta) for the 8 directions. 0 is Black's forward (rank -1), 1 is White's forward.
/// Odd directions increase the square index. d ^ 1 is the opposite direction
pub const DIRS: [(i32, i32); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (1, -1), (-1, 1)];
pub const NO_DIR: u8 = 8;
#[inline(always)]
pub fn is_diagonal(d: usize) -> bool {
    d >= 4
}

const fn ray(d: usize, sq: usize) -> BB {
    let mut b = BB::ZERO;
    let mut r = rank_of(sq) as i32 + DIRS[d].0;
    let mut f = file_of(sq) as i32 + DIRS[d].1;
    while r >= 0 && r < 9 && f >= 0 && f < 9 {
        b = b.or(BB::sq(sq_of(f as usize, r as usize)));
        r += DIRS[d].0;
        f += DIRS[d].1;
    }
    b
}
const fn has(b: BB, sq: usize) -> bool {
    let s = BB::sq(sq);
    b.0 & s.0 != 0 || b.1 & s.1 != 0
}
/// RAY[d][sq]: from sq in direction d to the edge of the board
pub static RAY: Tbl<Tbl<BB, 81>, 8> = Tbl(build!(8, Tbl<BB, 81>, Tbl([BB::ZERO; 81]), d => Tbl(build!(81, BB, BB::ZERO, s => ray(d, s)))));
/// DIRECTION[a][b]: direction of b as seen from a
pub static DIRECTION: Tbl<Tbl<u8, 81>, 81> = Tbl(build!(81, Tbl<u8, 81>, Tbl([NO_DIR; 81]), a => Tbl(build!(81, u8, NO_DIR, b => {
    let mut d = 0;
    while d < 8 && !has(ray(d, a), b) {
        d += 1;
    }
    d as u8
}))));
const fn lines(from: usize, s: usize) -> BB {
    ray(from, s).or(ray(from + 1, s)).or(ray(from + 2, s)).or(ray(from + 3, s))
}
pub static ROOK_LINES: Tbl<BB, 81> = Tbl(build!(81, BB, BB::ZERO, s => lines(0, s)));
pub static BISHOP_LINES: Tbl<BB, 81> = Tbl(build!(81, BB, BB::ZERO, s => lines(4, s)));

const fn steps(c: usize, sq: usize, ds: &[(i32, i32)]) -> BB {
    let sign = if c == 0 { 1 } else { -1 };
    let mut b = BB::ZERO;
    let mut i = 0;
    while i < ds.len() {
        let r = rank_of(sq) as i32 + ds[i].0 * sign;
        let f = file_of(sq) as i32 + ds[i].1 * sign;
        if r >= 0 && r < 9 && f >= 0 && f < 9 {
            b = b.or(BB::sq(sq_of(f as usize, r as usize)));
        }
        i += 1;
    }
    b
}
macro_rules! step_table {
    ($name:ident, $ds:expr) => {
        pub static $name: Tbl<Tbl<BB, 81>, 2> = Tbl(build!(2, Tbl<BB, 81>, Tbl([BB::ZERO; 81]), c => Tbl(build!(81, BB, BB::ZERO, s => steps(c, s, &$ds)))));
    };
}
step_table!(PAWN, [(-1, 0)]);
step_table!(KNIGHT, [(-2, -1), (-2, 1)]);
step_table!(SILVER, [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 1)]);
step_table!(GOLD, [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0)]);
pub static KING: Tbl<BB, 81> = Tbl(build!(81, BB, BB::ZERO, s => steps(0, s, &DIRS)));

/// Attacks toward increasing square index: up to the lowest blocker. If the first word has no piece, the borrow propagates to the second
#[inline(always)]
fn slide_up(ray: BB, occ: BB) -> BB {
    let (o0, o1) = (occ.0 & ray.0, occ.1 & ray.1);
    BB((o0 ^ o0.wrapping_sub(1)) & ray.0, (o1 ^ o1.wrapping_sub((o0 == 0) as u64)) & ray.1)
}
/// Attacks toward decreasing square index: up to the highest blocker. `| 1` stops at the end of the word when there is no piece
#[inline(always)]
fn slide_down(ray: BB, occ: BB) -> BB {
    let (o0, o1) = (occ.0 & ray.0, occ.1 & ray.1);
    let a1 = ray.1 & (u64::MAX << (63 - (o1 | 1).leading_zeros()));
    let a0 = ray.0 & (u64::MAX << (63 - (o0 | 1).leading_zeros()));
    BB(if o1 != 0 { 0 } else { a0 }, a1)
}
#[inline(always)]
pub fn slide(d: usize, sq: usize, occ: BB) -> BB {
    if d & 1 == 1 { slide_up(RAY[d][sq], occ) } else { slide_down(RAY[d][sq], occ) }
}
#[inline]
pub fn lance_attacks(c: usize, sq: usize, occ: BB) -> BB {
    slide(c, sq, occ)
}
#[inline]
pub fn rook_attacks(sq: usize, occ: BB) -> BB {
    slide(0, sq, occ) | slide(1, sq, occ) | slide(2, sq, occ) | slide(3, sq, occ)
}
#[inline]
pub fn bishop_attacks(sq: usize, occ: BB) -> BB {
    slide(4, sq, occ) | slide(5, sq, occ) | slide(6, sq, occ) | slide(7, sq, occ)
}
/// Squares between a and b (exclusive of both ends)
#[inline]
pub fn between(a: usize, b: usize) -> BB {
    let d = DIRECTION[a][b] as usize;
    if d == NO_DIR as usize { BB::ZERO } else { RAY[d][a] & RAY[d ^ 1][b] }
}
/// First piece hit going from sq in direction d
#[inline]
pub fn first_hit(d: usize, sq: usize, occ: BB) -> Option<usize> {
    let b = RAY[d][sq] & occ;
    if b.none() {
        None
    } else {
        Some(if d & 1 == 1 { b.first() } else { b.last() })
    }
}
