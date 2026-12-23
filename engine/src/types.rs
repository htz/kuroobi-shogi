//! Pieces and moves
use crate::bb::{file_of, rank_of, sq_of};
use crate::util::Tbl;

pub const P: usize = 1;
pub const L: usize = 2;
pub const N: usize = 3;
pub const S: usize = 4;
pub const G: usize = 5;
pub const B: usize = 6;
pub const R: usize = 7;
pub const K: usize = 8;
pub const PRO_P: usize = 9;
pub const PRO_L: usize = 10;
pub const PRO_N: usize = 11;
pub const PRO_S: usize = 12;
pub const HORSE: usize = 13;
pub const DRAGON: usize = 14;

pub const PIECE_CHARS: &[u8; 8] = b"PLNSGBRK";

#[inline(always)]
pub fn promote(t: usize) -> usize {
    match t {
        B => HORSE,
        R => DRAGON,
        _ => t + 8,
    }
}
#[inline(always)]
pub fn demote(t: usize) -> usize {
    match t {
        HORSE => B,
        DRAGON => R,
        PRO_P..=PRO_S => t - 8,
        _ => t,
    }
}
#[inline(always)]
pub fn promotable(t: usize) -> bool {
    t <= R && t != G
}

/// Piece values (a guide for move ordering and pruning)
pub const VALUE: Tbl<i32, 15> = Tbl([0, 90, 315, 405, 495, 540, 855, 990, 0, 540, 540, 540, 540, 945, 1395]);
/// Values used for static exchange evaluation
pub const SEE_VALUE: Tbl<i32, 15> = Tbl([0, 100, 330, 420, 530, 580, 900, 1050, 20000, 580, 580, 580, 580, 1100, 1400]);

/// A move. The low 16 bits (to 7, from 7 (81 + piece for drops), promotion 1) identify the move,
/// and the bits above hold the moving piece and the captured piece
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Move(pub u32);

impl Move {
    pub const NONE: Move = Move(0);
    #[inline(always)]
    pub fn new(from: usize, to: usize, promote: bool, piece: usize, captured: usize) -> Move {
        Move(to as u32 | (from as u32) << 7 | (promote as u32) << 14 | (piece as u32) << 16 | (captured as u32) << 20)
    }
    #[inline(always)]
    pub fn drop(piece: usize, to: usize) -> Move {
        Move(to as u32 | ((81 + piece) as u32) << 7 | (piece as u32) << 16)
    }
    #[inline(always)]
    pub fn to(self) -> usize {
        (self.0 & 127) as usize
    }
    #[inline(always)]
    pub fn from(self) -> usize {
        ((self.0 >> 7) & 127) as usize
    }
    #[inline(always)]
    pub fn is_drop(self) -> bool {
        self.from() >= 81
    }
    #[inline(always)]
    pub fn is_promotion(self) -> bool {
        self.0 & (1 << 14) != 0
    }
    /// Moving piece (before promotion)
    #[inline(always)]
    pub fn piece(self) -> usize {
        ((self.0 >> 16) & 15) as usize
    }
    /// Piece after the move
    #[inline(always)]
    pub fn piece_after(self) -> usize {
        if self.is_promotion() { promote(self.piece()) } else { self.piece() }
    }
    #[inline(always)]
    pub fn captured(self) -> usize {
        ((self.0 >> 20) & 15) as usize
    }
    #[inline(always)]
    pub fn is_capture(self) -> bool {
        self.captured() != 0
    }
    #[inline(always)]
    pub fn m16(self) -> u16 {
        self.0 as u16
    }
    #[inline(always)]
    pub fn is_none(self) -> bool {
        self.0 == 0
    }
    pub fn usi(self) -> String {
        if self.is_drop() {
            format!("{}*{}", PIECE_CHARS[self.piece() - 1] as char, square_name(self.to()))
        } else {
            format!("{}{}{}", square_name(self.from()), square_name(self.to()), if self.is_promotion() { "+" } else { "" })
        }
    }
}

pub fn square_name(sq: usize) -> String {
    format!("{}{}", file_of(sq) + 1, (b'a' + rank_of(sq) as u8) as char)
}
pub fn parse_square(file: u8, rank: u8) -> Option<usize> {
    ((b'1'..=b'9').contains(&file) && (b'a'..=b'i').contains(&rank)).then(|| sq_of((file - b'1') as usize, (rank - b'a') as usize))
}
