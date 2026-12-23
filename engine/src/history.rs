//! Move statistics (for ordering and pruning) and static evaluation correction
use crate::pos::Pos;
use crate::types::*;
use crate::util::UVec;

/// Side to move x piece x destination
const PIECE_TO: usize = 2 * 15 * 81;
const CONT_BITS: u32 = 14;
const CONT_SIZE: usize = 1 << CONT_BITS;
/// Continuation history value when there is no previous move (before the root or after a pass)
pub const CONT_NONE: i32 = -553;
const PAWN_ROWS: u32 = 7;
const CORR_BITS: u32 = 17;
pub const LOW_PLY: usize = 5;

#[inline(always)]
pub fn gravity(v: i32, bonus: i32, limit: i32) -> i32 {
    let b = bonus.clamp(-limit, limit);
    v + b - v * b.abs() / limit
}
#[inline(always)]
fn piece_to(side: usize, m: Move) -> usize {
    (side * 15 + m.piece()) * 81 + m.to()
}

/// Moves 1, 2, 3, 4 and 6 plies back (mover, piece, destination). None if absent
pub type Prev = [Option<u16>; 5];
const PREV_PLIES: [usize; 5] = [1, 2, 3, 4, 6];
pub fn prev_key(side: usize, m: Move) -> Option<u16> {
    (!m.is_none()).then(|| piece_to(side, m) as u16)
}
const CONT_MUL: u32 = 0x9E37_79B1;
#[inline(always)]
fn cont_slot(t: usize, prev: u16, m: Move) -> usize {
    let x = (prev as u32 * 1215 + (m.piece() * 81 + m.to()) as u32).wrapping_mul(CONT_MUL);
    t * CONT_SIZE + (x >> (32 - CONT_BITS)) as usize
}

/// Table row per previous move, for looking up continuation history of many moves at one node
/// ((prev * 1215 + move) * C = prev * 1215 * C + move * C, so the previous-move part is premultiplied)
pub struct ContRows {
    rows: [(usize, u32); 5],
    n: usize,
}
impl ContRows {
    pub fn new(prev: &Prev) -> ContRows {
        let mut r = ContRows { rows: [(0, 0); 5], n: 0 };
        for (t, k) in prev.iter().enumerate() {
            if let Some(k) = k {
                r.rows[r.n] = (t * CONT_SIZE, (*k as u32 * 1215).wrapping_mul(CONT_MUL));
                r.n += 1;
            }
        }
        r
    }
}
#[inline(always)]
fn capture_slot(side: usize, m: Move, threatened: bool) -> usize {
    (piece_to(side, m) * 2 + threatened as usize) * 8 + demote(m.captured())
}

pub struct CorrSlots {
    board: [usize; 4],
    cont: Option<[usize; 3]>,
}

pub struct History {
    main: UVec<i32>,
    low_ply: UVec<i16>,
    pawn: UVec<i16>,
    cont: UVec<i16>,
    capture: UVec<i16>,
    pub tt_move: i32,
    corr: UVec<i16>,
    cont_corr: UVec<i16>,
}

impl History {
    pub fn new() -> History {
        History {
            main: UVec(vec![-5; PIECE_TO]),
            low_ply: UVec(vec![105; LOW_PLY * PIECE_TO]),
            pawn: UVec(vec![-1292; (1 << PAWN_ROWS) * PIECE_TO]),
            cont: UVec(vec![CONT_NONE as i16; 5 * CONT_SIZE]),
            capture: UVec(vec![-731; PIECE_TO * 16]),
            tt_move: -40,
            corr: UVec(vec![-5; 4 << CORR_BITS]),
            cont_corr: UVec(vec![5; 1 << CORR_BITS]),
        }
    }
    pub fn new_search(&mut self) {
        self.main.iter_mut().for_each(|h| *h = *h * 720 / 1024);
        self.low_ply.fill(105);
    }

    /// Pawn history row selected by the pawn structure (pawn squares of both sides)
    pub fn pawn_row(pos: &Pos) -> usize {
        let (p0, p1) = (pos.pieces(0, P), pos.pieces(1, P));
        let h = p0.0 ^ p0.1.rotate_left(17) ^ p1.0.rotate_left(31).wrapping_mul(3) ^ p1.1.rotate_left(47).wrapping_mul(5);
        (h.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - PAWN_ROWS)) as usize * PIECE_TO
    }

    #[inline(always)]
    pub fn main(&self, side: usize, m: Move) -> i32 {
        self.main[piece_to(side, m)]
    }
    #[inline(always)]
    pub fn pawn(&self, row: usize, side: usize, m: Move) -> i32 {
        self.pawn[row + piece_to(side, m)] as i32
    }
    #[inline(always)]
    pub fn low_ply(&self, ply: usize, side: usize, m: Move) -> i32 {
        self.low_ply[ply * PIECE_TO + piece_to(side, m)] as i32
    }
    #[inline(always)]
    pub fn capture(&self, side: usize, m: Move, threatened: bool) -> i32 {
        self.capture[capture_slot(side, m, threatened)] as i32
    }
    #[inline(always)]
    pub fn cont(&self, t: usize, prev: &Prev, m: Move) -> i32 {
        prev[t].map_or(CONT_NONE, |k| self.cont[cont_slot(t, k, m)] as i32)
    }
    /// Sum of the 5 continuation histories (for ordering)
    #[inline(always)]
    pub fn cont_sum(&self, rows: &ContRows, m: Move) -> i32 {
        let mc = ((m.piece() * 81 + m.to()) as u32).wrapping_mul(CONT_MUL);
        let mut v = CONT_NONE * (5 - rows.n as i32);
        for &(base, kc) in &rows.rows[..rows.n] {
            v += self.cont[base + (kc.wrapping_add(mc) >> (32 - CONT_BITS)) as usize] as i32;
        }
        v
    }

    pub fn add_main(&mut self, side: usize, m: Move, bonus: i32) {
        let h = &mut self.main[piece_to(side, m)];
        *h = gravity(*h, bonus, 7183);
    }
    pub fn add_pawn(&mut self, row: usize, side: usize, m: Move, bonus: i32) {
        let h = &mut self.pawn[row + piece_to(side, m)];
        *h = gravity(*h as i32, bonus, 8192) as i16;
    }
    pub fn add_capture(&mut self, side: usize, m: Move, threatened: bool, bonus: i32) {
        let h = &mut self.capture[capture_slot(side, m, threatened)];
        *h = gravity(*h as i32, bonus, 10692) as i16;
    }
    pub fn add_tt_move(&mut self, bonus: i32) {
        self.tt_move = gravity(self.tt_move, bonus, 8192);
    }
    /// When in check, update only the tables up to 2 plies back
    pub fn add_cont(&mut self, prev: &Prev, m: Move, bonus: i32, in_check: bool) {
        const W: [i32; 5] = [511, 345, 151, 257, 203];
        const MULT: [i32; 6] = [95, 98, 113, 108, 123, 119];
        let mut positive = 0;
        for t in 0..if in_check { 2 } else { 5 } {
            if let Some(k) = prev[t] {
                let h = &mut self.cont[cont_slot(t, k, m)];
                positive += (*h > 0) as usize;
                let b = bonus * W[t] * MULT[positive] / 65536 + if PREV_PLIES[t] == 1 { 73 } else { 0 };
                *h = gravity(*h as i32, b, 30000) as i16;
            }
        }
    }
    pub fn add_quiet(&mut self, side: usize, prev: &Prev, m: Move, bonus: i32, ply: usize, in_check: bool, pawn_row: usize) {
        self.add_main(side, m, bonus);
        if ply < LOW_PLY {
            let h = &mut self.low_ply[ply * PIECE_TO + piece_to(side, m)];
            *h = gravity(*h as i32, bonus * 734 / 1024, 7183) as i16;
        }
        self.add_cont(prev, m, bonus * 795 / 1024, in_check);
        self.add_pawn(pawn_row, side, m, bonus * if bonus > -5 { 1056 } else { 423 } / 1024);
    }

    pub fn corr_slots(pos: &Pos, prev: &Prev) -> CorrSlots {
        let mask = (1 << CORR_BITS) - 1;
        let board = core::array::from_fn(|j| ((pos.part_keys[j] ^ pos.side as u64) & mask) as usize * 4 + j);
        let last = pos.last_move();
        let cont = (!last.is_none()).then(|| {
            let pc = pos.board[last.to()] as usize;
            let now = ((pc >> 4) * 15 + (pc & 15)) * 81 + last.to();
            let slot = |k: Option<u16>| {
                let x = (k.map_or(u64::MAX, |k| k as u64)).wrapping_mul(2430).wrapping_add(now as u64 + 0x51);
                (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - CORR_BITS)) as usize
            };
            [slot(prev[1]), slot(prev[3]), slot(prev[4])]
        });
        CorrSlots { board, cont }
    }
    /// Correction added to the static evaluation (scaled by 131072)
    pub fn correction(&self, s: &CorrSlots) -> i32 {
        let c = |i: usize| self.corr[s.board[i]] as i32;
        let cont = s.cont.map_or(76511, |k| 8335 * self.cont_corr[k[0]] as i32 + 8337 * self.cont_corr[k[1]] as i32 + 6237 * self.cont_corr[k[2]] as i32);
        14120 * c(0) + 9650 * c(1) + 12401 * (c(2) + c(3)) + cont
    }
    pub fn add_correction(&mut self, s: &CorrSlots, bonus: i32) {
        for (j, w) in [128, 144, 179, 179].into_iter().enumerate() {
            let v = &mut self.corr[s.board[j]];
            *v = gravity(*v as i32, bonus * w / 128, 1024) as i16;
        }
        if let Some(k) = s.cont {
            for (j, w) in [124, 70, 32].into_iter().enumerate() {
                let v = &mut self.cont_corr[k[j]];
                *v = gravity(*v as i32, bonus * w / 128, 1024) as i16;
            }
        }
    }
}
