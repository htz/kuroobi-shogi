//! Static evaluation (from the side to move's view): NNUE plus closeness to an entering-king declaration for kings in the enemy camp
use crate::bb::PROMOTION_ZONE;
use crate::pos::Pos;

pub fn evaluate(pos: &mut Pos) -> i32 {
    let mut v = crate::nnue::evaluate(pos);
    for c in 0..2 {
        if PROMOTION_ZONE[c].has(pos.king[c]) {
            let (points, pieces) = pos.entering(c);
            let s = 40 * pieces.min(10) + 5 * points.min(28 - c as i32);
            v += if c == pos.side { s } else { -s };
        }
    }
    v
}
