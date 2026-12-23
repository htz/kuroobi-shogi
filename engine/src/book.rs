//! Opening book: candidate moves and weights per position (`book/book.bin`). On a hit, picks one move with probability proportional to its weight
use crate::bb::sq_of;
use crate::pos::Pos;
use crate::types::Move;

/// "KBK1" + count u32 + count x (upper 32 bits of position key u32, move u16, weight u16), sorted by key.
/// Move squares are encoded as rank * 9 + file
static BOOK: &[u8] = include_bytes!("../../book/book.bin");

fn entry(i: usize) -> (u32, u16, u16) {
    let e = &BOOK[8 + i * 8..16 + i * 8];
    (u32::from_le_bytes([e[0], e[1], e[2], e[3]]), u16::from_le_bytes([e[4], e[5]]), u16::from_le_bytes([e[6], e[7]]))
}

fn convert(m16: u16) -> u16 {
    let sq = |s: u16| if s < 81 { sq_of((s % 9) as usize, (s / 9) as usize) as u16 } else { s };
    sq(m16 & 127) | sq(m16 >> 7 & 127) << 7 | (m16 & 0xC000)
}

/// seed is a random seed that changes per game
pub fn probe(pos: &Pos, seed: u64) -> Option<Move> {
    if BOOK.len() < 8 || &BOOK[..4] != b"KBK1" {
        return None;
    }
    let n = (u32::from_le_bytes([BOOK[4], BOOK[5], BOOK[6], BOOK[7]]) as usize).min((BOOK.len() - 8) / 8);
    let key = (pos.key >> 32) as u32;
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if entry(mid).0 < key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let end = (lo..n).find(|&i| entry(i).0 != key).unwrap_or(n);
    let total: u64 = (lo..end).map(|i| entry(i).2 as u64).sum();
    if total == 0 {
        return None;
    }
    let h = (seed ^ pos.key).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut r = ((h >> 32) * total) >> 32;
    for i in lo..end {
        let (_, m16, w) = entry(i);
        if r < w as u64 {
            // Never return an illegal move, even for a different position whose key happens to collide
            return pos.validate(convert(m16));
        }
        r -= w as u64;
    }
    None
}
