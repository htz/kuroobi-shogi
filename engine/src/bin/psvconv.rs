// Converts PackedSfenValue (40 bytes) into 101-byte training records (.rec)
// Usage: psvconv <input.bin> <output.rec>
// Input: PackedSfen 32 bytes (side 1 bit, Black king 7 bits, White king 7 bits, Huffman codes for board pieces (excluding kings), hand) /
//        score i16 (side to move) / move u16 / ply u16 / result i8 (side to move: win 1, loss -1, draw 0) / padding 1
// Output: board 81 (square = rank * 9 + file, piece | 16 for White) / hand Black 7, White 7 / side 1 / score i16 / ply u16 / result i8
// Skipped: |score| >= 3000, best move is a capture or promotion (non-quiet position), positions that fail to decode
use std::io::{BufReader, BufWriter, Read, Write};

struct Bits<'a> {
    d: &'a [u8],
    cur: usize,
}
impl Bits<'_> {
    fn bit(&mut self) -> u32 {
        let b = (self.d[self.cur >> 3] >> (self.cur & 7)) & 1;
        self.cur += 1;
        b as u32
    }
    fn bits(&mut self, n: usize) -> u32 {
        (0..n).fold(0, |v, i| v | self.bit() << i)
    }
}

/// Input piece type (pawn 1 lance 2 knight 3 silver 4 bishop 5 rook 6 gold 7) -> .rec piece type (pawn 1 lance 2 knight 3 silver 4 gold 5 bishop 6 rook 7)
const KIND: [u8; 8] = [0, 1, 2, 3, 4, 6, 7, 5];
/// .rec piece type -> promoted piece (pawn 9 lance 10 knight 11 silver 12 horse 13 dragon 14)
const PROMOTED: [u8; 8] = [0, 9, 10, 11, 12, 0, 13, 14];

/// Input square (file * 9 + rank) -> .rec square (rank * 9 + file)
fn rec_sq(s: u32) -> usize {
    ((s / 9) + 9 * (s % 9)) as usize
}

/// Reads a piece type (input encoding). Board pieces are read after their leading 1, and hand pieces omit the leading 1, so both share the same remaining code
fn read_kind(b: &mut Bits) -> u32 {
    if b.bit() == 0 {
        return 1;
    }
    if b.bit() == 0 {
        return if b.bit() == 0 { 2 } else { 3 };
    }
    if b.bit() == 0 {
        return 4;
    }
    if b.bit() == 0 {
        return 7;
    }
    if b.bit() == 0 { 5 } else { 6 }
}

/// Converts one entry to .rec. Returns false if the position is skipped
fn convert(r: &[u8; 40], out: &mut [u8; 101]) -> bool {
    if !decode(r, out) {
        return false;
    }
    // Skip positions whose best move captures or promotes (drop is bit14, promotion is bit15)
    let mv = u16::from_le_bytes([r[34], r[35]]);
    let is_drop = mv & 0x4000 != 0;
    let is_promote = mv & 0x8000 != 0;
    !(is_promote || (!is_drop && out[rec_sq((mv & 127) as u32)] != 0))
}

fn decode(r: &[u8; 40], out: &mut [u8; 101]) -> bool {
    let mut b = Bits { d: &r[..32], cur: 0 };
    let side = b.bit();
    let k0 = b.bits(7);
    let k1 = b.bits(7);
    if k0 >= 81 || k1 >= 81 || k0 == k1 {
        return false;
    }
    *out = [0; 101];
    out[rec_sq(k0)] = 8;
    out[rec_sq(k1)] = 8 | 16;
    for s in 0..81u32 {
        if s == k0 || s == k1 {
            continue;
        }
        if b.cur >= 256 {
            return false;
        }
        if b.bit() == 0 {
            continue;
        }
        let kind = read_kind(&mut b) as usize;
        let promoted = kind != 7 && b.bit() != 0;
        let color = b.bit() as u8;
        let t = if promoted { PROMOTED[KIND[kind] as usize] } else { KIND[kind] };
        if t == 0 {
            return false;
        }
        out[rec_sq(s)] = t | color << 4;
    }
    // The rest is the hand (skip the promotion bit for everything except gold)
    while b.cur < 256 {
        let kind = read_kind(&mut b) as usize;
        if kind != 7 {
            if b.cur >= 256 {
                return false;
            }
            b.bit();
        }
        if b.cur >= 256 {
            return false;
        }
        let color = b.bit() as usize;
        out[81 + color * 7 + KIND[kind] as usize - 1] += 1;
    }
    if b.cur != 256 {
        return false;
    }
    let on_board = out[..81].iter().filter(|&&x| x != 0).count();
    let in_hand: usize = out[81..95].iter().map(|&x| x as usize).sum();
    if on_board + in_hand != 40 {
        return false;
    }
    let score = i16::from_le_bytes([r[32], r[33]]);
    let ply = u16::from_le_bytes([r[36], r[37]]);
    let result = r[38] as i8;
    if score.unsigned_abs() >= 3000 || !(-1..=1).contains(&result) {
        return false;
    }
    out[95] = side as u8;
    out[96..98].copy_from_slice(&score.to_le_bytes());
    out[98..100].copy_from_slice(&ply.to_le_bytes());
    out[100] = result as u8;
    true
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut inp = BufReader::with_capacity(1 << 20, std::fs::File::open(&a[1]).unwrap());
    let mut out = BufWriter::with_capacity(1 << 20, std::fs::File::create(&a[2]).unwrap());
    let (mut n, mut kept) = (0u64, 0u64);
    let mut r = [0u8; 40];
    let mut o = [0u8; 101];
    let mut results = [0u64; 3];
    while inp.read_exact(&mut r).is_ok() {
        n += 1;
        if convert(&r, &mut o) {
            kept += 1;
            results[(o[100] as i8 + 1) as usize] += 1;
            out.write_all(&o).unwrap();
        }
    }
    out.flush().unwrap();
    eprintln!("input {n} / output {kept} / skipped {} / side to move: loss {} draw {} win {}", n - kept, results[0], results[1], results[2]);
}
