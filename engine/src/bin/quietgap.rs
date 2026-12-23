// For filtering training data: runs quiescence search on each record's position and writes the difference from the static eval (i16; i16::MAX when in check)
// Usage: quietgap <input .rec> <output .gap>
// One .rec entry: board 81 bytes (square = rank * 9 + file, piece | 16 for White) / hand Black 7, White 7 / side 1 / rest
use kuroobi::bb::sq_of;
use kuroobi::pos::Pos;
use kuroobi::search::Search;
use std::io::{BufReader, BufWriter, Read, Write};

const REC: usize = 101;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut inp = BufReader::with_capacity(1 << 20, std::fs::File::open(&a[1]).unwrap());
    let mut out = BufWriter::with_capacity(1 << 20, std::fs::File::create(&a[2]).unwrap());
    let mut s = Search::new(Pos::start());
    s.silent = true;
    let mut r = [0u8; REC];
    let (mut n, mut bad, mut quiet, mut check) = (0u64, 0u64, 0u64, 0u64);
    while inp.read_exact(&mut r).is_ok() {
        n += 1;
        let mut board = [0u8; 81];
        for (i, &pc) in r[..81].iter().enumerate() {
            board[sq_of(i % 9, i / 9)] = pc;
        }
        let mut hand = [[0u8; 8]; 2];
        for c in 0..2 {
            hand[c][1..8].copy_from_slice(&r[81 + c * 7..88 + c * 7]);
        }
        let g = match Pos::from_board(&board, &hand, r[95] as usize) {
            Some(p) => {
                s.pos = p;
                match s.quiet_gap() {
                    i32::MAX => {
                        check += 1;
                        i16::MAX
                    }
                    g => {
                        quiet += (g == 0) as u64;
                        g.clamp(-32000, 32000) as i16
                    }
                }
            }
            None => {
                bad += 1;
                i16::MAX
            }
        };
        out.write_all(&g.to_le_bytes()).unwrap();
    }
    out.flush().unwrap();
    eprintln!("{}: positions {n} / zero gap {quiet} / in check {check} / invalid {bad}", a[1]);
}
