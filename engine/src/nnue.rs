//! NNUE. Inputs: pieces on board and in hand, plus pieces in the 7x7 area around each king (relative to that king).
//! Per perspective: inputs -> hidden layer H, SCReLU, output layer selected by the number of pieces in hand.
//! Only the inputs changed by each move are recorded, and applied together at evaluation time.
use crate::bb::*;
use crate::pos::Pos;
use crate::types::*;
use crate::util::Tbl;

pub const H: usize = 128;
const KZ: usize = 3;
const ZW: usize = 2 * KZ + 1;
const BOARD_FEATURES: usize = 2 * 14 * 81;
const HAND_FEATURES: usize = 38;
const ZONE_BASE: usize = BOARD_FEATURES + 2 * HAND_FEATURES;
const FEATURES: usize = ZONE_BASE + 2 * 28 * ZW * ZW;
/// 18 pawns, 4 each of lance/knight/silver/gold, 2 each of bishop/rook
const HAND_BASE: [usize; 8] = [0, 0, 18, 22, 26, 30, 34, 36];
/// Maximum number of inputs changed by one move (per perspective; a king move replaces the pieces around it)
const MAX_CHANGES: usize = 2 * ZW * ZW + 12;
const BUCKETS: usize = 8;
const QA: i32 = 1024;
const OUTPUT_SHIFT: u32 = 22;
const SCALE: i64 = 600;

const W_OFFSET: usize = 32;
const BIAS_OFFSET: usize = W_OFFSET + FEATURES * H * 2;
const OUT_W_OFFSET: usize = BIAS_OFFSET + H * 2;
const OUT_B_OFFSET: usize = OUT_W_OFFSET + BUCKETS * 2 * H * 2;
const NET_LEN: usize = OUT_B_OFFSET + BUCKETS * 4;

/// WASM SIMD adds and subtracts i16 four at a time as a 64-bit integer sum v_i 2^(16i)
/// (64-bit addition is correct up to carries between lanes, and cheaper than adding eight i16).
/// Lane i is recovered by adding the sign bit of the lane below it
const PACKED: bool = cfg!(all(target_arch = "wasm32", target_feature = "simd128"));

#[repr(C, align(16))]
struct Aligned<T>(T);

include!("unpack.rs");
const PACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/net.pack"));
const fn header(i: usize) -> usize {
    u32::from_le_bytes([PACK[i * 4], PACK[i * 4 + 1], PACK[i * 4 + 2], PACK[i * 4 + 3]]) as usize
}
const _: () = assert!(header(3) == NET_LEN);
const BUF_LEN: usize = header(0);
const PACK_AT: usize = header(1);
const PACK_LEN: usize = header(2);
// Compressed weights are placed at the end and expanded forward in place at startup. The zero front half is not stored in the WASM file
static mut NET: Aligned<[u8; BUF_LEN]> = Aligned({
    let mut t = [0u8; BUF_LEN];
    let mut i = 0;
    while i < PACK_LEN {
        t[PACK_AT + i] = PACK[16 + i];
        i += 1;
    }
    t
});
static INIT: std::sync::Once = std::sync::Once::new();

pub fn init() {
    INIT.call_once(|| unsafe {
        let buf = &mut *core::ptr::addr_of_mut!(NET.0);
        unpack_in_place(buf, PACK_AT, PACK_LEN, NET_LEN, &mut |_, _| {});
        assert!(&buf[..4] == b"KNQ2" && buf[4] as usize == H && buf[24] as usize == KZ);
        if PACKED {
            for w in buf[W_OFFSET..OUT_W_OFFSET].chunks_exact_mut(8) {
                let v = (0..4).fold(0i64, |s, i| s.wrapping_add((i16::from_le_bytes([w[2 * i], w[2 * i + 1]]) as i64) << (16 * i)));
                w.copy_from_slice(&v.to_le_bytes());
            }
        }
    });
}
#[inline(always)]
fn net() -> *const u8 {
    unsafe { core::ptr::addr_of!(NET.0) as *const u8 }
}
#[inline(always)]
fn weights(f: usize) -> *const i16 {
    debug_assert!(f < FEATURES);
    unsafe { net().add(W_OFFSET + f * H * 2) as *const i16 }
}
static OUT_W: Aligned<[i32; BUCKETS * 2 * H]> = Aligned({
    const RAW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/net.bin"));
    let mut t = [0i32; BUCKETS * 2 * H];
    let mut i = 0;
    while i < t.len() {
        t[i] = i16::from_le_bytes([RAW[OUT_W_OFFSET + 2 * i], RAW[OUT_W_OFFSET + 2 * i + 1]]) as i32;
        i += 1;
    }
    t
});

// ---- Input indices. Perspective 1 sees the board rotated 180 degrees with colors swapped ----
#[inline(always)]
fn board_feature(v: usize, c: usize, t: usize, sq: usize) -> usize {
    let sq = if v == 0 { sq } else { 80 - sq };
    ((c ^ v) * 14 + t - 1) * 81 + sq
}
#[inline(always)]
fn hand_feature(v: usize, c: usize, t: usize, k: usize) -> usize {
    BOARD_FEATURES + (c ^ v) * HAND_FEATURES + HAND_BASE[t] + k
}
/// Piece at offset o around king kc (offset as seen from perspective 0)
#[inline(always)]
fn zone_feature(v: usize, kc: usize, c: usize, t: usize, o: usize) -> usize {
    let o = if v == 0 { o } else { ZW * ZW - 1 - o };
    ZONE_BASE + ((kc ^ v) * 28 + (c ^ v) * 14 + t - 1) * ZW * ZW + o
}
/// ZONE_POS[sq][ksq]: offset of sq as seen from king ksq (-1 if outside the area)
static ZONE_POS: Tbl<Tbl<i8, 81>, 81> = Tbl(build!(81, Tbl<i8, 81>, Tbl([-1; 81]), s => Tbl(build!(81, i8, -1, k => {
    let df = file_of(s) as i32 - file_of(k) as i32;
    let dr = rank_of(s) as i32 - rank_of(k) as i32;
    if df.abs() <= KZ as i32 && dr.abs() <= KZ as i32 { ((dr + KZ as i32) * ZW as i32 + df + KZ as i32) as i8 } else { -1 }
}))));
static ZONE: Tbl<BB, 81> = Tbl(build!(81, BB, BB::ZERO, k => {
    let mut b = BB::ZERO;
    let mut s = 0;
    while s < 81 {
        if ZONE_POS.0[s].0[k] >= 0 {
            if s < 63 { b.0 |= 1 << s } else { b.1 |= 1 << (s - 63) }
        }
        s += 1;
    }
    b
}));

/// Hidden-layer values for one position, and the input changes from the previous position
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Acc {
    v: [[i16; H]; 2],
    ready: bool,
    len: [u8; 2],
    /// Changed input indices + 1 (negative for removed inputs)
    changes: [[i16; MAX_CHANGES]; 2],
}

/// Accs stacked along the sequence of positions
#[derive(Clone, Default)]
pub struct Accumulators(Vec<Acc>);

impl Accumulators {
    pub fn new(pos: &Pos) -> Accumulators {
        init();
        let mut a = Acc { v: [[0; H]; 2], ready: true, len: [0; 2], changes: [[0; MAX_CHANGES]; 2] };
        for v in 0..2 {
            full_refresh(pos, v, &mut a.v[v]);
        }
        let mut v = Vec::with_capacity(crate::search::MAX_PLY + 16);
        v.push(a);
        Accumulators(v)
    }

    /// Keep only the current position (after a game move; no going back)
    pub fn keep_last(&mut self) {
        self.update();
        let last = *self.0.last().unwrap();
        self.0.clear();
        self.0.push(last);
    }

    pub fn pop(&mut self) {
        self.0.pop();
    }

    /// Record the inputs changed by move m, from the board before m is played
    pub fn push(&mut self, m: Move, board: &Tbl<u8, 81>, hand: &Tbl<Tbl<u8, 8>, 2>, king: [usize; 2], us: usize, occ: BB) {
        self.0.reserve(1);
        let n = self.0.len();
        // SAFETY: writes the n-th reserved slot; v is not read until ready
        let a = unsafe { &mut *self.0.as_mut_ptr().add(n) };
        a.ready = false;
        a.len = [0; 2];
        let mut put = |f: &dyn Fn(usize) -> usize, sign: i16| {
            for v in 0..2 {
                a.changes[v][a.len[v] as usize] = sign * (f(v) as i16 + 1);
                a.len[v] += 1;
            }
        };
        let to = m.to();
        let t = m.piece();
        let after = m.piece_after();
        if m.is_drop() {
            let k = hand[us][t] as usize - 1;
            put(&|v| hand_feature(v, us, t, k), -1);
        } else {
            put(&|v| board_feature(v, us, t, m.from()), -1);
            if m.is_capture() {
                let c = m.captured();
                let k = hand[us][demote(c)] as usize;
                put(&|v| board_feature(v, 1 - us, c, to), -1);
                put(&|v| hand_feature(v, us, demote(c), k), 1);
            }
        }
        put(&|v| board_feature(v, us, after, to), 1);
        for kc in 0..2 {
            let ksq = king[kc];
            if kc == us && t == K && !m.is_drop() {
                for s in (ZONE[ksq] & occ).sqs() {
                    let (c, pt, o) = (board[s] as usize >> 4, board[s] as usize & 15, ZONE_POS[s][ksq] as usize);
                    put(&|v| zone_feature(v, kc, c, pt, o), -1);
                }
                for s in (ZONE[to] & ((occ ^ bit(m.from())) | bit(to))).sqs() {
                    let pc = if s == to { us << 4 | K } else { board[s] as usize };
                    let o = ZONE_POS[s][to] as usize;
                    put(&|v| zone_feature(v, kc, pc >> 4, pc & 15, o), 1);
                }
                continue;
            }
            if !m.is_drop() && ZONE_POS[m.from()][ksq] >= 0 {
                let o = ZONE_POS[m.from()][ksq] as usize;
                put(&|v| zone_feature(v, kc, us, t, o), -1);
            }
            if ZONE_POS[to][ksq] >= 0 {
                let o = ZONE_POS[to][ksq] as usize;
                if m.is_capture() {
                    put(&|v| zone_feature(v, kc, 1 - us, m.captured(), o), -1);
                }
                put(&|v| zone_feature(v, kc, us, after, o), 1);
            }
        }
        unsafe { self.0.set_len(n + 1) };
    }

    /// Apply the recorded changes in order, starting from an already computed position
    fn update(&mut self) {
        let n = self.0.len();
        let mut i = n - 1;
        while !self.0[i].ready {
            i -= 1;
        }
        for j in i + 1..n {
            let (done, rest) = self.0.split_at_mut(j);
            let (prev, a) = (&done[j - 1], &mut rest[0]);
            for v in 0..2 {
                // Only what is written is read, so no zero fill
                let mut sub = core::mem::MaybeUninit::<[*const i16; MAX_CHANGES]>::uninit();
                let mut add = core::mem::MaybeUninit::<[*const i16; MAX_CHANGES]>::uninit();
                let (sp, ap) = (sub.as_mut_ptr() as *mut *const i16, add.as_mut_ptr() as *mut *const i16);
                let (mut ns, mut na) = (0, 0);
                for &c in &a.changes[v][..a.len[v] as usize] {
                    let w = weights(c.unsigned_abs() as usize - 1);
                    unsafe {
                        if c < 0 {
                            sp.add(ns).write(w);
                            ns += 1;
                        } else {
                            ap.add(na).write(w);
                            na += 1;
                        }
                    }
                }
                unsafe { simd::apply(&prev.v[v], &mut a.v[v], core::slice::from_raw_parts(sp, ns), core::slice::from_raw_parts(ap, na)) };
            }
            a.ready = true;
        }
    }
}

fn add_weights(acc: &mut [i16; H], f: usize) {
    let w = weights(f);
    if PACKED {
        let (a, w) = (acc.as_mut_ptr() as *mut u64, w as *const u64);
        for k in 0..H / 4 {
            unsafe { a.add(k).write_unaligned(a.add(k).read_unaligned().wrapping_add(w.add(k).read_unaligned())) };
        }
    } else {
        for i in 0..H {
            acc[i] = acc[i].wrapping_add(unsafe { *w.add(i) });
        }
    }
}

fn full_refresh(pos: &Pos, v: usize, acc: &mut [i16; H]) {
    let bias = unsafe { net().add(BIAS_OFFSET) as *const i16 };
    for i in 0..H {
        acc[i] = unsafe { *bias.add(i) };
    }
    for sq in pos.occupied().sqs() {
        let (c, t) = (pos.board[sq] as usize >> 4, pos.piece_on(sq));
        add_weights(acc, board_feature(v, c, t, sq));
        for kc in 0..2 {
            let o = ZONE_POS[sq][pos.king[kc]];
            if o >= 0 {
                add_weights(acc, zone_feature(v, kc, c, t, o as usize));
            }
        }
    }
    for c in 0..2 {
        for t in P..=R {
            for k in 0..pos.hand[c][t] as usize {
                add_weights(acc, hand_feature(v, c, t, k));
            }
        }
    }
}

/// Evaluation from the side to move's view
pub fn evaluate(pos: &mut Pos) -> i32 {
    pos.nnue.update();
    let acc = pos.nnue.0.last().unwrap();
    #[cfg(debug_assertions)]
    {
        let mut fresh = [0i16; H];
        for v in 0..2 {
            full_refresh(pos, v, &mut fresh);
            assert!(fresh == acc.v[v], "incremental hidden-layer update mismatch");
        }
    }
    let bucket = (pos.hand_count() / 2).min(BUCKETS - 1);
    let w = unsafe { OUT_W.0.as_ptr().add(bucket * 2 * H) };
    let b = unsafe { (net().add(OUT_B_OFFSET + bucket * 4) as *const i32).read_unaligned() };
    let x = (simd::output(&acc.v[pos.side], &acc.v[1 - pos.side], w) as i64 + b as i64) * SCALE;
    // Division rounding toward zero (shifts, since 64-bit division is expensive in WASM)
    ((x + ((x >> 63) & ((1 << OUTPUT_SHIFT) - 1))) >> OUTPUT_SHIFT) as i32
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd {
    use super::*;
    use core::arch::wasm32::*;
    const LANES: usize = H / 8;
    /// Process the hidden layer 8 at a time. Written with explicit indices because the loop would not be unrolled
    macro_rules! unrolled {
        ($f:expr) => {{
            #[allow(unused_mut)]
            let mut f = $f;
            unrolled!(@ f; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
        }};
        (@ $f:ident; $($j:literal)*) => { $( if $j < LANES { $f($j); } )* };
    }
    #[inline(always)]
    unsafe fn load(p: *const i16, j: usize) -> v128 {
        v128_load(p.add(j * 8) as *const v128)
    }
    pub fn apply(prev: &[i16; H], out: &mut [i16; H], sub: &[*const i16], add: &[*const i16]) {
        let mut x = [i16x8_splat(0); LANES];
        unsafe {
            unrolled!(|j: usize| x[j] = load(prev.as_ptr(), j));
            for &w in sub {
                unrolled!(|j: usize| x[j] = i64x2_sub(x[j], load(w, j)));
            }
            for &w in add {
                unrolled!(|j: usize| x[j] = i64x2_add(x[j], load(w, j)));
            }
            unrolled!(|j: usize| v128_store(out.as_mut_ptr().add(j * 8) as *mut v128, x[j]));
        }
    }
    // v128.const is rebuilt inside the loop and is expensive, so load it from memory once
    static K: [v128; 4] = [i16x8(QA as i16, QA as i16, QA as i16, QA as i16, QA as i16, QA as i16, QA as i16, QA as i16), i32x4(64, 64, 64, 64), i32x4(0, 0, 0, 0), i16x8(0, 1, 1, 1, 0, 1, 1, 1)];
    /// Sum a(x) w, a(x) = (clamp(x, 0, QA)^2 + 64) >> 7
    pub fn output(us: &[i16; H], them: &[i16; H], w: *const i32) -> i32 {
        let [qa, round, zero, carry] = unsafe { [0, 1, 2, 3].map(|i| core::ptr::read_volatile(&K[i])) };
        let mut s = [zero; 4];
        let mut acc8 = |s0: usize, x: v128, w: *const i32| unsafe {
            let x = i16x8_add(x, v128_and(i64x2_shl(x, 1), carry));
            let x = i16x8_min(v128_and(i16x8_ge(x, zero), x), qa);
            let lo = i32x4_shr(i32x4_add(i32x4_extmul_low_i16x8(x, x), round), 7);
            let hi = i32x4_shr(i32x4_add(i32x4_extmul_high_i16x8(x, x), round), 7);
            s[s0] = i32x4_add(s[s0], i32x4_mul(lo, v128_load(w as *const v128)));
            s[s0 + 1] = i32x4_add(s[s0 + 1], i32x4_mul(hi, v128_load(w.add(4) as *const v128)));
        };
        unrolled!(|j: usize| unsafe {
            acc8(0, load(us.as_ptr(), j), w.add(j * 8));
            acc8(2, load(them.as_ptr(), j), w.add(H + j * 8));
        });
        let t = i32x4_add(i32x4_add(s[0], s[1]), i32x4_add(s[2], s[3]));
        i32x4_extract_lane::<0>(t) + i32x4_extract_lane::<1>(t) + i32x4_extract_lane::<2>(t) + i32x4_extract_lane::<3>(t)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod simd {
    use super::*;
    pub fn apply(prev: &[i16; H], out: &mut [i16; H], sub: &[*const i16], add: &[*const i16]) {
        for i in 0..H {
            let mut x = prev[i];
            for &w in sub {
                x = x.wrapping_sub(unsafe { *w.add(i) });
            }
            for &w in add {
                x = x.wrapping_add(unsafe { *w.add(i) });
            }
            out[i] = x;
        }
    }
    pub fn output(us: &[i16; H], them: &[i16; H], w: *const i32) -> i32 {
        let mut sum = 0;
        for (k, a) in [us, them].into_iter().enumerate() {
            for i in 0..H {
                let x = (a[i] as i32).clamp(0, QA) << 4;
                sum += ((x * x + (1 << 14)) >> 15) * unsafe { *w.add(k * H + i) };
            }
        }
        sum
    }
}
