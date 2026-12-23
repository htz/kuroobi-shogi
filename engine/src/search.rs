//! Search: PVS with iterative deepening and aspiration windows, plus quiescence search
use crate::bb::*;
use crate::eval::evaluate;
use crate::history::{prev_key, History, Prev};
use crate::mate::Solver;
use crate::movegen::*;
use crate::pos::Pos;
use crate::tt::*;
use crate::types::*;
use crate::util::UVec;
use std::io::Write;
use std::time::{Duration, Instant};

pub const MATE: i32 = 30_000;
pub const INF: i32 = 31_000;
pub const MAX_PLY: usize = 48;
/// Values with a larger absolute value than this are mates
pub const MATE_BOUND: i32 = MATE - 200;
/// Value of a superior/inferior position and of a repetition by perpetual check
const SUPERIOR: i32 = 25_000;
/// When winning, spend this share of the time on a mate search first
const MATE_SHARE: f64 = 0.5;
const MATE_MIN_SCORE: i32 = 500;
/// Padding before the move record, so moves before the root can be referenced
const OFF: usize = 7;

#[inline]
fn to_tt(v: i32, ply: usize) -> i32 {
    if v >= MATE_BOUND { v + ply as i32 } else if v <= -MATE_BOUND { v - ply as i32 } else { v }
}
#[inline]
fn from_tt(v: i32, ply: usize) -> i32 {
    if v >= MATE_BOUND { v - ply as i32 } else if v <= -MATE_BOUND { v + ply as i32 } else { v }
}

/// One ply of the move record during search
#[derive(Clone, Copy, Default)]
struct Frame {
    /// Continuation history key of the move played at this node (None for a pass or before the root)
    key: Option<u16>,
    excluded: Move,
    /// At a node in check, inherits the value from 2 plies earlier
    static_eval: i32,
    in_check: bool,
    tt_pv: bool,
    tt_hit: bool,
    move_count: i32,
    cutoff_cnt: i32,
    stat: i32,
    reduction: i32,
    null_fail_highs: i32,
    follow_pv: bool,
    /// Whether the move captured a piece on a square the opponent attacks
    capture_threatened: bool,
}

struct RootStat {
    mv: Move,
    nodes: u64,
    /// Moving average of the value (-INF if none yet)
    avg: i32,
    /// Moving average of v|v|
    avg_sq: i64,
}

pub struct Search {
    pub pos: Pos,
    tt: TT,
    pub(crate) hist: History,
    pub(crate) moves: UVec<SMove>,
    stack: UVec<Frame>,
    threats: UVec<(u64, BB)>,
    pv: UVec<[Move; MAX_PLY + 1]>,
    pv_len: UVec<usize>,
    root_pv: Vec<Move>,
    last_pv: Vec<Move>,
    root_best: Move,
    root_stats: Vec<RootStat>,
    pub root_score: i32,
    root_depth: i32,
    /// Length of the move record at the root position
    root_len: usize,
    /// The move record before this index may contain passes
    null_floor: usize,
    /// Root and pre-root positions that may occur for the fourth time during search
    rep_pre: Option<Vec<u64>>,
    nmp_min_ply: i32,
    reductions: UVec<i32>,
    pub nodes: u64,
    deadline: Instant,
    stop: bool,
    pub seed: u64,
    pub max_depth: i32,
    pub silent: bool,
    mate: Solver,
}

impl Search {
    pub fn new(pos: Pos) -> Search {
        Search {
            pos,
            tt: TT::new(),
            hist: History::new(),
            moves: UVec(Vec::with_capacity(MAX_PLY * MAX_MOVES)),
            stack: UVec(vec![Frame::default(); MAX_PLY + OFF + 3]),
            threats: UVec(vec![(0, BB::ZERO); MAX_PLY + 1]),
            pv: UVec(vec![[Move::NONE; MAX_PLY + 1]; MAX_PLY + 2]),
            pv_len: UVec(vec![0; MAX_PLY + 2]),
            root_pv: Vec::new(),
            last_pv: Vec::new(),
            root_best: Move::NONE,
            root_stats: Vec::new(),
            root_score: 0,
            root_depth: 0,
            root_len: 0,
            null_floor: 0,
            rep_pre: None,
            nmp_min_ply: 0,
            reductions: UVec((0..1024).map(|i| if i == 0 { 0 } else { (2872.0 / 128.0 * (i as f64).ln()) as i32 }).collect()),
            nodes: 0,
            deadline: Instant::now(),
            stop: false,
            seed: 0,
            max_depth: MAX_PLY as i32,
            silent: false,
            mate: Solver::new(),
        }
    }

    #[inline(always)]
    fn fr(&self, ply: usize) -> &Frame {
        &self.stack[ply + OFF]
    }
    #[inline(always)]
    fn fr_mut(&mut self, ply: usize) -> &mut Frame {
        &mut self.stack[ply + OFF]
    }
    /// Moves 1, 2, 3, 4 and 6 plies before the node at ply
    pub(crate) fn prev(&self, ply: usize) -> Prev {
        let k = |b: usize| self.stack[ply + OFF - b].key;
        [k(1), k(2), k(3), k(4), k(6)]
    }

    /// Squares attacked by opponent pieces (king included), seeing through the side to move's king
    pub(crate) fn threats(&mut self, ply: usize) -> BB {
        let key = self.pos.key;
        if self.threats[ply].0 == key {
            return self.threats[ply].1;
        }
        let pos = &self.pos;
        let them = 1 - pos.side;
        let occ = pos.occupied() & !bit(pos.king[pos.side]);
        let all = pos.attacks_by_class(them, occ).iter().fold(KING[pos.king[them]], |a, &b| a | b);
        self.threats[ply] = (key, all);
        all
    }

    /// Noise added to quiescence evaluations (-3..=3). Changes per game; the same for the same position
    fn noise(&self) -> i32 {
        let h = (self.pos.key ^ self.seed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 60) % 7) as i32 - 3
    }

    #[inline]
    fn count_node(&mut self) {
        self.nodes += 1;
        if self.nodes & 255 == 0 && Instant::now() >= self.deadline {
            self.stop = true;
        }
    }

    fn do_move(&mut self, ply: usize, m: Move) {
        self.fr_mut(ply).key = prev_key(self.pos.side, m);
        self.pos.do_move(m);
    }

    /// The value if this is a repetition or a superior/inferior position.
    /// Scans positions with the same side to move, 4 or more plies back (up to 32, after any pass), newest first, and decides by the first with the same board
    fn repetition(&self, ply: usize) -> Option<i32> {
        let st = &self.pos.history;
        let n = st.len();
        let mut low = n.saturating_sub(32).max(self.null_floor);
        // Positions before the root count only when they would make a fourth occurrence
        if !self.rep_pre.as_ref().map_or(true, |v| v.contains(&self.pos.key)) {
            low = low.max((n + 1).saturating_sub(ply));
        }
        if n < low + 4 {
            return None;
        }
        let board_key = self.pos.board_key();
        let hand = self.pos.hand_word(self.pos.side);
        const HI: u64 = 0x8080_8080_8080_8080;
        // Whether a's pieces in hand are at least b's for every piece type
        let covers = |a: u64, b: u64| ((a | HI) - b) & HI == HI;
        let mut j = n - 4;
        loop {
            let s = &st[j];
            if s.board_key == board_key {
                let in_tree = n - j < ply;
                if s.hand == hand {
                    if !in_tree && !self.fourth_repetition(s.key, j) {
                        return None;
                    }
                    break;
                }
                if covers(hand, s.hand) {
                    return in_tree.then_some(SUPERIOR);
                }
                if covers(s.hand, hand) {
                    return in_tree.then_some(-SUPERIOR);
                }
            }
            if j < low + 2 {
                return None;
            }
            j -= 2;
        }
        let checked_all = |from: usize, now: bool| now && (from..n).step_by(2).all(|k| st[k].checkers.any());
        if checked_all(j + 2, self.pos.in_check()) {
            return Some(SUPERIOR);
        }
        if checked_all(j + 1, true) {
            return Some(-SUPERIOR);
        }
        Some((self.nodes & 2) as i32 - 1)
    }

    /// Whether the position history[j] (key) occurs twice more before it, each within 32 plies of the next
    fn fourth_repetition(&self, key: u64, j: usize) -> bool {
        let st = &self.pos.history;
        let mut cur = j;
        for _ in 0..2 {
            let low = cur.saturating_sub(32).max(self.null_floor);
            if cur < low + 4 {
                return false;
            }
            let mut k = cur - 4;
            while st[k].key != key {
                if k < low + 2 {
                    return false;
                }
                k -= 2;
            }
            cur = k;
        }
        true
    }

    fn qsearch(&mut self, mut alpha: i32, beta: i32, ply: usize, qdepth: i32) -> i32 {
        self.count_node();
        if self.stop {
            return 0;
        }
        let pv = beta - alpha > 1;
        let in_check = self.pos.in_check();
        if ply >= MAX_PLY || (in_check && qdepth >= 6) {
            return evaluate(&mut self.pos);
        }
        if let Some(v) = self.repetition(ply) {
            return v;
        }
        let key = self.pos.key;
        let (idx, e, hit) = self.tt.probe(key);
        let tt_value = from_tt(e.value as i32, ply);
        let tt_valid = hit && e.bound() != 0;
        if tt_valid && !pv && (e.bound() == EXACT || (e.bound() == LOWER && tt_value >= beta) || (e.bound() == UPPER && tt_value <= alpha)) {
            return tt_value;
        }
        let tt_m16 = if hit { e.mv } else { 0 };
        if tt_m16 == 0 && self.pos.can_declare_win() {
            return MATE - ply as i32 - 1;
        }
        if !hit && !in_check && crate::mate::mate1(&self.pos).is_some() {
            return MATE - ply as i32 - 1;
        }
        let mut raw_eval = 0;
        let mut best = -INF;
        let mut fut_base = -INF;
        if !in_check {
            raw_eval = if hit { e.eval as i32 } else { evaluate(&mut self.pos) };
            let slots = History::corr_slots(&self.pos, &self.prev(ply));
            let static_eval = (raw_eval + self.hist.correction(&slots) / 131072).clamp(-MATE_BOUND + 1, MATE_BOUND - 1) + self.noise();
            best = static_eval;
            if tt_valid && tt_value.abs() < MATE_BOUND && e.bound() & if tt_value > best { LOWER } else { UPPER } != 0 {
                best = tt_value;
            }
            if best >= beta {
                if !hit {
                    self.tt.store(idx, key, 0, false, 0, DEPTH_NONE, 0, raw_eval);
                }
                return (441 * best + 583 * beta) / 1024;
            }
            alpha = alpha.max(best);
            fut_base = static_eval + 316;
        }

        let start = self.moves.len();
        if in_check {
            generate(&self.pos, Gen::Evasions, false, &mut self.moves);
            let us = self.pos.side;
            for sm in &mut self.moves.0[start..] {
                let m = sm.mv;
                sm.score = if m.is_capture() { 1_000_000 + SEE_VALUE[m.captured()] * 16 - SEE_VALUE[m.piece()] / 8 } else { self.hist.main(us, m) };
            }
        } else {
            generate(&self.pos, Gen::CapturesAndPawnPromotions, false, &mut self.moves);
            for sm in &mut self.moves.0[start..] {
                let m = sm.mv;
                sm.score = SEE_VALUE[m.captured()] * 16 - SEE_VALUE[m.piece()] / 8 + 800 * m.is_promotion() as i32;
            }
        }
        let end = self.moves.len();
        if tt_m16 != 0 {
            if let Some(sm) = self.moves.0[start..].iter_mut().find(|s| s.mv.m16() == tt_m16) {
                sm.score += 10_000_000;
            }
        }
        let last_to = self.pos.last_move();
        let last_to = if last_to.is_none() { usize::MAX } else { last_to.to() };
        let mut best_m16 = 0;
        let mut move_count = 0;
        for cur in start..end {
            self.select_best(cur, end);
            let m = self.moves[cur].mv;
            move_count += 1;
            if best > -MATE_BOUND {
                if !self.pos.gives_check(m) && m.to() != last_to {
                    if move_count > 2 {
                        continue;
                    }
                    let futility = fut_base + SEE_VALUE[m.captured()].min(2000);
                    if futility <= alpha {
                        best = best.max(futility);
                        continue;
                    }
                    if !self.pos.see_ge(m, alpha - fut_base) {
                        best = best.max(alpha.min(fut_base));
                        continue;
                    }
                }
                if !self.pos.see_ge(m, -74) {
                    continue;
                }
            }
            self.do_move(ply, m);
            let v = -self.qsearch(-beta, -alpha, ply + 1, qdepth + 1);
            self.pos.undo_move();
            if self.stop {
                self.moves.truncate(start);
                return 0;
            }
            if v > best {
                best = v;
                if v > alpha {
                    alpha = v;
                    best_m16 = m.m16();
                    if v >= beta {
                        break;
                    }
                }
            }
        }
        self.moves.truncate(start);
        if in_check && end == start {
            return -MATE + ply as i32;
        }
        if best.abs() < MATE_BOUND && best > beta {
            best = (482 * best + 542 * beta) / 1024;
        }
        let bound = if best >= beta { LOWER } else { UPPER };
        self.tt.store(idx, key, to_tt(best, ply), hit && e.is_pv(), bound, 0, best_m16, raw_eval);
        best
    }

    fn search(&mut self, mut depth: i32, ply: usize, mut alpha: i32, mut beta: i32, cut: bool) -> i32 {
        let pv = beta - alpha > 1;
        let root = ply == 0;
        let all_node = !pv && !cut;
        self.pv_len[ply] = 0;
        let follow_pv = root || {
            let parent = self.fr(ply - 1).follow_pv;
            let last = self.pos.last_move();
            parent && self.last_pv.get(ply - 1) == Some(&last)
        };
        self.fr_mut(ply).follow_pv = follow_pv;
        if !root {
            if let Some(v) = self.repetition(ply) {
                return v;
            }
        }
        if depth <= 0 || ply >= MAX_PLY {
            return self.qsearch(alpha, beta, ply, 0);
        }
        self.count_node();
        if self.stop {
            return 0;
        }
        if !root {
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let in_check = self.pos.in_check();
        let us = self.pos.side;
        let excluded = self.fr(ply).excluded;
        let key = self.pos.key;
        let (idx, e, hit) = self.tt.probe(key);
        let tt_move = if root {
            self.root_best
        } else if hit && e.mv != 0 {
            self.pos.validate(e.mv).unwrap_or(Move::NONE)
        } else {
            Move::NONE
        };
        if !root && (tt_move.is_none() || pv) && self.pos.can_declare_win() {
            return MATE - ply as i32 - 1;
        }
        let tt_value = from_tt(e.value as i32, ply);
        let tt_valid = hit && e.bound() != 0;
        let tt_capture = tt_move.is_capture();
        let prior_reduction = if root { 0 } else { core::mem::take(&mut self.fr_mut(ply - 1).reduction) };
        self.fr_mut(ply + 2).cutoff_cnt = 0;
        self.fr_mut(ply + 1).null_fail_highs = 0;
        let tt_pv = if excluded.is_none() { pv || (hit && e.is_pv()) } else { self.fr(ply).tt_pv };
        {
            let f = self.fr_mut(ply);
            f.tt_pv = tt_pv;
            f.in_check = in_check;
            f.tt_hit = hit;
            f.stat = 0;
        }
        let prev_move = self.pos.last_move();
        let prior_capture = prev_move.is_capture();
        let prev = self.prev(ply);
        let pawn_row = History::pawn_row(&self.pos);

        if !root && !hit && !in_check && excluded.is_none() && crate::mate::mate1(&self.pos).is_some() {
            return MATE - ply as i32 - 1;
        }
        let corr_slots = History::corr_slots(&self.pos, &prev);
        let corr = self.hist.correction(&corr_slots);
        let raw_eval = if in_check { 0 } else if hit { e.eval as i32 } else { evaluate(&mut self.pos) };
        let static_eval = if in_check { -INF } else { (raw_eval + corr / 131072).clamp(-MATE_BOUND + 1, MATE_BOUND - 1) };
        if !hit && !in_check && excluded.is_none() {
            self.tt.store(idx, key, 0, tt_pv, 0, DEPTH_NONE, 0, raw_eval);
        }
        let inherited = if in_check { if ply >= 2 { self.fr(ply - 2).static_eval } else { 0 } } else { static_eval };
        self.fr_mut(ply).static_eval = inherited;
        // Use the TT value if it is the more reliable estimate
        let mut eval = static_eval;
        if !in_check && tt_valid && e.bound() & if tt_value > static_eval { LOWER } else { UPPER } != 0 {
            eval = tt_value;
        }
        let mut improving = ply >= 2 && inherited > self.fr(ply - 2).static_eval;
        // Change in evaluation from the previous mover's view (positive means the opponent got worse)
        let eval_diff = if ply >= 1 && !self.fr(ply - 1).in_check && !in_check { self.fr(ply - 1).static_eval + static_eval } else { 0 };
        let opp_worsening = eval_diff > 0;
        if prior_reduction >= 3 && !opp_worsening {
            depth += 1;
        }
        if prior_reduction >= 2 && depth >= 2 && eval_diff > 166 {
            depth -= 1;
        }

        // TT cutoff
        if !pv && excluded.is_none() && tt_valid && e.depth as i32 > depth - (tt_value <= beta) as i32
            && e.bound() & if tt_value >= beta { LOWER } else { UPPER } != 0
            && (cut == (tt_value >= beta) || depth > 4)
        {
            if !tt_move.is_none() && tt_value >= beta {
                if !tt_capture {
                    self.hist.add_quiet(us, &prev, tt_move, 142 * depth, ply, in_check, pawn_row);
                }
                if ply >= 1 && !prev_move.is_none() && self.fr(ply - 1).move_count < 5 && !prior_capture {
                    let pp = self.prev(ply - 1);
                    self.hist.add_cont(&pp, prev_move, -2240, self.fr(ply - 1).in_check);
                }
            }
            if depth < 7 || tt_move.is_none() || tt_value.abs() >= MATE_BOUND {
                return tt_value;
            }
            // At deep nodes, cut only if it agrees with the record of the position after the TT move
            self.pos.do_move(tt_move);
            let (_, e2, hit2) = self.tt.probe(self.pos.key);
            self.pos.undo_move();
            if !(hit2 && e2.bound() != 0) || (tt_value >= beta) == (-from_tt(e2.value as i32, ply + 1) >= beta) {
                return tt_value;
            }
        }
        if !in_check && ply >= 1 && !prev_move.is_none() && !self.fr(ply - 1).in_check && !prior_capture {
            // Feed the quality of the previous move into history using the change in evaluation
            let q = (-eval_diff * 256).clamp(-48896, 45312) + 15360;
            self.hist.add_main(1 - us, prev_move, q * 2560 / 65536);
            if !hit && prev_move.piece() != P && !prev_move.is_promotion() {
                self.hist.add_pawn(pawn_row, 1 - us, prev_move, q * 3584 / 65536);
            }
        }
        if !in_check {
            // razoring
            if all_node && eval < alpha - 339 * depth {
                return self.qsearch(alpha, beta, ply, 0);
            }
            // Child-node futility
            if !tt_pv && depth < 19 && eval >= beta && (tt_move.is_none() || tt_capture) && beta > -MATE_BOUND && eval < MATE_BOUND {
                let mult = (45 + depth * 4).min(87) - 20 * !hit as i32;
                let margin = mult * depth - (2790 * improving as i32 + 316 * opp_worsening as i32) * mult / 1024 + corr.abs() / 187260;
                if eval - margin >= beta {
                    return (702 * beta + 322 * eval) / 1024;
                }
            }
            // null move
            let allow_null = ply >= 1 && self.fr(ply - 1).key.is_some();
            if cut && allow_null && excluded.is_none() && static_eval + 50 * self.fr(ply).null_fail_highs >= beta - 14 * depth - 46 * improving as i32 + 368
                && ply as i32 >= self.nmp_min_ply && beta >= -2000 && beta < MATE_BOUND
            {
                let r = 7 + depth / 3 + ((static_eval - beta) / 261).clamp(0, ply as i32 / 2);
                self.fr_mut(ply).key = None;
                let saved_floor = self.null_floor;
                self.pos.do_null();
                self.null_floor = self.pos.history.len();
                let v = -self.search(depth - r, ply + 1, -beta, -beta + 1, false);
                self.pos.undo_null();
                self.null_floor = saved_floor;
                if self.stop {
                    return 0;
                }
                if v >= beta && v < MATE_BOUND {
                    if self.nmp_min_ply != 0 || depth < 16 {
                        self.fr_mut(ply).null_fail_highs += 1;
                        return v;
                    }
                    // At high depth, verify with null move disabled at the same depth
                    self.nmp_min_ply = ply as i32 + 3 * (depth - r) / 4;
                    let w = self.search(depth - r, ply, beta - 1, beta, false);
                    self.nmp_min_ply = 0;
                    if self.stop {
                        return 0;
                    }
                    if w >= beta {
                        self.fr_mut(ply).null_fail_highs += 1;
                        return v;
                    }
                } else if v < beta && v >= beta - 57 && depth >= 2 {
                    depth -= 1;
                }
            }
            improving |= static_eval >= beta;
        }
        // Search shallower at nodes without a TT move
        if !follow_pv && !all_node && depth >= 6 && tt_move.is_none() {
            depth -= 1;
        }
        // ProbCut: cut if a shallow search finds a capture well above beta
        if !in_check && depth >= 3 && beta.abs() < MATE_BOUND {
            let pc_beta = beta + 242 - 66 * improving as i32;
            if !(tt_valid && tt_value < pc_beta) {
                if let Some(v) = self.probcut(ply, idx, key, tt_move, excluded, pc_beta, depth - if improving { 5 } else { 3 }, static_eval, raw_eval, tt_pv, cut) {
                    return v - (pc_beta - beta);
                }
                if self.stop {
                    return 0;
                }
            }
        }
        let pc_beta = beta + 404;
        if hit && e.bound() & LOWER != 0 && e.depth as i32 >= depth - 4 && tt_value >= pc_beta && beta.abs() < MATE_BOUND && tt_value.abs() < MATE_BOUND {
            return pc_beta;
        }

        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = Move::NONE;
        let mut mc = 0;
        let mut searched = 0;
        let mut quiets_tried = [Move::NONE; 32];
        let mut n_quiets = 0;
        let mut captures_tried = [Move::NONE; 32];
        let mut n_captures = 0;
        let mut picker = self.picker(tt_move, ply, depth);
        while let Some(m) = self.next_move(&mut picker) {
            if m == excluded {
                continue;
            }
            let mut extension = 0;
            let mut singular_deeper = false;
            if !root && m == tt_move && excluded.is_none() && depth >= 6 + tt_pv as i32 && tt_valid && tt_value.abs() < MATE_BOUND && e.bound() & LOWER != 0 && e.depth as i32 >= depth - 3 {
                // Search shallower excluding the TT move; extend if every other move is worse
                let s_beta = tt_value - (947 * depth + 970 * (tt_pv && !pv) as i32 * depth) / 1024;
                self.fr_mut(ply).excluded = m;
                let v = self.search((depth - 1) / 2, ply, s_beta - 1, s_beta, cut);
                self.fr_mut(ply).excluded = Move::NONE;
                if self.stop {
                    self.moves.truncate(picker.start);
                    return 0;
                }
                if v < s_beta {
                    let margin = -2 + 191 * pv as i32 - 161 * !tt_capture as i32 - corr.abs() / 201447 - 383 * self.hist.tt_move / 32768 - 37 * (ply as i32 > self.root_depth) as i32;
                    extension = 1 + (v < s_beta - margin) as i32;
                    singular_deeper = true;
                } else if v >= beta && v.abs() < MATE_BOUND {
                    self.hist.add_tt_move(-396 - 102 * depth);
                    if !in_check && v > static_eval {
                        let b = ((v - static_eval) * 704 / 1024).clamp(-256, 256);
                        self.hist.add_correction(&corr_slots, 1098 * b / 1024);
                    }
                    self.moves.truncate(picker.start);
                    return v;
                } else if tt_value >= beta || cut {
                    extension = -3;
                }
            }
            let quiet = !m.is_capture();
            mc += 1;
            self.fr_mut(ply).move_count = mc;
            let gives_check = self.pos.gives_check(m);
            let new_depth = depth - 1;
            let mut r = {
                let s = self.reductions[depth.clamp(0, 1023) as usize] * self.reductions[mc.clamp(0, 1023) as usize];
                s + if improving { 0 } else { s * 193 / 512 } + 961
            };
            if pv {
                r -= 532;
            }
            if tt_pv {
                r += 958;
            }
            if !root && best > -MATE_BOUND {
                let skipping_before = picker.skip_quiets;
                if mc >= (3 + depth * depth) / (2 - improving as i32) {
                    picker.skip_quiets = true;
                }
                let mut lmr_depth = new_depth - r / 1024;
                if !quiet || gives_check {
                    let capt = if m.is_capture() {
                        let threatened = self.threats(ply).has(m.to());
                        self.hist.capture(us, m, threatened)
                    } else {
                        0
                    };
                    if !gives_check && !in_check && lmr_depth < 8 && static_eval + 234 + 238 * lmr_depth + VALUE[m.captured()] + 117 * capt / 1024 <= alpha {
                        continue;
                    }
                    if alpha >= 0 && !self.pos.see_ge(m, -(173 * depth + capt * 33 / 1024)) {
                        continue;
                    }
                } else if !(follow_pv && pv) {
                    if skipping_before {
                        continue;
                    }
                    let mut h = (961 * self.hist.cont(0, &prev, m) + 923 * self.hist.cont(1, &prev, m) + 1012 * self.hist.pawn(pawn_row, us, m)) / 1024;
                    if h < -4346 * depth {
                        continue;
                    }
                    h += 69 * self.hist.main(us, m) / 32;
                    let dd = depth.min(16);
                    lmr_depth += h / (2989 + 6 * (dd - 9) * (dd - 8));
                    let futility = static_eval + 112 * lmr_depth + 86 * (static_eval > alpha) as i32 + 152;
                    if !in_check && lmr_depth < 12 && futility <= alpha {
                        if best <= futility && futility < MATE_BOUND {
                            best = futility;
                        }
                        continue;
                    }
                    let ld = lmr_depth.max(0);
                    if !self.pos.see_ge(m, -25 * ld * ld) {
                        continue;
                    }
                }
            }
            if singular_deeper {
                depth += 1;
            }
            let nodes_before = self.nodes;
            let threatened = m.is_capture() && self.threats(ply).has(m.to());
            self.fr_mut(ply).capture_threatened = threatened;
            self.do_move(ply, m);
            let new_depth = new_depth + extension;
            if pv || depth > 1 {
                if tt_pv {
                    r -= 3188 + 986 * pv as i32 + 889 * (tt_valid && tt_value > alpha) as i32 + (834 + 933 * cut as i32) * (tt_valid && e.depth as i32 >= depth) as i32;
                }
                r += 696 - 70 * mc - corr.abs() / 25622;
                if cut {
                    r += 4267 + 1031 * tt_move.is_none() as i32;
                }
                if tt_capture {
                    r += 1057;
                }
                let child_cutoffs = self.fr(ply + 1).cutoff_cnt;
                if child_cutoffs > 1 {
                    r += 257 + 1061 * (child_cutoffs > 2) as i32 + 1154 * all_node as i32;
                } else if m == tt_move {
                    r -= 1909;
                }
                let stat = if m.is_capture() {
                    (973 * VALUE[m.captured()] + 124 * self.hist.capture(us, m, threatened)) / 128
                } else {
                    (2236 * self.hist.main(us, m) + 1160 * self.hist.cont(0, &prev, m) + 1082 * self.hist.cont(1, &prev, m)) / 1024
                };
                self.fr_mut(ply).stat = stat;
                r -= stat * 429 / 4096;
                if quiet && alpha.abs() < MATE_BOUND {
                    r += 3 * if in_check { -64 } else { (alpha - eval).clamp(-64, 96) };
                }
                if all_node {
                    r += r * 268 / (256 * depth + 286);
                }
            }
            let mut v = -INF;
            if depth >= 2 && mc > 1 {
                let d = (new_depth + (-r / 1024).min(if (ply as i32) < 2 * self.root_depth { 2 } else { 0 })).max(1) + pv as i32;
                self.fr_mut(ply).reduction = new_depth - d;
                v = -self.search(d, ply + 1, -alpha - 1, -alpha, true);
                self.fr_mut(ply).reduction = 0;
                if !self.stop && v > alpha {
                    let deeper = d < new_depth && v > best + 58;
                    let shallower = v < best + 8;
                    let nd = new_depth + deeper as i32 - shallower as i32;
                    if nd > d {
                        v = -self.search(nd, ply + 1, -alpha - 1, -alpha, !cut);
                    }
                    self.hist.add_cont(&prev, m, 1305, in_check);
                }
            } else if !pv || mc > 1 {
                if tt_move.is_none() {
                    r += 1244;
                }
                v = -self.search(new_depth - (r > 5114) as i32 - (r > 5309 && new_depth > 2) as i32, ply + 1, -alpha - 1, -alpha, !cut);
            }
            if pv && !self.stop && (mc == 1 || v > alpha) {
                let at_least_one = root || (m == tt_move && ((tt_valid && tt_value.abs() >= MATE_BOUND && e.depth > 0) || e.depth > 1));
                let nd = if at_least_one { new_depth.max(1) } else { new_depth };
                v = -self.search(nd, ply + 1, -beta, -alpha, false);
            }
            self.pos.undo_move();
            if self.stop {
                self.moves.truncate(picker.start);
                return 0;
            }
            searched += 1;
            if root {
                self.root_move_done(m, v, self.nodes - nodes_before);
                if mc == 1 || v > alpha {
                    self.root_best = m;
                    self.root_pv.clear();
                    self.root_pv.push(m);
                    let n = self.pv_len[1];
                    self.root_pv.extend_from_slice(&self.pv[1][..n]);
                }
            }
            if v > best {
                best = v;
                if v > alpha {
                    best_move = m;
                    alpha = v;
                    if pv && !root {
                        let n = self.pv_len[ply + 1].min(MAX_PLY - 1);
                        let (lines, tail) = self.pv.split_at_mut(ply + 1);
                        lines[ply][0] = m;
                        lines[ply][1..n + 1].copy_from_slice(&tail[0][..n]);
                        self.pv_len[ply] = n + 1;
                    }
                    if v >= beta {
                        self.fr_mut(ply).cutoff_cnt += (extension < 2 || pv) as i32;
                        break;
                    }
                    if depth > 3 && depth < 12 && v.abs() < MATE_BOUND {
                        depth -= 3;
                    }
                }
            }
            if m != best_move && mc <= 32 {
                if quiet && n_quiets < 32 {
                    quiets_tried[n_quiets] = m;
                    n_quiets += 1;
                } else if !quiet && n_captures < 32 {
                    captures_tried[n_captures] = m;
                    n_captures += 1;
                }
            }
        }
        self.moves.truncate(picker.start);

        if searched > 0 && excluded.is_none() {
            if best >= beta && best.abs() < MATE_BOUND && alpha.abs() < MATE_BOUND {
                best = (best * depth + beta) / (depth + 1);
            }
            if best > orig_alpha && !best_move.is_none() {
                self.update_stats(ply, best_move, tt_move, best, static_eval, depth, &quiets_tried[..n_quiets], &captures_tried[..n_captures], pv, pawn_row);
            } else if best <= orig_alpha && ply >= 1 && !prev_move.is_none() {
                self.reward_prior_move(ply, prev_move, best, static_eval, depth, pawn_row);
            }
            if best <= orig_alpha && ply >= 1 {
                let parent_pv = self.fr(ply - 1).tt_pv;
                self.fr_mut(ply).tt_pv |= parent_pv;
            }
        }
        if searched == 0 {
            if !excluded.is_none() {
                return alpha;
            }
            best = -MATE + ply as i32;
        }
        let bound = if best >= beta { LOWER } else if best > orig_alpha { EXACT } else { UPPER };
        if !in_check && !best_move.is_capture() && (best > static_eval) == !best_move.is_none() {
            let b = ((best - static_eval) * depth * if best_move.is_none() { 19 } else { 12 } / 128).clamp(-256, 256);
            self.hist.add_correction(&corr_slots, 1057 * b / 1024);
        }
        if excluded.is_none() {
            let d = if searched > 0 { depth } else { (depth + 6).min(MAX_PLY as i32 - 1) };
            let tt_pv = self.fr(ply).tt_pv;
            self.tt.store(idx, key, to_tt(best, ply), tt_pv, bound, d, best_move.m16(), raw_eval);
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn probcut(&mut self, ply: usize, idx: usize, key: u64, tt_move: Move, excluded: Move, pc_beta: i32, pc_depth: i32, static_eval: i32, raw_eval: i32, tt_pv: bool, cut: bool) -> Option<i32> {
        let us = self.pos.side;
        let start = self.moves.len();
        // If the TT move is a capture, search it first (without SEE)
        if tt_move.is_capture() {
            self.moves.push(SMove { mv: tt_move, score: 0 });
        }
        let gen_from = self.moves.len();
        generate(&self.pos, Gen::Captures, false, &mut self.moves);
        if self.moves.len() > gen_from {
            let threats = self.threats(ply);
            for i in gen_from..self.moves.len() {
                let m = self.moves[i].mv;
                self.moves[i].score = self.hist.capture(us, m, threats.has(m.to())) + 7 * VALUE[m.captured()];
            }
            self.moves.0[gen_from..].sort_by(|a, b| b.score.cmp(&a.score));
        }
        let mut result = None;
        for i in start..self.moves.len() {
            let m = self.moves[i].mv;
            if m == excluded || (i >= gen_from && (m == tt_move || !self.pos.see_ge(m, pc_beta - static_eval))) {
                continue;
            }
            self.fr_mut(ply).capture_threatened = self.threats(ply).has(m.to());
            self.do_move(ply, m);
            let mut v = -self.qsearch(-pc_beta, -pc_beta + 1, ply + 1, 0);
            if v >= pc_beta && pc_depth > 0 && !self.stop {
                v = -self.search(pc_depth, ply + 1, -pc_beta, -pc_beta + 1, !cut);
            }
            self.pos.undo_move();
            if self.stop {
                break;
            }
            if v >= pc_beta {
                self.tt.store(idx, key, to_tt(v, ply), tt_pv, LOWER, pc_depth + 1, m.m16(), raw_eval);
                if v.abs() < MATE_BOUND {
                    result = Some(v);
                    break;
                }
            }
        }
        self.moves.truncate(start);
        result
    }

    /// Update statistics when a move exceeded alpha
    #[allow(clippy::too_many_arguments)]
    fn update_stats(&mut self, ply: usize, best_move: Move, tt_move: Move, best: i32, static_eval: i32, depth: i32, quiets: &[Move], captures: &[Move], pv: bool, pawn_row: usize) {
        let us = self.pos.side;
        let in_check = self.fr(ply).in_check;
        let prev = self.prev(ply);
        let d = depth + (!in_check && static_eval <= best) as i32;
        let prior_stat = if ply >= 1 { self.fr(ply - 1).stat } else { 0 };
        let mut bonus = (133 * d - 85).min(1379) + 378 * (best_move == tt_move) as i32 + 38 * prior_stat / 1024;
        let malus = (968 * d - 235).min(2244);
        bonus += bonus * (quiets.len() + captures.len()) as i32 / 256;
        if best_move.is_capture() {
            let threatened = self.threats(ply).has(best_move.to());
            self.hist.add_capture(us, best_move, threatened, bonus * 1423 / 1024);
        } else {
            self.hist.add_quiet(us, &prev, best_move, bonus * 903 / 1024, ply, in_check, pawn_row);
            let mut m = malus * 1168 / 1024;
            for &q in quiets {
                m = m * 922 / 1024;
                self.hist.add_quiet(us, &prev, q, -m, ply, in_check, pawn_row);
            }
        }
        let prev_move = self.pos.last_move();
        if ply >= 1 && !prev_move.is_none() && !prev_move.is_capture() {
            let parent = *self.fr(ply - 1);
            if parent.move_count == 1 + parent.tt_hit as i32 {
                let pp = self.prev(ply - 1);
                self.hist.add_cont(&pp, prev_move, -malus * 704 / 1024, parent.in_check);
            }
        }
        for &c in captures {
            let threatened = self.threats(ply).has(c.to());
            self.hist.add_capture(us, c, threatened, -malus * 1380 / 1024);
        }
        if !pv {
            self.hist.add_tt_move(if best_move == tt_move { 948 } else { -786 });
        }
    }

    /// When no move exceeded alpha, reward the opponent's previous move that caused it
    fn reward_prior_move(&mut self, ply: usize, prev_move: Move, best: i32, static_eval: i32, depth: i32, pawn_row: usize) {
        let them = 1 - self.pos.side;
        let parent = *self.fr(ply - 1);
        if prev_move.is_capture() {
            self.hist.add_capture(them, prev_move, parent.capture_threatened, 847);
            return;
        }
        let in_check = self.fr(ply).in_check;
        let scale = (-235 - parent.stat / 109 + (59 * depth).min(431) + 200 * (parent.move_count > 8) as i32
            + 152 * (!in_check && best <= static_eval - 111) as i32
            + 153 * (!parent.in_check && best <= -parent.static_eval - 64) as i32)
            .max(0);
        let scaled = (148 * depth - 83).min(1217) * scale;
        let pp = self.prev(ply - 1);
        self.hist.add_cont(&pp, prev_move, scaled * 286 / 16384, parent.in_check);
        self.hist.add_main(them, prev_move, scaled * 212 / 32768);
        if prev_move.piece() != P && !prev_move.is_promotion() {
            self.hist.add_pawn(pawn_row, them, prev_move, scaled * 329 / 8192);
        }
    }

    /// Moving average of root move values (newer values weigh more when more nodes were searched)
    fn root_move_done(&mut self, m: Move, v: i32, n: u64) {
        let Some(rs) = self.root_stats.iter_mut().find(|r| r.mv == m) else { return };
        rs.nodes += n;
        let before = (rs.nodes - n).max(1);
        let w = (32 * n * 2 / (n * 2 + 3 * before)).clamp(12, 24) as i64;
        let w_sq = w.min(16);
        let v = v as i64;
        rs.avg = if rs.avg == -INF { v as i32 } else { ((v * w + rs.avg as i64 * (32 - w)) / 32) as i32 };
        let v2 = v * v.abs();
        rs.avg_sq = if rs.avg_sq == i64::MIN { v2 } else { (v2 * w_sq + rs.avg_sq * (32 - w_sq)) / 32 };
    }

    fn prepare(&mut self, deadline: Instant) {
        self.deadline = deadline;
        self.stop = false;
        self.nodes = 0;
        self.null_floor = 0;
        self.nmp_min_ply = 0;
        self.moves.clear();
        for f in self.stack.iter_mut() {
            *f = Frame::default();
        }
    }

    /// For training-data filtering: quiescence value minus static evaluation. i32::MAX when in check
    pub fn quiet_gap(&mut self) -> i32 {
        if self.pos.in_check() {
            return i32::MAX;
        }
        self.prepare(Instant::now() + Duration::from_secs(3600));
        self.rep_pre = None;
        let e = evaluate(&mut self.pos) + self.noise();
        self.qsearch(-INF, INF, 0, 0) - e
    }

    /// Best move in the current position. None if there are no legal moves
    pub fn best_move(&mut self, budget: Duration) -> Option<Move> {
        let start = Instant::now();
        self.prepare(start + budget);
        self.tt.new_search();
        self.hist.new_search();
        let in_check = self.pos.in_check();
        {
            let f = self.fr_mut(0);
            f.in_check = in_check;
            f.tt_pv = true;
        }
        let root_eval = if in_check { 0 } else { evaluate(&mut self.pos) };
        self.fr_mut(0).static_eval = root_eval;

        let mut list = self.pos.legal_moves(false);
        if list.is_empty() {
            return None;
        }
        for sm in list.iter_mut() {
            let m = sm.mv;
            sm.score = SEE_VALUE[m.captured()] * 16 - SEE_VALUE[m.piece()] / 8 + 800 * m.is_promotion() as i32;
        }
        list.sort_by(|a, b| b.score.cmp(&a.score));
        self.root_best = list[0].mv;
        if list.len() == 1 {
            return Some(self.root_best);
        }
        if self.max_depth == MAX_PLY as i32 && self.root_score >= MATE_MIN_SCORE {
            if let Some(m) = self.mate.solve(&mut self.pos, start + budget.mul_f64(MATE_SHARE)) {
                self.root_score = MATE - 1;
                if !self.silent {
                    println!("info string mate {}", m.usi());
                }
                return Some(m);
            }
        }
        self.root_stats = list.iter().map(|s| RootStat { mv: s.mv, nodes: 0, avg: -INF, avg_sq: i64::MIN }).collect();
        self.root_len = self.pos.history.len();
        let r = self.root_len;
        let mut pre = Vec::new();
        for j in r.saturating_sub(31)..=r {
            let key = if j == r { self.pos.key } else { self.pos.history[j].key };
            if self.fourth_repetition(key, j) && !pre.contains(&key) {
                pre.push(key);
            }
        }
        self.rep_pre = Some(pre);
        self.root_pv.clear();

        for depth in 1..MAX_PLY as i32 - 8 {
            self.last_pv.clone_from(&self.root_pv);
            let rs = self.root_stats.iter().find(|r| r.mv == self.root_best).unwrap();
            let (mut alpha, mut beta, mut delta) = if rs.avg == -INF {
                (-INF, INF, 5)
            } else {
                let delta = 5 + (rs.avg_sq.abs() / 11172) as i32;
                ((rs.avg - delta).max(-INF), (rs.avg + delta).min(INF), delta)
            };
            let mut failed_high = 0;
            let mut v;
            loop {
                self.root_depth = depth;
                v = self.search((depth - failed_high).max(1), 0, alpha, beta, false);
                if self.stop {
                    break;
                }
                if v <= alpha {
                    beta = alpha;
                    alpha = (v - delta).max(-INF);
                    failed_high = 0;
                } else if v >= beta {
                    alpha = (beta - delta).max(alpha);
                    beta = (v + delta).min(INF);
                    failed_high += 1;
                } else {
                    break;
                }
                delta += 49 * delta / 128;
            }
            if self.stop {
                break;
            }
            self.root_score = v;
            if !self.silent {
                let _ = writeln!(std::io::stdout().lock(), "info depth {} score cp {} nodes {} pv {}", depth, v, self.nodes, self.root_best.usi());
            }
            if v.abs() > MATE_BOUND || depth >= self.max_depth {
                break;
            }
        }
        Some(self.root_best)
    }
}
