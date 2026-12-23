//! Mate: mate-in-1 detection, and df-pn to find mates by consecutive checks
use crate::bb::*;
use crate::movegen::*;
use crate::pos::Pos;
use crate::types::*;
use crate::util::UVec;
use std::time::Instant;

/// A move that checks the opponent king from an adjacent square and mates immediately.
/// Only moves whose destination is covered by another piece are tried, so the king cannot capture
pub fn mate1(pos: &Pos) -> Option<Move> {
    let us = pos.side;
    let them = 1 - us;
    let tk = pos.king[them];
    let occ = pos.occupied();
    let mut pinned = None;
    for to in (KING[tk] & !pos.by_color[us]).sqs() {
        // With no cover on the destination, the king can capture whether moved or dropped (our own king also counts as cover)
        let support = pos.attackers(to, us, occ);
        if support.none() {
            continue;
        }
        if !occ.has(to) {
            for t in [R, B, G, S, L] {
                if pos.hand[us][t] != 0 && Pos::checks_from(t, us, to, tk, occ) && is_mate_after(pos, NO_SQ, to, t, occ | bit(to)) {
                    return Some(Move::drop(t, to));
                }
            }
        }
        for from in (support & !bit(pos.king[us])).sqs() {
            let t = pos.piece_on(from);
            let occ2 = (occ ^ bit(from)) | bit(to);
            let rr = rel_rank(us, to);
            let can_promote = promotable(t) && (rr < 3 || rel_rank(us, from) < 3);
            let must = ((t == P || t == L) && rr == 0) || (t == N && rr <= 1);
            // Non-promotions of pawn, bishop, rook (and lance on the second rank) attack less than promotions, so skip them
            let skip_unpromoted = must || (can_promote && (t == P || t == B || t == R || (t == L && rr == 1)));
            for promo in [true, false] {
                if (promo && !can_promote) || (!promo && skip_unpromoted) {
                    continue;
                }
                let after = if promo { promote(t) } else { t };
                if !Pos::checks_from(after, us, to, tk, occ2) {
                    continue;
                }
                let p = *pinned.get_or_insert_with(|| pos.pinned(us));
                if p.has(from) && !Pos::stays_on_line(pos.king[us], from, to) {
                    break;
                }
                if is_mate_after(pos, from, to, after, occ2) {
                    return Some(Move::new(from, to, promo, t, pos.piece_on(to)));
                }
            }
        }
    }
    None
}

const NO_SQ: usize = 81;

/// Whether, after the side to move's piece moves from from (NO_SQ for a drop) to to and gives check (board occ), the opponent has no escape
fn is_mate_after(pos: &Pos, from: usize, to: usize, piece: usize, occ: BB) -> bool {
    let us = pos.side;
    let them = 1 - us;
    let tk = pos.king[them];
    let moved = if from == NO_SQ { BB::ZERO } else { bit(from) };
    // Whether a piece of the side to move attacks sq on the board without the king
    let without_king = occ ^ bit(tk);
    let covered = |sq: usize| (pos.attackers(sq, us, without_king) & !moved).any() || (sq != to && Pos::attacks(piece, us, to, without_king).has(sq));
    if !covered(to) {
        return false;
    }
    for s in (KING[tk] & !pos.by_color[them] & !bit(to)).sqs() {
        if !covered(s) {
            return false;
        }
    }
    // Whether the checking piece can be captured by a non-king piece (without exposing its own king)
    for d in (pos.attackers(to, them, occ) & !bit(tk)).sqs() {
        let after = occ ^ bit(d);
        if (pos.attackers(tk, us, after) & !moved & !bit(to)).none() {
            return false;
        }
    }
    true
}

const INF: u32 = 1 << 30;
const MAX_PLY: usize = 48;
const TABLE_BITS: u32 = 14;
const WORK_MASK: u64 = (1 << TABLE_BITS) - 1;

/// One TT entry. tag holds the key's upper bits and the node count spent on the position (low TABLE_BITS bits)
#[derive(Clone, Copy, Default)]
struct Entry {
    tag: u64,
    pn: u32,
    dn: u32,
}
impl Entry {
    fn work(&self) -> u64 {
        self.tag & WORK_MASK
    }
    fn matches(&self, key: u64) -> bool {
        self.tag != 0 && (self.tag ^ key) & !WORK_MASK == 0
    }
}

/// df-pn with proof/disproof numbers from the attacker's (side to move at root) view
pub struct Solver {
    table: UVec<Entry>,
    path: Vec<u64>,
    nodes: u64,
    deadline: Instant,
    stop: bool,
    /// Per depth: child moves, child keys, and child (proof, disproof) numbers
    moves: Vec<Vec<SMove>>,
    keys: Vec<Vec<u64>>,
    values: Vec<Vec<(u32, u32)>>,
}

impl Solver {
    pub fn new() -> Solver {
        Solver {
            table: UVec(vec![Entry::default(); 1 << TABLE_BITS]),
            path: Vec::with_capacity(MAX_PLY + 2),
            nodes: 0,
            deadline: Instant::now(),
            stop: false,
            moves: per_ply(),
            keys: per_ply(),
            values: per_ply(),
        }
    }

    /// Two entries per bucket
    fn slot(key: u64) -> usize {
        key as usize & ((1 << TABLE_BITS) - 2)
    }
    fn lookup(&self, key: u64) -> (u32, u32) {
        let i = Solver::slot(key);
        (i..i + 2).find(|&j| self.table[j].matches(key)).map_or((1, 1), |j| (self.table[j].pn, self.table[j].dn))
    }
    /// If the position is absent, replace the entry in the bucket with fewer nodes searched
    fn store(&mut self, key: u64, pn: u32, dn: u32, work: u64) {
        let i = Solver::slot(key);
        let j = (i..i + 2).find(|&j| self.table[j].matches(key)).unwrap_or(if self.table[i].work() <= self.table[i + 1].work() { i } else { i + 1 });
        self.table[j] = Entry { tag: (key & !WORK_MASK) | work.clamp(1, WORK_MASK), pn, dn };
    }

    /// Checking moves for the attacker; all legal moves for the defender
    fn children(pos: &Pos, attacker: bool, v: &mut Vec<SMove>) {
        v.clear();
        if attacker {
            if pos.in_check() {
                generate(pos, Gen::Evasions, false, v);
            } else {
                generate(pos, Gen::CapturesAndPawnPromotions, false, v);
                generate(pos, Gen::QuietChecks, false, v);
            }
            v.retain(|s| pos.gives_check(s.mv));
        } else if pos.in_check() {
            generate(pos, Gen::Evasions, true, v);
        } else {
            generate(pos, Gen::Captures, true, v);
            generate(pos, Gen::Quiets, true, v);
        }
    }

    /// If the side to move at the root can mate by consecutive checks, the first move
    pub fn solve(&mut self, pos: &mut Pos, deadline: Instant) -> Option<Move> {
        for e in self.table.iter_mut() {
            *e = Entry::default();
        }
        self.nodes = 0;
        self.deadline = deadline;
        self.stop = false;
        self.path.clear();
        if !pos.in_check() {
            if let Some(m) = mate1(pos) {
                return Some(m);
            }
        }
        if self.mid(pos, INF - 1, INF - 1, 0).0 != 0 {
            return None;
        }
        let mut v = Vec::with_capacity(MAX_MOVES);
        Solver::children(pos, true, &mut v);
        v.into_iter().map(|s| s.mv).find(|&m| {
            pos.do_move(m);
            let proven = self.lookup(pos.key).0 == 0;
            pos.undo_move();
            proven
        })
    }

    fn mid(&mut self, pos: &mut Pos, th_pn: u32, th_dn: u32, ply: usize) -> (u32, u32) {
        let attacker = ply % 2 == 0;
        let key = pos.key;
        let nodes_before = self.nodes;
        self.nodes += 1;
        if self.nodes & 255 == 0 && Instant::now() >= self.deadline {
            self.stop = true;
        }
        if self.stop {
            return self.lookup(key);
        }
        if attacker && !pos.in_check() && mate1(pos).is_some() {
            self.store(key, 0, INF, 1);
            return (0, INF);
        }
        let mut moves = core::mem::take(&mut self.moves[ply]);
        Solver::children(pos, attacker, &mut moves);
        // Attacker fails with no checks; defender is mated with no escape. At the depth limit the attacker fails
        if moves.is_empty() || ply >= MAX_PLY {
            let r = if moves.is_empty() && !attacker { (0, INF) } else { (INF, 0) };
            self.moves[ply] = moves;
            self.store(key, r.0, r.1, 1);
            return r;
        }
        let mut keys = core::mem::take(&mut self.keys[ply]);
        keys.clear();
        keys.extend(moves.iter().map(|s| pos.key_after(s.mv)));
        let mut values = core::mem::take(&mut self.values[ply]);
        values.clear();
        // A move returning to a position on the current line is an attacker failure
        values.extend(keys.iter().map(|k| if self.path.contains(k) { (INF, 0) } else { self.lookup(*k) }));
        self.path.push(key);
        let (pn, dn) = loop {
            // Attacker node: pn = min of child pn, dn = sum of child dn. Reversed for the defender
            let (mut best, mut min1, mut min2, mut sum, mut best_other) = (0, INF, INF, 0u32, 0);
            for (i, &(cpn, cdn)) in values.iter().enumerate() {
                let (small, other) = if attacker { (cpn, cdn) } else { (cdn, cpn) };
                sum = (sum + other).min(INF);
                if small < min1 {
                    min2 = min1;
                    min1 = small;
                    best = i;
                    best_other = other;
                } else if small < min2 {
                    min2 = small;
                }
            }
            let (pn, dn) = if attacker { (min1, sum) } else { (sum, min1) };
            if pn >= th_pn || dn >= th_dn || self.stop {
                break (pn, dn);
            }
            let (c_th_pn, c_th_dn) = if attacker {
                (th_pn.min(min2.saturating_add(1)), (th_dn - dn).saturating_add(best_other).min(INF - 1))
            } else {
                ((th_pn - pn).saturating_add(best_other).min(INF - 1), th_dn.min(min2.saturating_add(1)))
            };
            pos.do_move(moves[best].mv);
            debug_assert_eq!(pos.key, keys[best]);
            values[best] = self.mid(pos, c_th_pn, c_th_dn, ply + 1);
            pos.undo_move();
        };
        self.path.pop();
        self.moves[ply] = moves;
        self.keys[ply] = keys;
        self.values[ply] = values;
        self.store(key, pn, dn, self.nodes - nodes_before);
        (pn, dn)
    }
}

fn per_ply<T>() -> Vec<Vec<T>> {
    (0..=MAX_PLY).map(|_| Vec::with_capacity(128)).collect()
}

impl Default for Solver {
    fn default() -> Self {
        Self::new()
    }
}
