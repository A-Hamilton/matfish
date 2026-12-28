//! Lockless atomic XOR-keyed transposition table with static eval caching and mate-score ply adjustment.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::{Move, SCORE_MATE, SCORE_MATE_IN_MAX, SCORE_NONE};

const AGE_MASK: u8 = 0x3F;
const BOUND_MASK: u8 = 0x03;

/// Bound type stored in a transposition table entry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TTBound {
    None = 0,
    Upper = 1,
    Lower = 2,
    Exact = 3,
}

/// Unpacked transposition table entry returned by [`TranspositionTable::probe`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TTEntry {
    pub key: u64,
    pub score: i16,
    pub eval: i16,
    pub best: Move,
    pub depth: i8,
    pub bound: TTBound,
    pub age: u8,
}

impl TTEntry {
    pub const EMPTY: TTEntry = TTEntry {
        key: 0,
        score: 0,
        eval: SCORE_NONE as i16,
        best: Move::NONE,
        depth: 0,
        bound: TTBound::None,
        age: 0,
    };

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        matches!(self.bound, TTBound::None)
    }
}

/// Lockless 16-byte atomic slot storing `key ^ data` and packed 64-bit `data`:
/// - bits  0..16: `score: i16`
/// - bits 16..32: `eval: i16` (static eval or `SCORE_NONE`)
/// - bits 32..48: `best: Move` (`u16`)
/// - bits 48..56: `depth: i8`
/// - bits 56..58: `bound: TTBound` (2 bits)
/// - bits 58..64: `age: u8` (6 bits, wrapping mod 64)
struct AtomicTTEntry {
    key: AtomicU64,
    data: AtomicU64,
}

const _: () = assert!(core::mem::size_of::<AtomicTTEntry>() == 16);

impl AtomicTTEntry {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    fn clear(&self) {
        self.key.store(0, Ordering::Relaxed);
        self.data.store(0, Ordering::Relaxed);
    }

    #[inline(always)]
    fn load(&self) -> (u64, u64) {
        let data = self.data.load(Ordering::Relaxed);
        let key = self.key.load(Ordering::Relaxed) ^ data;
        (key, data)
    }

    #[inline(always)]
    fn store(&self, hash: u64, data: u64) {
        self.key.store(hash ^ data, Ordering::Relaxed);
        self.data.store(data, Ordering::Relaxed);
    }
}

#[inline(always)]
fn pack_data(score: i16, eval: i16, best: Move, depth: i8, bound: TTBound, age: u8) -> u64 {
    let s = (score as u16) as u64;
    let e = (eval as u16) as u64;
    let m = best.0 as u64;
    let d = (depth as u8) as u64;
    let ab = (((bound as u8) & BOUND_MASK) | ((age & AGE_MASK) << 2)) as u64;
    s | (e << 16) | (m << 32) | (d << 48) | (ab << 56)
}

#[inline(always)]
fn unpack_data(key: u64, data: u64) -> TTEntry {
    let score = (data as u16) as i16;
    let eval = ((data >> 16) as u16) as i16;
    let best = Move((data >> 32) as u16);
    let depth = ((data >> 48) as u8) as i8;
    let ab = (data >> 56) as u8;
    let bound = match ab & BOUND_MASK {
        1 => TTBound::Upper,
        2 => TTBound::Lower,
        3 => TTBound::Exact,
        _ => TTBound::None,
    };
    let age = ab >> 2;
    TTEntry {
        key,
        score,
        eval,
        best,
        depth,
        bound,
        age,
    }
}

/// Convert a search score (relative to root) to a TT score (relative to node).
#[inline(always)]
pub fn score_to_tt(score: i32, ply: usize) -> i16 {
    let adjusted = if (SCORE_MATE_IN_MAX..=SCORE_MATE).contains(&score) {
        score + ply as i32
    } else if (-SCORE_MATE..=-SCORE_MATE_IN_MAX).contains(&score) {
        score - ply as i32
    } else {
        score
    };
    adjusted.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

/// Convert a TT score (relative to node) back to a search score (relative to root).
#[inline(always)]
pub fn score_from_tt(score: i16, ply: usize) -> i32 {
    let s = score as i32;
    if (SCORE_MATE_IN_MAX..=SCORE_MATE).contains(&s) {
        s - ply as i32
    } else if (-SCORE_MATE..=-SCORE_MATE_IN_MAX).contains(&s) {
        s + ply as i32
    } else {
        s
    }
}

#[inline(always)]
fn eval_to_tt(eval: i32) -> i16 {
    if eval == SCORE_NONE {
        SCORE_NONE as i16
    } else {
        eval.clamp(-32_000, 32_000) as i16
    }
}

/// Power-of-two sized, lockless thread-safe transposition table (zero `unsafe`).
pub struct TranspositionTable {
    entries: Vec<AtomicTTEntry>,
    mask: usize,
    age: u8,
}

impl TranspositionTable {
    /// Allocate a transposition table sized to at most `mb` MiB (minimum 1 MiB, power-of-two entries).
    pub fn new(mb: usize) -> Self {
        let len = Self::entry_count_for_mb(mb);
        let entries = (0..len).map(|_| AtomicTTEntry::new()).collect();
        Self {
            entries,
            mask: len - 1,
            age: 0,
        }
    }

    fn entry_count_for_mb(mb: usize) -> usize {
        let clamped_mb = mb.clamp(1, 65_536);
        let bytes = clamped_mb.saturating_mul(1024 * 1024);
        let raw = (bytes / core::mem::size_of::<AtomicTTEntry>()).max(1);
        let shift = (usize::BITS - 1) - raw.leading_zeros();
        1usize << shift
    }

    /// Resize the table to `mb` MiB (power-of-two entries) and clear all contents.
    pub fn resize(&mut self, mb: usize) {
        let len = Self::entry_count_for_mb(mb);
        self.entries = (0..len).map(|_| AtomicTTEntry::new()).collect();
        self.mask = len - 1;
        self.age = 0;
    }

    /// Clear all entries and reset the search age.
    pub fn clear(&mut self) {
        for slot in &self.entries {
            slot.clear();
        }
        self.age = 0;
    }

    /// Advance the 6-bit generation counter for a new search.
    #[inline(always)]
    pub fn new_search(&mut self) {
        self.age = self.age.wrapping_add(1) & AGE_MASK;
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline(always)]
    pub fn age(&self) -> u8 {
        self.age
    }

    #[inline(always)]
    fn index(&self, hash: u64) -> usize {
        (hash as usize) & self.mask
    }

    /// Probe the table for `hash`. Call [`score_from_tt`] with current `ply` before using `entry.score`.
    #[inline(always)]
    pub fn probe(&self, hash: u64) -> Option<TTEntry> {
        let (key, data) = self.entries[self.index(hash)].load();
        if key == hash {
            let entry = unpack_data(key, data);
            if !entry.is_empty() {
                return Some(entry);
            }
        }
        None
    }

    /// Probe the table for `hash` and adjust mate scores for `ply`.
    #[inline(always)]
    pub fn probe_at(&self, hash: u64, ply: usize) -> Option<TTEntry> {
        self.probe(hash).map(|mut entry| {
            let adjusted = score_from_tt(entry.score, ply);
            entry.score = adjusted.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            entry
        })
    }

    /// Store a position evaluation (without static eval) into the table.
    #[inline(always)]
    pub fn store(&self, hash: u64, depth: i8, score: i32, bound: TTBound, best: Move, ply: usize) {
        self.store_with_eval(hash, depth, score, SCORE_NONE, bound, best, ply);
    }

    /// Store a position evaluation and static eval atomically (lockless XOR-keyed) with
    /// mate-score ply adjustment and `Exact`-never-downgraded replacement policy.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn store_with_eval(
        &self,
        hash: u64,
        depth: i8,
        score: i32,
        eval: i32,
        bound: TTBound,
        best: Move,
        ply: usize,
    ) {
        if bound == TTBound::None || score == SCORE_NONE {
            return;
        }
        let cur_age = self.age & AGE_MASK;
        let slot = &self.entries[self.index(hash)];
        let (old_key, old_data) = slot.load();
        let existing = unpack_data(old_key, old_data);
        let empty = existing.is_empty();
        let same_key = !empty && old_key == hash;

        let same_key_replace = if bound == TTBound::Exact {
            existing.bound != TTBound::Exact || depth >= existing.depth
        } else {
            existing.bound != TTBound::Exact && depth.saturating_add(3) >= existing.depth
        };
        let replace = empty
            || existing.age != cur_age
            || (same_key && same_key_replace)
            || (!same_key && depth >= existing.depth);

        let eval_i16 = eval_to_tt(eval);
        if replace {
            let keep_best = if !best.is_none() || !same_key {
                best
            } else {
                existing.best
            };
            let keep_eval = if eval != SCORE_NONE || !same_key {
                eval_i16
            } else {
                existing.eval
            };
            let new_data = pack_data(
                score_to_tt(score, ply),
                keep_eval,
                keep_best,
                depth,
                bound,
                cur_age,
            );
            slot.store(hash, new_data);
        } else if same_key {
            let fill_best = existing.best.is_none() && !best.is_none();
            let fill_eval = existing.eval == SCORE_NONE as i16 && eval != SCORE_NONE;
            if fill_best || fill_eval {
                let keep_best = if fill_best { best } else { existing.best };
                let keep_eval = if fill_eval { eval_i16 } else { existing.eval };
                let new_data = pack_data(
                    existing.score,
                    keep_eval,
                    keep_best,
                    existing.depth,
                    existing.bound,
                    existing.age,
                );
                slot.store(hash, new_data);
            }
        }
    }

    /// Estimate table fullness in permille (`0..=1000`) from the first 1000 entries.
    pub fn hashfull(&self) -> usize {
        let sample = self.entries.len().min(1000);
        if sample == 0 {
            return 0;
        }
        let cur_age = self.age & AGE_MASK;
        let used = self.entries[..sample]
            .iter()
            .filter(|slot| {
                let (key, data) = slot.load();
                let e = unpack_data(key, data);
                !e.is_empty() && e.age == cur_age
            })
            .count();
        used * 1000 / sample
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Square;

    fn sample_move(from: u8, to: u8) -> Move {
        Move::new(Square(from), Square(to), Move::FLAG_QUIET)
    }

    #[test]
    fn entry_size_is_compact() {
        assert!(core::mem::size_of::<AtomicTTEntry>() == 16);
    }

    #[test]
    fn mate_score_ply_round_trip() {
        for ply in [0usize, 1, 4, 17, 63, 120] {
            for dist in [0i32, 1, 3, 12, 40] {
                let win = SCORE_MATE - dist - ply as i32;
                let stored_win = score_to_tt(win, ply);
                assert_eq!(stored_win as i32, SCORE_MATE - dist);
                assert_eq!(score_from_tt(stored_win, ply), win);
                // Re-probe at a different ply.
                assert_eq!(score_from_tt(stored_win, ply + 2), win - 2);

                let loss = -SCORE_MATE + dist + ply as i32;
                let stored_loss = score_to_tt(loss, ply);
                assert_eq!(stored_loss as i32, -SCORE_MATE + dist);
                assert_eq!(score_from_tt(stored_loss, ply), loss);
                assert_eq!(score_from_tt(stored_loss, ply + 2), loss + 2);
            }
        }
    }

    #[test]
    fn non_mate_score_unchanged() {
        for s in [-10_000, -350, 0, 42, 1234, 10_000] {
            let stored = score_to_tt(s, 9);
            assert_eq!(stored as i32, s);
            assert_eq!(score_from_tt(stored, 25), s);
        }
    }

    #[test]
    fn store_and_probe_adjusts_mate_score() {
        let tt = TranspositionTable::new(1);
        let h = 0xDEAD_BEEF_CAFE_BABEu64;
        let mv = sample_move(12, 28);
        tt.store(h, 6, SCORE_MATE - 5, TTBound::Exact, mv, 4);

        let raw = tt.probe(h).expect("entry must exist");
        assert_eq!(raw.score as i32, SCORE_MATE - 1);
        assert_eq!(raw.eval as i32, SCORE_NONE);
        assert_eq!(raw.best, mv);
        assert_eq!(raw.depth, 6);
        assert_eq!(raw.bound, TTBound::Exact);

        let at_root = tt.probe_at(h, 0).expect("entry must exist");
        assert_eq!(at_root.score as i32, SCORE_MATE - 1);
        let at_ply7 = tt.probe_at(h, 7).expect("entry must exist");
        assert_eq!(at_ply7.score as i32, SCORE_MATE - 8);
    }

    #[test]
    fn eval_round_trip_and_preservation() {
        let tt = TranspositionTable::new(1);
        let h1 = 0x0123_4567_89AB_CDE1u64;
        let h2 = h1 ^ (1u64 << 40); // same bucket on 1 MiB table
        let m1 = sample_move(12, 28);
        let m2 = sample_move(6, 21);

        for ev in [-15_000, -321, 0, 17, 4_200, 15_000] {
            tt.store_with_eval(h1, 6, 40, ev, TTBound::Exact, m1, 0);
            let e = tt.probe(h1).unwrap();
            assert_eq!(e.eval as i32, ev);
            assert_eq!(e.score, 40);
            assert_eq!(e.bound, TTBound::Exact);
        }

        // Deeper store with SCORE_NONE must preserve existing static eval for same key.
        tt.store_with_eval(h1, 8, 55, SCORE_NONE, TTBound::Exact, m1, 0);
        let e = tt.probe(h1).unwrap();
        assert_eq!(e.depth, 8);
        assert_eq!(e.score, 55);
        assert_eq!(e.eval as i32, 15_000);

        // Colliding key replacing h1 must not inherit h1's static eval.
        tt.store_with_eval(h2, 10, 10, SCORE_NONE, TTBound::Lower, m2, 0);
        let e2 = tt.probe(h2).unwrap();
        assert_eq!(e2.eval as i32, SCORE_NONE);

        // Non-replaced Exact entry keeps Exact while filling in a missing static eval.
        tt.store_with_eval(h2, 10, 12, SCORE_NONE, TTBound::Exact, m2, 0);
        tt.store_with_eval(h2, 4, -50, 234, TTBound::Lower, m1, 0);
        let e2 = tt.probe(h2).unwrap();
        assert_eq!(e2.bound, TTBound::Exact);
        assert_eq!(e2.depth, 10);
        assert_eq!(e2.score, 12);
        assert_eq!(e2.best, m2);
        assert_eq!(e2.eval as i32, 234);
    }

    #[test]
    fn age_wraps_at_6_bits() {
        let mut tt = TranspositionTable::new(1);
        for step in 1..=64u8 {
            tt.new_search();
            assert_eq!(tt.age(), step & AGE_MASK);
        }
        assert_eq!(tt.age(), 0);
        tt.store_with_eval(42, 4, 15, 11, TTBound::Exact, sample_move(1, 18), 0);
        assert!(tt.hashfull() > 0);
        assert_eq!(tt.probe(42).unwrap().eval, 11);
    }

    #[test]
    fn concurrent_xor_tt_probe_store_sanity() {
        let tt = TranspositionTable::new(1);
        let keys: Vec<(u64, i16, i16, Move, i8, TTBound)> = (0..64u64)
            .map(|i| {
                // Deliberately collide across only a few buckets to maximize contention.
                let bucket = i % 4;
                let hash = bucket | ((i.wrapping_mul(0x9E37_79B9_7F4A_7C15)) & !0xFu64);
                let score = ((i as i16) * 37) - 500;
                let eval = ((i as i16) * 53) - 800;
                let mv = sample_move((i % 64) as u8, ((i * 7 + 3) % 64) as u8);
                let depth = (i % 16) as i8 + 1;
                let bound = match i % 3 {
                    0 => TTBound::Upper,
                    1 => TTBound::Lower,
                    _ => TTBound::Exact,
                };
                (hash, score, eval, mv, depth, bound)
            })
            .collect();

        std::thread::scope(|s| {
            for t in 0..4usize {
                let tt_ref = &tt;
                let keys_ref = &keys;
                s.spawn(move || {
                    for iter in 0..10_000usize {
                        let idx = (iter + t * 17) % keys_ref.len();
                        let (h, score, eval, mv, depth, bound) = keys_ref[idx];
                        tt_ref.store_with_eval(h, depth, score as i32, eval as i32, bound, mv, 0);
                        let probe_idx = (iter * 3 + t * 11) % keys_ref.len();
                        let (ph, pscore, peval, pmv, pdepth, pbound) = keys_ref[probe_idx];
                        if let Some(e) = tt_ref.probe(ph) {
                            assert_eq!(e.key, ph);
                            assert_eq!(e.score, pscore, "torn score for key {ph:#x}");
                            assert_eq!(e.eval, peval, "torn eval for key {ph:#x}");
                            assert_eq!(e.best, pmv, "torn best move for key {ph:#x}");
                            assert_eq!(e.depth, pdepth, "torn depth for key {ph:#x}");
                            assert_eq!(e.bound, pbound, "torn bound for key {ph:#x}");
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn resize_is_power_of_two_and_clears() {
        let mut tt = TranspositionTable::new(1);
        assert!(tt.len().is_power_of_two());
        let first_len = tt.len();

        let h = 0x1234_5678_9ABC_DEF0u64;
        tt.store(h, 4, 100, TTBound::Exact, sample_move(0, 8), 0);
        assert!(tt.probe(h).is_some());

        tt.resize(2);
        assert!(tt.len().is_power_of_two());
        assert_eq!(tt.len(), first_len * 2);
        assert!(tt.probe(h).is_none());
        assert_eq!(tt.hashfull(), 0);

        // Zero MB clamps safely to minimum power-of-two size.
        tt.resize(0);
        assert!(tt.len().is_power_of_two());
        assert!(!tt.is_empty());
    }

    #[test]
    fn clear_and_hashfull_respect_age() {
        let mut tt = TranspositionTable::new(1);
        assert_eq!(tt.hashfull(), 0);
        for i in 0..50u64 {
            tt.store(i, 3, 10, TTBound::Exact, sample_move(1, 18), 0);
        }
        assert!(tt.hashfull() > 0);

        tt.new_search();
        assert_eq!(tt.hashfull(), 0);
        // Old entry is still probeable until overwritten.
        assert!(tt.probe(7).is_some());

        tt.clear();
        assert!(tt.probe(7).is_none());
        assert_eq!(tt.hashfull(), 0);
    }

    #[test]
    fn overwrite_policy() {
        let mut tt = TranspositionTable::new(1);
        let h1 = 0x0001_0000_0000_0001u64;
        let h2 = h1 ^ (1u64 << 40); // guaranteed same bucket on 1 MiB table
        let m1 = sample_move(12, 28);
        let m2 = sample_move(6, 21);

        // Store deep entry for h1.
        tt.store(h1, 10, 50, TTBound::Lower, m1, 0);
        // Shallower same-key non-exact store should not overwrite depth/score.
        tt.store(h1, 5, 10, TTBound::Upper, Move::NONE, 0);
        let e = tt.probe(h1).unwrap();
        assert_eq!(e.depth, 10);
        assert_eq!(e.score, 50);
        assert_eq!(e.bound, TTBound::Lower);
        assert_eq!(e.best, m1);

        // Deeper same-key store with Move::NONE preserves previous best move.
        tt.store(h1, 12, 75, TTBound::Lower, Move::NONE, 0);
        let e = tt.probe(h1).unwrap();
        assert_eq!(e.depth, 12);
        assert_eq!(e.score, 75);
        assert_eq!(e.best, m1);

        // Shallower colliding key in same age must not evict deeper entry.
        tt.store(h2, 6, 20, TTBound::Exact, m2, 0);
        assert!(tt.probe(h1).is_some());
        assert!(tt.probe(h2).is_none());

        // Equal/deeper colliding key replaces and does not leak h1's best move.
        tt.store(h2, 12, 25, TTBound::Lower, Move::NONE, 0);
        let e2 = tt.probe(h2).unwrap();
        assert_eq!(e2.best, Move::NONE);
        assert_eq!(e2.score, 25);

        // New age allows shallower entry to replace stale entry.
        tt.new_search();
        tt.store(h1, 2, -30, TTBound::Exact, m1, 0);
        let e1 = tt.probe(h1).unwrap();
        assert_eq!(e1.depth, 2);
        assert_eq!(e1.score, -30);

        // Deep Exact entry must not be downgraded by a shallower non-exact or exact store.
        tt.store(h1, 10, 120, TTBound::Exact, m1, 0);
        tt.store(h1, 8, 90, TTBound::Lower, m2, 0);
        let e1 = tt.probe(h1).unwrap();
        assert_eq!(e1.bound, TTBound::Exact);
        assert_eq!(e1.depth, 10);
        assert_eq!(e1.score, 120);
        assert_eq!(e1.best, m1);

        tt.store(h1, 6, 40, TTBound::Exact, m2, 0);
        let e1 = tt.probe(h1).unwrap();
        assert_eq!(e1.bound, TTBound::Exact);
        assert_eq!(e1.depth, 10);
        assert_eq!(e1.score, 120);

        // Non-exact entry IS upgraded by an Exact entry for the same key.
        tt.store(h2, 10, 15, TTBound::Lower, m2, 0);
        tt.store(h2, 4, 22, TTBound::Exact, m2, 0);
        let e2 = tt.probe(h2).unwrap();
        assert_eq!(e2.bound, TTBound::Exact);
        assert_eq!(e2.depth, 4);
        assert_eq!(e2.score, 22);
    }
}
