//! Alpha-beta PVS search with Lazy SMP, iterative deepening, aspiration windows, lockless TT,
//! static eval caching, improving heuristic, IIR, ProbCut, singular extensions, SEE move
//! ordering/pruning, quiet-check-exempt futility/LMP pruning, continuation history, history malus,
//! pseudo-legal main-node movegen, and LMR.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use crate::eval::evaluate;
use crate::movegen::{generate_captures, generate_legal, generate_pseudo_legal};
use crate::nnue::{Accumulator, Network};
use crate::position::Position;
use crate::tb::{self, Tablebases, Wdl};
use crate::tt::{TTBound, TranspositionTable, score_from_tt};
use crate::types::{
    BENCH_FENS, Color, MAX_PLY, Move, MoveList, Piece, SCORE_INF, SCORE_MATE, SCORE_MATE_IN_MAX,
    SCORE_NONE,
};

const MAX_HISTORY: i32 = 16_384;
const MAX_THREADS: usize = 64;
const CONT_HIST_SIZE: usize = 2 * 6 * 64 * 6 * 64; // [prev_color][prev_piece][prev_to][piece][to]
const MVV_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 20_000];
const FUTILITY_MARGINS: [i32; 4] = [0, 120, 240, 380];
const SCORE_TT_MOVE: i32 = 10_000_000;
const SCORE_CAPTURE_BASE: i32 = 1_000_000;
const SCORE_PROMO_BASE: i32 = 1_000_000;
const SCORE_KILLER_1: i32 = 900_000;
const SCORE_KILLER_2: i32 = 800_000;
const SCORE_COUNTERMOVE: i32 = 700_000;
const SCORE_BAD_CAPTURE_OFFSET: i32 = 3_000_000;

/// Limits controlling a single search invocation.
#[derive(Copy, Clone, Debug, Default)]
pub struct SearchLimits {
    pub depth: Option<u8>,
    pub nodes: Option<u64>,
    pub movetime_ms: Option<u64>,
    pub soft_ms: Option<u64>,
    pub hard_ms: Option<u64>,
    pub infinite: bool,
}

/// Snapshot emitted after each completed iterative-deepening iteration.
#[derive(Clone, Debug, Default)]
pub struct SearchInfo {
    pub depth: u8,
    pub seldepth: u8,
    pub score: i32,
    pub nodes: u64,
    pub elapsed_ms: u64,
    pub hashfull: usize,
    pub pv: Vec<Move>,
}

struct Heuristics {
    killers: [[Move; 2]; MAX_PLY],
    history: [[[i32; 64]; 64]; 2],
    /// Flat heap-allocated 1-ply continuation history table (~576 KiB per thread).
    cont_history: Vec<i16>,
    countermoves: [[[Move; 64]; 64]; 2],
    /// Reusable per-thread 32-byte-aligned NNUE accumulator stack (`MAX_PLY + 4`).
    acc_stack: Box<[Accumulator]>,
}

impl Heuristics {
    fn new() -> Self {
        Self {
            killers: [[Move::NONE; 2]; MAX_PLY],
            history: [[[0i32; 64]; 64]; 2],
            cont_history: vec![0i16; CONT_HIST_SIZE],
            countermoves: [[[Move::NONE; 64]; 64]; 2],
            acc_stack: vec![Accumulator::new(); MAX_PLY + 4].into_boxed_slice(),
        }
    }

    fn clear(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.history = [[[0i32; 64]; 64]; 2];
        self.cont_history.fill(0);
        self.countermoves = [[[Move::NONE; 64]; 64]; 2];
    }

    fn prepare_search(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        for side in &mut self.history {
            for from in side {
                for cell in from {
                    *cell /= 2;
                }
            }
        }
        for cell in &mut self.cont_history {
            *cell /= 2;
        }
    }
}

struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn build_lmr_table() -> [[i32; 64]; MAX_PLY] {
    let mut lmr = [[0i32; 64]; MAX_PLY];
    for (d, row) in lmr.iter_mut().enumerate().skip(1) {
        let ln_d = (d as f64).ln();
        for (m, cell) in row.iter_mut().enumerate().skip(1) {
            let reduction = 0.77 + ln_d * (m as f64).ln() / 2.36;
            *cell = reduction.max(0.0) as i32;
        }
    }
    lmr
}

/// Per-thread search context borrowing the shared lockless transposition table.
pub struct SearchCtx<'a> {
    tt: &'a TranspositionTable,
    ext_stop: &'a AtomicBool,
    local_stop: &'a AtomicBool,
    shared_nodes: Option<&'a AtomicU64>,
    lmr: &'a [[i32; 64]; MAX_PLY],
    heur: &'a mut Heuristics,
    net: Option<&'a Network>,
    use_nnue: bool,
    tb: Option<&'a Tablebases>,
    use_tb: bool,
    acc_ply: usize,
    #[cfg(test)]
    verify_acc: bool,
    thread_id: usize,
    stopped: bool,
    nodes: u64,
    last_reported_nodes: u64,
    seldepth: u8,
    start: Instant,
    limits: SearchLimits,
    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    prev_moves: [Move; MAX_PLY],
    prev_pieces: [Option<Piece>; MAX_PLY],
    eval_stack: [i32; MAX_PLY],
    double_exts: [u8; MAX_PLY],
}

/// Stateful chess searcher owning a lockless shared TT and configurable Lazy SMP thread count.
pub struct Searcher {
    pub tt: TranspositionTable,
    stop: Arc<AtomicBool>,
    threads: usize,
    heur: Heuristics,
    helper_heurs: Vec<Heuristics>,
    lmr: [[i32; 64]; MAX_PLY],
    nnue: Option<Arc<Network>>,
    use_nnue: bool,
    tb: Option<Arc<Tablebases>>,
    use_tb: bool,
    #[cfg(test)]
    verify_acc: bool,
}

impl Searcher {
    /// Create a searcher with a transposition table of `tt_mb` MiB.
    pub fn new(tt_mb: usize) -> Self {
        Self::with_stop_flag(tt_mb, Arc::new(AtomicBool::new(false)))
    }

    /// Create a searcher sharing an external atomic stop flag.
    pub fn with_stop_flag(tt_mb: usize, stop: Arc<AtomicBool>) -> Self {
        Self {
            tt: TranspositionTable::new(tt_mb),
            stop,
            threads: 1,
            heur: Heuristics::new(),
            helper_heurs: Vec::new(),
            lmr: build_lmr_table(),
            nnue: None,
            use_nnue: false,
            tb: None,
            use_tb: false,
            #[cfg(test)]
            verify_acc: false,
        }
    }

    /// Attach or replace the NNUE network (clears TT to avoid stale cached static evals).
    pub fn set_nnue(&mut self, net: Option<Arc<Network>>) {
        self.nnue = net;
        self.tt.clear();
    }

    /// Enable or disable NNUE evaluation (clears TT when toggled).
    pub fn set_use_nnue(&mut self, enabled: bool) {
        if self.use_nnue != enabled {
            self.use_nnue = enabled;
            self.tt.clear();
        }
    }

    /// Returns `true` when NNUE is enabled and a network is loaded.
    pub fn use_nnue(&self) -> bool {
        self.use_nnue && self.nnue.is_some()
    }

    /// Returns `true` when an NNUE network is loaded.
    pub fn has_nnue(&self) -> bool {
        self.nnue.is_some()
    }

    /// Attach or replace the endgame tablebases.
    pub fn set_tb(&mut self, tb: Option<Arc<Tablebases>>) {
        self.tb = tb;
    }

    /// Enable or disable endgame tablebase probing.
    pub fn set_use_tb(&mut self, enabled: bool) {
        self.use_tb = enabled;
    }

    /// Returns `true` when TB probing is enabled and tablebases are loaded.
    pub fn use_tb(&self) -> bool {
        self.use_tb && self.tb.is_some()
    }

    /// Returns `true` when endgame tablebases are loaded.
    pub fn has_tb(&self) -> bool {
        self.tb.is_some()
    }

    /// Return a clone of the atomic stop flag.
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    /// Replace the atomic stop flag (used when handing the searcher to a worker thread).
    pub fn set_stop_flag(&mut self, stop: Arc<AtomicBool>) {
        self.stop = stop;
    }

    /// Configure the Lazy SMP thread count (`1..=64`).
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.clamp(1, MAX_THREADS);
        self.helper_heurs.truncate(self.threads - 1);
    }

    /// Return the configured Lazy SMP thread count.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Resize the transposition table (clears its contents).
    pub fn resize_tt(&mut self, mb: usize) {
        self.tt.resize(mb);
    }

    /// Clear TT and all search heuristics.
    pub fn clear(&mut self) {
        self.tt.clear();
        self.heur.clear();
        for h in &mut self.helper_heurs {
            h.clear();
        }
    }

    /// Run a fixed-depth search across [`BENCH_FENS`] and return `(total_nodes, elapsed_ms)`.
    pub fn bench(&mut self, depth: u8) -> (u64, u64) {
        self.clear();
        let saved_stop = Arc::clone(&self.stop);
        self.stop = Arc::new(AtomicBool::new(false));
        let start = Instant::now();
        let mut total_nodes = 0u64;
        let limits = SearchLimits {
            depth: Some(depth.max(1)),
            ..SearchLimits::default()
        };
        for fen in BENCH_FENS {
            if let Ok(mut pos) = Position::from_fen(fen) {
                let (_mv, info) = self.search(&mut pos, limits);
                total_nodes = total_nodes.saturating_add(info.nodes);
            }
        }
        self.stop = saved_stop;
        (total_nodes, start.elapsed().as_millis() as u64)
    }

    /// Search `pos` under `limits` and return `(best_move, final_info)`.
    pub fn search(&mut self, pos: &mut Position, limits: SearchLimits) -> (Move, SearchInfo) {
        self.search_with_cb(pos, limits, |_| {})
    }

    /// Search `pos` under `limits`, invoking `on_info` after each completed depth on thread 0.
    pub fn search_with_cb<F>(
        &mut self,
        pos: &mut Position,
        limits: SearchLimits,
        mut on_info: F,
    ) -> (Move, SearchInfo)
    where
        F: FnMut(&SearchInfo),
    {
        self.tt.new_search();
        self.heur.prepare_search();

        let net_ref = self.nnue.as_deref();
        let use_nnue = self.use_nnue && net_ref.is_some();
        let tb_ref = self.tb.as_deref();
        let use_tb = self.use_tb && tb_ref.is_some();
        #[cfg(test)]
        let verify_acc = self.verify_acc;

        let num_threads = self.threads.clamp(1, MAX_THREADS);
        if num_threads == 1 {
            let local_stop = AtomicBool::new(false);
            let mut ctx = SearchCtx::with_eval(
                &self.tt,
                &self.stop,
                &local_stop,
                None,
                &self.lmr,
                &mut self.heur,
                net_ref,
                use_nnue,
                tb_ref,
                use_tb,
                0,
                limits,
            );
            #[cfg(test)]
            {
                ctx.verify_acc = verify_acc;
            }
            return ctx.search_root(pos, &mut on_info);
        }

        let local_stop = AtomicBool::new(false);
        let shared_nodes = AtomicU64::new(0);
        let num_helpers = num_threads - 1;
        if self.helper_heurs.len() < num_helpers {
            self.helper_heurs.resize_with(num_helpers, Heuristics::new);
        } else if self.helper_heurs.len() > num_helpers {
            self.helper_heurs.truncate(num_helpers);
        }
        for h in &mut self.helper_heurs {
            h.prepare_search();
        }

        let tt = &self.tt;
        let ext_stop = &self.stop;
        let lmr = &self.lmr;
        let main_heur = &mut self.heur;
        let helper_heurs = &mut self.helper_heurs;

        let (best_move, mut best_info) = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(num_helpers);
            let helper_limits = SearchLimits {
                depth: limits.depth,
                nodes: None,
                movetime_ms: None,
                soft_ms: None,
                hard_ms: None,
                infinite: limits.infinite,
            };

            for (idx, helper_heur) in helper_heurs.iter_mut().enumerate() {
                let tid = idx + 1;
                let mut helper_pos = pos.clone();
                let local_stop_ref = &local_stop;
                let shared_nodes_ref = &shared_nodes;
                handles.push(scope.spawn(move || {
                    let mut ctx = SearchCtx::with_eval(
                        tt,
                        ext_stop,
                        local_stop_ref,
                        Some(shared_nodes_ref),
                        lmr,
                        helper_heur,
                        net_ref,
                        use_nnue,
                        tb_ref,
                        use_tb,
                        tid,
                        helper_limits,
                    );
                    #[cfg(test)]
                    {
                        ctx.verify_acc = verify_acc;
                    }
                    ctx.search_helper(&mut helper_pos)
                }));
            }

            let res = {
                let _stop_guard = StopOnDrop(&local_stop);
                let mut main_ctx = SearchCtx::with_eval(
                    tt,
                    ext_stop,
                    &local_stop,
                    Some(&shared_nodes),
                    lmr,
                    main_heur,
                    net_ref,
                    use_nnue,
                    tb_ref,
                    use_tb,
                    0,
                    limits,
                );
                #[cfg(test)]
                {
                    main_ctx.verify_acc = verify_acc;
                }
                main_ctx.search_root(pos, &mut on_info)
            };

            let mut total_nodes = res.1.nodes;
            for h in handles {
                if let Ok(hn) = h.join() {
                    total_nodes = total_nodes.saturating_add(hn);
                }
            }
            let mut info = res.1;
            info.nodes = total_nodes;
            (res.0, info)
        });

        best_info.hashfull = self.tt.hashfull();
        (best_move, best_info)
    }
}

impl<'a> SearchCtx<'a> {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn new(
        tt: &'a TranspositionTable,
        ext_stop: &'a AtomicBool,
        local_stop: &'a AtomicBool,
        shared_nodes: Option<&'a AtomicU64>,
        lmr: &'a [[i32; 64]; MAX_PLY],
        heur: &'a mut Heuristics,
        thread_id: usize,
        limits: SearchLimits,
    ) -> Self {
        Self::with_eval(
            tt,
            ext_stop,
            local_stop,
            shared_nodes,
            lmr,
            heur,
            None,
            false,
            None,
            false,
            thread_id,
            limits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_eval(
        tt: &'a TranspositionTable,
        ext_stop: &'a AtomicBool,
        local_stop: &'a AtomicBool,
        shared_nodes: Option<&'a AtomicU64>,
        lmr: &'a [[i32; 64]; MAX_PLY],
        heur: &'a mut Heuristics,
        net: Option<&'a Network>,
        use_nnue: bool,
        tb: Option<&'a Tablebases>,
        use_tb: bool,
        thread_id: usize,
        limits: SearchLimits,
    ) -> Self {
        Self {
            tt,
            ext_stop,
            local_stop,
            shared_nodes,
            lmr,
            heur,
            net,
            use_nnue,
            tb,
            use_tb,
            acc_ply: 0,
            #[cfg(test)]
            verify_acc: false,
            thread_id,
            stopped: false,
            nodes: 0,
            last_reported_nodes: 0,
            seldepth: 0,
            start: Instant::now(),
            limits,
            pv_table: [[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            prev_moves: [Move::NONE; MAX_PLY],
            prev_pieces: [None; MAX_PLY],
            eval_stack: [SCORE_NONE; MAX_PLY],
            double_exts: [0; MAX_PLY],
        }
    }

    #[inline(always)]
    fn refresh_root_acc(&mut self, pos: &Position) {
        self.acc_ply = 0;
        if self.use_nnue
            && let Some(net) = self.net
        {
            self.heur.acc_stack[0].refresh(net, pos);
        }
    }

    #[inline(always)]
    fn push_acc(
        &mut self,
        pos_after: &Position,
        mv: Move,
        us: Color,
        moved: Option<Piece>,
        captured: Option<Piece>,
    ) {
        if self.use_nnue
            && let Some(net) = self.net
        {
            let moved_piece = moved.expect("legal move must have moving piece");
            let parent_idx = self.acc_ply;
            debug_assert!(parent_idx + 1 < self.heur.acc_stack.len());
            let (left, right) = self.heur.acc_stack.split_at_mut(parent_idx + 1);
            right[0].apply_move_from_parent_with_pos(
                net,
                &left[parent_idx],
                pos_after,
                mv,
                us,
                moved_piece,
                captured,
            );
            self.acc_ply = parent_idx + 1;
        }
    }

    #[inline(always)]
    fn pop_acc(&mut self) {
        if self.use_nnue && self.net.is_some() {
            debug_assert!(self.acc_ply > 0);
            self.acc_ply -= 1;
        }
    }

    #[inline(always)]
    fn eval_pos(&self, pos: &Position) -> i32 {
        if self.use_nnue
            && let Some(net) = self.net
        {
            let acc = &self.heur.acc_stack[self.acc_ply];
            #[cfg(debug_assertions)]
            {
                let mut fresh = Accumulator::new();
                fresh.refresh(net, pos);
                let hl = net.hl();
                debug_assert_eq!(
                    &acc.vals[0][..hl],
                    &fresh.vals[0][..hl],
                    "stale white NNUE accumulator at acc_ply={} fen={}",
                    self.acc_ply,
                    pos.to_fen()
                );
                debug_assert_eq!(
                    &acc.vals[1][..hl],
                    &fresh.vals[1][..hl],
                    "stale black NNUE accumulator at acc_ply={} fen={}",
                    self.acc_ply,
                    pos.to_fen()
                );
            }
            #[cfg(all(test, not(debug_assertions)))]
            if self.verify_acc {
                let mut fresh = Accumulator::new();
                fresh.refresh(net, pos);
                let hl = net.hl();
                assert_eq!(
                    &acc.vals[0][..hl],
                    &fresh.vals[0][..hl],
                    "stale white NNUE accumulator at acc_ply={} fen={}",
                    self.acc_ply,
                    pos.to_fen()
                );
                assert_eq!(
                    &acc.vals[1][..hl],
                    &fresh.vals[1][..hl],
                    "stale black NNUE accumulator at acc_ply={} fen={}",
                    self.acc_ply,
                    pos.to_fen()
                );
            }
            acc.evaluate_with_count(
                net,
                pos.side_to_move(),
                pos.all_occupancy().count_ones() as usize,
            )
        } else {
            evaluate(pos)
        }
    }

    #[inline(always)]
    fn flush_shared_nodes(&mut self) {
        if let Some(sn) = self.shared_nodes {
            let delta = self.nodes.saturating_sub(self.last_reported_nodes);
            if delta > 0 {
                sn.fetch_add(delta, Ordering::Relaxed);
                self.last_reported_nodes = self.nodes;
            }
        }
    }

    fn search_helper(&mut self, pos: &mut Position) -> u64 {
        let mut root_moves = MoveList::new();
        generate_legal(pos, &mut root_moves);
        if root_moves.is_empty() {
            return 0;
        }
        self.refresh_root_acc(pos);

        let max_depth = self
            .limits
            .depth
            .unwrap_or((MAX_PLY - 1) as u8)
            .clamp(1, (MAX_PLY - 1) as u8);
        let mut prev_score = 0i32;
        let asp_min_depth = 5 - (self.thread_id % 2) as i32;

        for depth in 1..=max_depth {
            if self.local_stop.load(Ordering::Relaxed) || self.ext_stop.load(Ordering::Relaxed) {
                break;
            }
            // Slight depth diversity so helpers populate deeper TT bounds ahead of thread 0.
            if depth > 1 && depth < max_depth && (depth as usize + self.thread_id) % 3 == 0 {
                continue;
            }

            self.seldepth = 0;
            let score = if depth as i32 >= asp_min_depth && prev_score.abs() < SCORE_MATE_IN_MAX {
                self.search_aspiration(pos, depth as i32, prev_score)
            } else {
                self.alpha_beta(
                    pos,
                    depth as i32,
                    -SCORE_INF,
                    SCORE_INF,
                    0,
                    true,
                    Move::NONE,
                )
            };
            self.flush_shared_nodes();
            if self.stopped {
                break;
            }
            prev_score = score;
        }

        self.flush_shared_nodes();
        self.nodes
    }

    fn search_root<F>(&mut self, pos: &mut Position, on_info: &mut F) -> (Move, SearchInfo)
    where
        F: FnMut(&SearchInfo),
    {
        let mut root_moves = MoveList::new();
        generate_legal(pos, &mut root_moves);
        if root_moves.is_empty() {
            let score = if pos.in_check() { -SCORE_MATE } else { 0 };
            let info = SearchInfo {
                depth: 0,
                seldepth: 0,
                score,
                nodes: 0,
                elapsed_ms: 0,
                hashfull: self.tt.hashfull(),
                pv: Vec::new(),
            };
            return (Move::NONE, info);
        }

        if self.use_tb
            && let Some(tb) = self.tb
            && let Some((tb_mv, wdl, dtm)) = tb::root_best_move(tb, pos)
        {
            let score = match wdl {
                Wdl::Win => SCORE_MATE - dtm as i32,
                Wdl::Loss => -SCORE_MATE + dtm as i32,
                Wdl::Draw => 0,
            };
            let info = SearchInfo {
                depth: 1,
                seldepth: 1,
                score,
                nodes: 1,
                elapsed_ms: self.start.elapsed().as_millis() as u64,
                hashfull: self.tt.hashfull(),
                pv: vec![tb_mv],
            };
            self.nodes = 1;
            self.flush_shared_nodes();
            on_info(&info);
            if self.limits.infinite && self.limits.depth.is_none() && self.limits.nodes.is_none() {
                self.local_stop.store(true, Ordering::Release);
                while !self.ext_stop.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            }
            return (tb_mv, info);
        }

        self.refresh_root_acc(pos);

        let mut best_move = root_moves.get(0);
        let mut best_info = SearchInfo {
            depth: 0,
            seldepth: 0,
            score: 0,
            nodes: 0,
            elapsed_ms: 0,
            hashfull: self.tt.hashfull(),
            pv: vec![best_move],
        };

        let max_depth = self
            .limits
            .depth
            .unwrap_or((MAX_PLY - 1) as u8)
            .clamp(1, (MAX_PLY - 1) as u8);
        let soft_ms = self.limits.soft_ms.or(self.limits.movetime_ms);
        let timed = self.limits.movetime_ms.is_some()
            || self.limits.soft_ms.is_some()
            || self.limits.hard_ms.is_some();
        let mut prev_score = 0i32;

        for depth in 1..=max_depth {
            if depth > 1
                && (self.ext_stop.load(Ordering::Relaxed)
                    || self.local_stop.load(Ordering::Relaxed))
            {
                break;
            }
            self.seldepth = 0;

            let score = if depth >= 5 && prev_score.abs() < SCORE_MATE_IN_MAX {
                self.search_aspiration(pos, depth as i32, prev_score)
            } else {
                self.alpha_beta(
                    pos,
                    depth as i32,
                    -SCORE_INF,
                    SCORE_INF,
                    0,
                    true,
                    Move::NONE,
                )
            };
            self.flush_shared_nodes();

            if self.stopped {
                // Keep the last fully completed iteration; if depth 1 was interrupted, keep seeded move.
                if depth == 1 && !self.pv_table[0][0].is_none() {
                    let pv = self.extract_pv(pos, best_move);
                    if let Some(&m) = pv.first() {
                        best_move = m;
                    }
                    best_info.pv = pv;
                    best_info.nodes = self.nodes;
                    best_info.elapsed_ms = self.start.elapsed().as_millis() as u64;
                }
                break;
            }

            let pv = self.extract_pv(pos, best_move);
            if let Some(&m) = pv.first() {
                best_move = m;
            }
            prev_score = score;
            let elapsed_ms = self.start.elapsed().as_millis() as u64;
            let reported_nodes = self
                .shared_nodes
                .map_or(self.nodes, |sn| sn.load(Ordering::Relaxed).max(self.nodes));
            best_info = SearchInfo {
                depth,
                seldepth: self.seldepth.max(depth),
                score,
                nodes: reported_nodes,
                elapsed_ms,
                hashfull: self.tt.hashfull(),
                pv,
            };
            on_info(&best_info);

            // Proven shortest-mate early exit: stop promptly on timed/unbounded searches once
            // we have searched at least 2 plies past the mating distance, except under `go infinite`.
            if !self.limits.infinite && score.abs() >= SCORE_MATE_IN_MAX {
                let mate_ply = (SCORE_MATE - score.abs()).max(0) as u8;
                if (timed || self.limits.depth.is_none()) && depth >= mate_ply.saturating_add(2) {
                    break;
                }
            }

            if let Some(soft) = soft_ms
                && elapsed_ms >= soft
            {
                break;
            }
            if let Some(max_nodes) = self.limits.nodes
                && self.nodes >= max_nodes
            {
                break;
            }
        }

        // Strict UCI `go infinite`: never emit `bestmove` before `stop` even if `max_depth` completes.
        if self.limits.infinite && self.limits.depth.is_none() && self.limits.nodes.is_none() {
            self.local_stop.store(true, Ordering::Release);
            while !self.ext_stop.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }

        // Guarantee we always return a legal move on non-terminal root positions.
        if best_move.is_none() {
            best_move = root_moves.get(0);
            best_info.pv = vec![best_move];
        }
        best_info.nodes = self.nodes;
        best_info.elapsed_ms = self.start.elapsed().as_millis() as u64;
        best_info.hashfull = self.tt.hashfull();
        (best_move, best_info)
    }

    fn search_aspiration(&mut self, pos: &mut Position, depth: i32, prev_score: i32) -> i32 {
        let mut delta = 25i32 + ((self.thread_id % 4) as i32) * 5;
        let mut alpha = (prev_score - delta).max(-SCORE_INF);
        let mut beta = (prev_score + delta).min(SCORE_INF);
        loop {
            let score = self.alpha_beta(pos, depth, alpha, beta, 0, true, Move::NONE);
            if self.stopped {
                return 0;
            }
            if score <= alpha {
                if alpha <= -SCORE_INF {
                    return score;
                }
                if delta >= 1000 {
                    alpha = -SCORE_INF;
                } else {
                    alpha = (alpha - delta).max(-SCORE_INF);
                }
            } else if score >= beta {
                if beta >= SCORE_INF {
                    return score;
                }
                if delta >= 1000 {
                    beta = SCORE_INF;
                } else {
                    beta = (beta + delta).min(SCORE_INF);
                }
            } else {
                return score;
            }
            delta = (delta * 2).min(SCORE_INF);
        }
    }

    #[inline(always)]
    fn should_stop(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        if let Some(max_nodes) = self.limits.nodes
            && self.nodes >= max_nodes
        {
            self.stopped = true;
            return true;
        }
        if (self.nodes & 255) == 0 {
            if self.local_stop.load(Ordering::Relaxed) || self.ext_stop.load(Ordering::Relaxed) {
                self.stopped = true;
                return true;
            }
            if self.thread_id == 0
                && let Some(hard) = self.limits.hard_ms.or(self.limits.movetime_ms)
                && self.start.elapsed().as_millis() as u64 >= hard
            {
                self.stopped = true;
                return true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn alpha_beta(
        &mut self,
        pos: &mut Position,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        allow_null: bool,
        excluded: Move,
    ) -> i32 {
        let in_singular = !excluded.is_none();
        if !in_singular {
            self.pv_len[ply] = 0;
            self.double_exts[ply] = if ply > 0 {
                self.double_exts[ply - 1]
            } else {
                0
            };
        }
        let is_pv = beta - alpha > 1;
        let in_check = pos.in_check();

        // Check extension before dropping into qsearch so we never stand-pat in check.
        if in_check && !in_singular && ply < MAX_PLY - 2 && depth < (MAX_PLY - 2) as i32 {
            depth += 1;
        }

        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply);
        }

        self.nodes += 1;
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }

        if ply > 0 && self.should_stop() {
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return if in_check { 0 } else { self.eval_pos(pos) };
        }

        if ply > 0 {
            if pos.is_repetition() {
                return 0;
            }
            if pos.halfmove() >= 100 {
                let mut check_moves = MoveList::new();
                generate_legal(pos, &mut check_moves);
                if check_moves.is_empty() {
                    return if in_check {
                        -SCORE_MATE + ply as i32
                    } else {
                        0
                    };
                }
                return 0;
            }

            // Mate distance pruning.
            alpha = alpha.max(-SCORE_MATE + ply as i32);
            beta = beta.min(SCORE_MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }

            // 50-move-safe exact endgame tablebase cutoff (never cached in TT because
            // Zobrist hash omits halfmove clock).
            if self.use_tb
                && !in_singular
                && let Some(tb) = self.tb
                && let Some(tb_score) = tb::probe_score(tb, pos, ply)
            {
                return tb_score;
            }
        }

        let orig_alpha = alpha;
        let hash = pos.hash();
        let tt_entry = self.tt.probe(hash);
        let (tt_move, tt_depth, tt_bound, tt_score) = match tt_entry {
            Some(entry) => (
                entry.best,
                entry.depth as i32,
                entry.bound,
                score_from_tt(entry.score, ply),
            ),
            None => (Move::NONE, 0, TTBound::None, SCORE_NONE),
        };

        if !in_singular && !is_pv && ply > 0 && tt_depth >= depth && tt_bound != TTBound::None {
            match tt_bound {
                TTBound::Exact => return tt_score,
                TTBound::Lower if tt_score >= beta => return tt_score,
                TTBound::Upper if tt_score <= alpha => return tt_score,
                _ => {}
            }
        }

        // Static eval caching via TT and improving heuristic (`eval[ply] > eval[ply - 2]`).
        let static_eval = if in_check {
            SCORE_NONE
        } else if let Some(entry) = tt_entry
            && entry.eval != SCORE_NONE as i16
        {
            entry.eval as i32
        } else {
            self.eval_pos(pos)
        };
        self.eval_stack[ply] = static_eval;

        let improving = if in_check || static_eval == SCORE_NONE {
            false
        } else if ply >= 2 && self.eval_stack[ply - 2] != SCORE_NONE {
            static_eval > self.eval_stack[ply - 2]
        } else if ply >= 4 && self.eval_stack[ply - 4] != SCORE_NONE {
            static_eval > self.eval_stack[ply - 4]
        } else {
            false
        };

        // Internal Iterative Reductions (IIR): reduce depth when no TT move is available.
        if !in_singular && depth >= 4 && tt_move.is_none() {
            depth -= 1;
        }

        // Reverse futility pruning (static null-move pruning), adjusted by improving.
        if !in_singular
            && !is_pv
            && !in_check
            && ply > 0
            && depth <= 6
            && beta.abs() < SCORE_MATE_IN_MAX
        {
            let margin = (if improving { 65 } else { 85 }) * depth;
            if static_eval - margin >= beta {
                return static_eval - margin;
            }
        }

        // Razoring.
        if !in_singular
            && !is_pv
            && !in_check
            && ply > 0
            && depth <= 2
            && alpha.abs() < SCORE_MATE_IN_MAX
        {
            let margin = 200 + 150 * depth;
            if static_eval + margin < alpha {
                let q = self.qsearch(pos, alpha, beta, ply);
                if self.stopped {
                    return 0;
                }
                if q < alpha {
                    return q;
                }
            }
        }

        // Null-move pruning (R = 2 + depth / 6).
        let stm = pos.side_to_move();
        if !in_singular
            && !is_pv
            && !in_check
            && allow_null
            && ply > 0
            && depth >= 3
            && beta.abs() < SCORE_MATE_IN_MAX
            && static_eval >= beta
            && pos.has_non_pawn_material(stm)
        {
            let r = 2 + depth / 6;
            self.prev_moves[ply] = Move::NONE;
            self.prev_pieces[ply] = None;
            pos.make_null_move();
            let null_score = -self.alpha_beta(
                pos,
                depth - 1 - r,
                -beta,
                -beta + 1,
                ply + 1,
                false,
                Move::NONE,
            );
            pos.undo_null_move();
            if self.stopped {
                return 0;
            }
            if null_score >= beta {
                return if null_score >= SCORE_MATE_IN_MAX {
                    beta
                } else {
                    null_score
                };
            }
        }

        // ProbCut: prune when a winning capture passes qsearch and a reduced search >= beta + 180.
        if !in_singular
            && !is_pv
            && !in_check
            && ply > 0
            && depth >= 5
            && beta.abs() < SCORE_MATE_IN_MAX
            && static_eval != SCORE_NONE
        {
            let probcut_beta = beta + 180;
            let tt_allows_probcut = tt_depth < depth - 3 || tt_score >= probcut_beta;
            if probcut_beta < SCORE_MATE_IN_MAX && tt_allows_probcut {
                let mut pc_moves = MoveList::new();
                generate_captures(pos, &mut pc_moves);
                let mut pc_scores = [0i32; 256];
                for (i, slot) in pc_scores.iter_mut().take(pc_moves.len()).enumerate() {
                    *slot = self.score_capture(pos, pc_moves.get(i));
                }
                let threshold = probcut_beta - static_eval;
                for i in 0..pc_moves.len() {
                    let mut best_idx = i;
                    let mut best_ord = pc_scores[i];
                    for (j, &ord) in pc_scores
                        .iter()
                        .enumerate()
                        .take(pc_moves.len())
                        .skip(i + 1)
                    {
                        if ord > best_ord {
                            best_ord = ord;
                            best_idx = j;
                        }
                    }
                    if best_idx != i {
                        pc_moves.swap(i, best_idx);
                        pc_scores.swap(i, best_idx);
                    }
                    let pcmv = pc_moves.get(i);
                    if !pos.see(pcmv, threshold) {
                        continue;
                    }
                    let moved_piece = pos.piece_on(pcmv.from()).map(|(_, p)| p);
                    let captured_piece = pos.captured_piece(pcmv);
                    if !pos.make_move(pcmv) {
                        continue;
                    }
                    self.push_acc(pos, pcmv, stm, moved_piece, captured_piece);
                    self.prev_moves[ply] = pcmv;
                    self.prev_pieces[ply] = moved_piece;
                    let mut pc_score =
                        -self.qsearch(pos, -probcut_beta, -probcut_beta + 1, ply + 1);
                    if !self.stopped && pc_score >= probcut_beta {
                        pc_score = -self.alpha_beta(
                            pos,
                            depth - 4,
                            -probcut_beta,
                            -probcut_beta + 1,
                            ply + 1,
                            true,
                            Move::NONE,
                        );
                    }
                    pos.unmake_move();
                    self.pop_acc();
                    if self.stopped {
                        return 0;
                    }
                    if pc_score >= probcut_beta {
                        if pc_score < SCORE_MATE_IN_MAX {
                            self.tt.store_with_eval(
                                hash,
                                (depth - 3).min(127) as i8,
                                pc_score,
                                static_eval,
                                TTBound::Lower,
                                pcmv,
                                ply,
                            );
                        }
                        return if pc_score >= SCORE_MATE_IN_MAX {
                            beta
                        } else {
                            pc_score
                        };
                    }
                }
            }
        }

        // Pseudo-legal main-node movegen (legality checked lazily via `make_move`).
        let mut moves = MoveList::new();
        generate_pseudo_legal(pos, &mut moves);

        let prev_mv = if ply > 0 {
            self.prev_moves[ply - 1]
        } else {
            Move::NONE
        };
        let prev_piece = if ply > 0 {
            self.prev_pieces[ply - 1]
        } else {
            None
        };
        let prev_color = stm.flip().index();
        let prev_to = prev_mv.to().index();
        let have_prev = !prev_mv.is_none() && prev_piece.is_some();

        let mut scores = [0i32; 256];
        for (i, slot) in scores.iter_mut().take(moves.len()).enumerate() {
            *slot = self.score_move(
                pos,
                moves.get(i),
                tt_move,
                ply,
                prev_mv,
                prev_color,
                prev_piece,
            );
        }

        let futility_base =
            if !is_pv && !in_check && ply > 0 && depth <= 3 && static_eval != SCORE_NONE {
                Some(
                    static_eval + FUTILITY_MARGINS[depth as usize] + if improving { 60 } else { 0 },
                )
            } else {
                None
            };
        let lmp_cutoff = if !is_pv && !in_check && ply > 0 && depth <= 3 {
            lmp_limit(depth, improving)
        } else {
            usize::MAX
        };

        let mut best_score = -SCORE_INF;
        let mut best_move = Move::NONE;
        let mut quiets_tried = [(Move::NONE, Piece::Pawn); 64];
        let mut quiets_count = 0usize;
        let mut legal_count = 0usize;

        for i in 0..moves.len() {
            // Selection sort: pick best remaining move lazily so cutoffs avoid sorting the tail.
            let mut best_idx = i;
            let mut best_ord = scores[i];
            for (j, &ord) in scores.iter().enumerate().take(moves.len()).skip(i + 1) {
                if ord > best_ord {
                    best_ord = ord;
                    best_idx = j;
                }
            }
            if best_idx != i {
                moves.swap(i, best_idx);
                scores.swap(i, best_idx);
            }

            let mv = moves.get(i);
            if in_singular && mv == excluded {
                continue;
            }
            let is_quiet = !mv.is_tactical();
            let is_killer = mv == self.heur.killers[ply][0] || mv == self.heur.killers[ply][1];
            let is_counter = !prev_mv.is_none()
                && mv == self.heur.countermoves[stm.index()][prev_mv.from().index()][prev_to];

            // Futility, LMP, and low-depth SEE pruning (only after at least one legal move,
            // never at PV/in-check/mate lines, and always exempting checks via `pos.gives_check`).
            if legal_count >= 1 && !is_pv && !in_check && ply > 0 && best_score > -SCORE_MATE_IN_MAX
            {
                let mut checked_gc = false;
                let mut mv_gc = false;
                let mut is_check_move = || {
                    if !checked_gc {
                        mv_gc = pos.gives_check(mv);
                        checked_gc = true;
                    }
                    mv_gc
                };

                if is_quiet && !is_killer && !is_counter {
                    if let Some(fval) = futility_base
                        && alpha.abs() < SCORE_MATE_IN_MAX
                        && fval <= alpha
                        && !is_check_move()
                    {
                        continue;
                    }
                    if legal_count >= lmp_cutoff && !is_check_move() {
                        continue;
                    }
                }

                if depth <= 6 && alpha < SCORE_MATE_IN_MAX {
                    if is_quiet {
                        if depth <= 4 && !is_check_move() && !pos.see(mv, -20 * depth * depth) {
                            continue;
                        }
                    } else if best_ord < 0 && !is_check_move() && !pos.see(mv, -90 * depth) {
                        continue;
                    }
                }
            }

            // Singular Extensions (with double extension and multi-cut).
            let mut ext = 0i32;
            let mut add_dext = 0u8;
            if depth >= 7
                && ply > 0
                && !in_singular
                && !tt_move.is_none()
                && mv == tt_move
                && tt_depth >= depth - 3
                && matches!(tt_bound, TTBound::Lower | TTBound::Exact)
                && tt_score.abs() < SCORE_MATE_IN_MAX
                && ply < MAX_PLY - 4
            {
                let r_beta = (tt_score - 2 * depth).max(-SCORE_MATE + 1);
                let r_depth = (depth - 1) / 2;
                let s = self.alpha_beta(pos, r_depth, r_beta - 1, r_beta, ply, false, mv);
                if self.stopped {
                    return 0;
                }
                if s < r_beta {
                    ext = 1;
                    if s < r_beta - 25
                        && !is_pv
                        && self.double_exts[ply] < 5
                        && ply < MAX_PLY - 6
                        && depth < (MAX_PLY - 4) as i32
                    {
                        ext = 2;
                        add_dext = 1;
                    }
                } else if r_beta >= beta {
                    return r_beta;
                }
            }

            let moved_piece = pos.piece_on(mv.from()).map(|(_, p)| p);
            let captured_piece = pos.captured_piece(mv);
            if !pos.make_move(mv) {
                continue;
            }
            self.push_acc(pos, mv, stm, moved_piece, captured_piece);
            self.double_exts[ply] = self.double_exts[ply].saturating_add(add_dext);
            self.prev_moves[ply] = mv;
            self.prev_pieces[ply] = moved_piece;
            let gives_check = pos.in_check();
            legal_count += 1;

            let new_depth = (depth - 1 + ext).min((MAX_PLY - 2) as i32);
            let score = if legal_count == 1 {
                -self.alpha_beta(pos, new_depth, -beta, -alpha, ply + 1, true, Move::NONE)
            } else {
                let mut r = 0i32;
                if depth >= 3 && legal_count >= 3 && is_quiet && !in_check && !gives_check {
                    r = self.lmr[(depth as usize).min(MAX_PLY - 1)][legal_count.min(63)];
                    if is_pv {
                        r -= 1;
                    }
                    if !improving {
                        r += 1;
                    }
                    if is_killer || is_counter {
                        r -= 1;
                    }
                    let mut hist_score =
                        self.heur.history[stm.index()][mv.from().index()][mv.to().index()];
                    if have_prev && let (Some(pp), Some(mp)) = (prev_piece, moved_piece) {
                        hist_score += self.heur.cont_history
                            [cont_idx(prev_color, pp.index(), prev_to, mp.index(), mv.to().index())]
                            as i32;
                    }
                    r -= hist_score / 8192;
                    r = r.clamp(0, (new_depth - 1).max(0));
                }

                let mut s = if r > 0 {
                    -self.alpha_beta(
                        pos,
                        new_depth - r,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        true,
                        Move::NONE,
                    )
                } else {
                    alpha + 1
                };
                if !self.stopped && s > alpha {
                    s = -self.alpha_beta(
                        pos,
                        new_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        true,
                        Move::NONE,
                    );
                    if !self.stopped && s > alpha && s < beta {
                        s = -self.alpha_beta(
                            pos,
                            new_depth,
                            -beta,
                            -alpha,
                            ply + 1,
                            true,
                            Move::NONE,
                        );
                    }
                }
                s
            };

            pos.unmake_move();
            self.pop_acc();
            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
            }

            if score > alpha {
                alpha = score;
                if !in_singular {
                    self.pv_table[ply][0] = mv;
                    let child_len = if ply + 1 < MAX_PLY {
                        self.pv_len[ply + 1].min(MAX_PLY - 1)
                    } else {
                        0
                    };
                    for k in 0..child_len {
                        self.pv_table[ply][k + 1] = self.pv_table[ply + 1][k];
                    }
                    self.pv_len[ply] = child_len + 1;
                }

                if alpha >= beta {
                    if is_quiet {
                        if self.heur.killers[ply][0] != mv {
                            self.heur.killers[ply][1] = self.heur.killers[ply][0];
                            self.heur.killers[ply][0] = mv;
                        }
                        if !prev_mv.is_none() {
                            self.heur.countermoves[stm.index()][prev_mv.from().index()][prev_to] =
                                mv;
                        }
                        let bonus = (depth * depth).min(400) * 16;
                        update_history(
                            &mut self.heur.history[stm.index()][mv.from().index()][mv.to().index()],
                            bonus,
                        );
                        if have_prev && let (Some(pp), Some(mp)) = (prev_piece, moved_piece) {
                            let idx = cont_idx(
                                prev_color,
                                pp.index(),
                                prev_to,
                                mp.index(),
                                mv.to().index(),
                            );
                            update_cont_history(&mut self.heur.cont_history[idx], bonus);
                        }
                        // History malus for quiet moves tried before the cutoff.
                        for &(qmv, qpiece) in &quiets_tried[..quiets_count] {
                            update_history(
                                &mut self.heur.history[stm.index()][qmv.from().index()]
                                    [qmv.to().index()],
                                -bonus,
                            );
                            if have_prev && let Some(pp) = prev_piece {
                                let idx = cont_idx(
                                    prev_color,
                                    pp.index(),
                                    prev_to,
                                    qpiece.index(),
                                    qmv.to().index(),
                                );
                                update_cont_history(&mut self.heur.cont_history[idx], -bonus);
                            }
                        }
                    }
                    break;
                }
            }

            if is_quiet && quiets_count < quiets_tried.len() {
                quiets_tried[quiets_count] = (mv, moved_piece.unwrap_or(Piece::Pawn));
                quiets_count += 1;
            }
        }

        if legal_count == 0 {
            return if in_check {
                -SCORE_MATE + ply as i32
            } else {
                0
            };
        }

        if !in_singular {
            let bound = if best_score <= orig_alpha {
                TTBound::Upper
            } else if best_score >= beta {
                TTBound::Lower
            } else {
                TTBound::Exact
            };
            let store_move = if bound == TTBound::Upper {
                if tt_move.is_none() {
                    best_move
                } else {
                    tt_move
                }
            } else {
                best_move
            };
            self.tt.store_with_eval(
                hash,
                depth.min(127) as i8,
                best_score,
                static_eval,
                bound,
                store_move,
                ply,
            );
        }

        best_score
    }

    fn qsearch(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }
        if ply > 0 && self.should_stop() {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return if pos.in_check() {
                0
            } else {
                self.eval_pos(pos)
            };
        }
        if ply > 0 && pos.is_repetition() {
            return 0;
        }

        let in_check = pos.in_check();
        let mut best_score = -SCORE_INF;
        let mut stand_pat = SCORE_NONE;

        if !in_check {
            if ply > 0 && pos.halfmove() >= 100 {
                return 0;
            }
            if ply > 0
                && self.use_tb
                && let Some(tb) = self.tb
                && let Some(tb_score) = tb::probe_score(tb, pos, ply)
            {
                return tb_score;
            }
            stand_pat = self.eval_pos(pos);
            best_score = stand_pat;
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let mut moves = MoveList::new();
        if in_check {
            generate_legal(pos, &mut moves);
            if moves.is_empty() {
                return -SCORE_MATE + ply as i32;
            }
            if ply > 0 && pos.halfmove() >= 100 {
                return 0;
            }
            if ply > 0
                && self.use_tb
                && let Some(tb) = self.tb
                && let Some(tb_score) = tb::probe_score(tb, pos, ply)
            {
                return tb_score;
            }
        } else {
            generate_captures(pos, &mut moves);
        }

        let mut scores = [0i32; 256];
        for (i, slot) in scores.iter_mut().take(moves.len()).enumerate() {
            *slot = self.score_capture(pos, moves.get(i));
        }

        for i in 0..moves.len() {
            let mut best_idx = i;
            let mut best_ord = scores[i];
            for (j, &ord) in scores.iter().enumerate().take(moves.len()).skip(i + 1) {
                if ord > best_ord {
                    best_ord = ord;
                    best_idx = j;
                }
            }
            if best_idx != i {
                moves.swap(i, best_idx);
                scores.swap(i, best_idx);
            }

            let mv = moves.get(i);

            // Delta + SEE pruning on non-promotion captures when not in check (skip when searching for mate).
            if !in_check && !mv.is_promotion() && alpha < SCORE_MATE_IN_MAX {
                let victim = pos.captured_piece(mv).unwrap_or(Piece::Pawn);
                if stand_pat + MVV_VALUES[victim.index()] + 200 < alpha {
                    continue;
                }
                if !pos.see(mv, 0) {
                    continue;
                }
            }

            let us = pos.side_to_move();
            let moved_piece = pos.piece_on(mv.from()).map(|(_, p)| p);
            let captured_piece = pos.captured_piece(mv);
            if in_check {
                let _ok = pos.make_move(mv);
                debug_assert!(_ok);
            } else if !pos.make_move(mv) {
                continue;
            }
            self.push_acc(pos, mv, us, moved_piece, captured_piece);

            let score = -self.qsearch(pos, -beta, -alpha, ply + 1);
            pos.unmake_move();
            self.pop_acc();
            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        best_score
    }

    #[inline(always)]
    fn score_capture(&self, pos: &Position, mv: Move) -> i32 {
        let mut score = 0i32;
        if mv.is_capture() {
            let victim = pos.captured_piece(mv).unwrap_or(Piece::Pawn);
            let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
            score +=
                SCORE_CAPTURE_BASE + MVV_VALUES[victim.index()] * 10 - MVV_VALUES[attacker.index()];
        }
        if let Some(promo) = mv.promotion() {
            score += SCORE_PROMO_BASE + MVV_VALUES[promo.index()] * 10;
        }
        score
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn score_move(
        &self,
        pos: &Position,
        mv: Move,
        tt_move: Move,
        ply: usize,
        prev_mv: Move,
        prev_color: usize,
        prev_piece: Option<Piece>,
    ) -> i32 {
        if !tt_move.is_none() && mv == tt_move {
            return SCORE_TT_MOVE;
        }
        if mv.is_tactical() {
            let base = self.score_capture(pos, mv);
            return if pos.see(mv, 0) {
                base
            } else {
                base - SCORE_BAD_CAPTURE_OFFSET
            };
        }
        if mv == self.heur.killers[ply][0] {
            return SCORE_KILLER_1;
        }
        if mv == self.heur.killers[ply][1] {
            return SCORE_KILLER_2;
        }
        let stm = pos.side_to_move().index();
        if !prev_mv.is_none()
            && mv == self.heur.countermoves[stm][prev_mv.from().index()][prev_mv.to().index()]
        {
            return SCORE_COUNTERMOVE;
        }
        let mut score = self.heur.history[stm][mv.from().index()][mv.to().index()];
        if !prev_mv.is_none()
            && let Some(pp) = prev_piece
            && let Some((_, mp)) = pos.piece_on(mv.from())
        {
            let idx = cont_idx(
                prev_color,
                pp.index(),
                prev_mv.to().index(),
                mp.index(),
                mv.to().index(),
            );
            score += self.heur.cont_history[idx] as i32;
        }
        score
    }

    /// Extract the principal variation starting from `self.pv_table[0]`, extending from TT,
    /// and verifying every move is legal before returning with `pos` unchanged.
    fn extract_pv(&self, pos: &mut Position, fallback: Move) -> Vec<Move> {
        let mut pv = Vec::with_capacity(self.pv_len[0].max(1) + 8);
        let mut seen = Vec::with_capacity(32);
        let mut made = 0usize;
        let mut legal = MoveList::new();

        for &mv in self.pv_table[0].iter().take(self.pv_len[0]) {
            if mv.is_none() {
                break;
            }
            legal.clear();
            generate_legal(pos, &mut legal);
            if !legal.as_slice().contains(&mv) {
                break;
            }
            seen.push(pos.hash());
            let _ok = pos.make_move(mv);
            debug_assert!(_ok);
            made += 1;
            pv.push(mv);
        }

        // Extend truncated PV using legal TT moves while guarding against cycles.
        while pv.len() < 32 {
            let h = pos.hash();
            if seen.contains(&h) {
                break;
            }
            let Some(entry) = self.tt.probe(h) else {
                break;
            };
            let mv = entry.best;
            if mv.is_none() {
                break;
            }
            legal.clear();
            generate_legal(pos, &mut legal);
            if !legal.as_slice().contains(&mv) {
                break;
            }
            seen.push(h);
            let _ok = pos.make_move(mv);
            debug_assert!(_ok);
            made += 1;
            pv.push(mv);
        }

        for _ in 0..made {
            pos.unmake_move();
        }

        if pv.is_empty() && !fallback.is_none() {
            legal.clear();
            generate_legal(pos, &mut legal);
            if legal.as_slice().contains(&fallback) {
                pv.push(fallback);
            }
        }
        pv
    }
}

#[inline(always)]
fn cont_idx(
    prev_color: usize,
    prev_piece: usize,
    prev_to: usize,
    piece: usize,
    to: usize,
) -> usize {
    ((((prev_color * 6 + prev_piece) * 64 + prev_to) * 6) + piece) * 64 + to
}

#[inline(always)]
fn lmp_limit(depth: i32, improving: bool) -> usize {
    let base = match depth {
        1 => 5,
        2 => 9,
        3 => 16,
        _ => usize::MAX,
    };
    if improving {
        base.saturating_add(base / 2)
    } else {
        base
    }
}

#[inline(always)]
fn update_history(entry: &mut i32, bonus: i32) {
    let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
}

#[inline(always)]
fn update_cont_history(entry: &mut i16, bonus: i32) {
    let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    let cur = *entry as i32;
    let next = cur + clamped - (cur * clamped.abs()) / MAX_HISTORY;
    *entry = next.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::parse_uci_move;
    use crate::types::STARTPOS_FEN;

    #[test]
    fn finds_forced_mate_in_1() {
        // Fool's-mate pattern: Black queen delivers Qh4#.
        let mut pos =
            Position::from_fen("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2")
                .unwrap();
        let mut searcher = Searcher::new(1);
        let (mv, info) = searcher.search(
            &mut pos,
            SearchLimits {
                depth: Some(3),
                ..SearchLimits::default()
            },
        );
        assert_eq!(mv.to_uci(), "d8h4", "expected Qh4# mate-in-1");
        assert!(
            info.score >= SCORE_MATE - 2,
            "score={} should be mate-in-1",
            info.score
        );
        assert!(!info.pv.is_empty());
        assert_eq!(info.pv[0], mv);
    }

    #[test]
    fn finds_forced_mate_in_2() {
        // Verified forced mate-in-2 (no mate-in-1, no stalemate):
        // g7 is pinned by Be5; e.g. 1. Qc7 (or 1. Qg3) threatens 2. Qxg7#,
        // Black's only replies are a6/a5/Kg8 which all allow 2. Qxg7#.
        let fen = "7k/p5p1/8/4B3/8/2Q5/8/7K w - - 0 1";
        let mut pos = Position::from_fen(fen).unwrap();
        let mut searcher = Searcher::new(1);
        let (mv, info) = searcher.search(
            &mut pos,
            SearchLimits {
                depth: Some(5),
                ..SearchLimits::default()
            },
        );
        assert_eq!(
            info.score,
            SCORE_MATE - 3,
            "expected mate-in-2 score, got {} (move {})",
            info.score,
            mv.to_uci()
        );
        assert_eq!(info.pv[0], mv);
        assert!(
            info.pv.len() >= 3,
            "expected PV of length >= 3, got {:?}",
            info.pv
        );
        // Verify the returned PV is legal and ends in checkmate after 3 plies.
        let mut verify = Position::from_fen(fen).unwrap();
        for &m in &info.pv[..3] {
            let mut legal = MoveList::new();
            generate_legal(&mut verify, &mut legal);
            assert!(legal.as_slice().contains(&m));
            assert!(verify.make_move(m));
        }
        let mut reply = MoveList::new();
        generate_legal(&mut verify, &mut reply);
        assert!(
            verify.in_check() && reply.is_empty(),
            "PV must end in checkmate"
        );
    }

    #[test]
    fn wins_hanging_queen() {
        // White queen on d1 can capture undefended Black queen on d5.
        let mut pos =
            Position::from_fen("rnb1kbnr/ppp1pppp/8/3q4/8/8/PPP1PPPP/RNBQKBNR w KQkq - 0 1")
                .unwrap();
        let mut searcher = Searcher::new(1);
        let (mv, info) = searcher.search(
            &mut pos,
            SearchLimits {
                depth: Some(4),
                ..SearchLimits::default()
            },
        );
        assert_eq!(mv.to_uci(), "d1d5", "expected Qxd5 winning hanging queen");
        assert!(
            info.score > 500,
            "expected huge material advantage, got {}",
            info.score
        );
    }

    #[test]
    fn respects_depth_and_nodes_limits() {
        let mut pos = Position::from_fen(STARTPOS_FEN).unwrap();
        let mut searcher = Searcher::new(1);

        let (mv1, info1) = searcher.search(
            &mut pos,
            SearchLimits {
                depth: Some(3),
                ..SearchLimits::default()
            },
        );
        assert!(!mv1.is_none());
        assert_eq!(info1.depth, 3);

        let (mv2, info2) = searcher.search(
            &mut pos,
            SearchLimits {
                nodes: Some(500),
                ..SearchLimits::default()
            },
        );
        assert!(!mv2.is_none());
        assert!(
            info2.nodes <= 505,
            "expected stop near 500 nodes, got {}",
            info2.nodes
        );
    }

    #[test]
    fn handles_stalemate_and_repetition() {
        // Stalemate: Black king on h8, White queen on g6, White king on f7 -> no legal Black moves, not in check.
        let mut stalemate = Position::from_fen("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1").unwrap();
        let mut searcher = Searcher::new(1);
        let (mv, info) = searcher.search(
            &mut stalemate,
            SearchLimits {
                depth: Some(3),
                ..SearchLimits::default()
            },
        );
        assert!(mv.is_none());
        assert_eq!(info.score, 0);

        // Build a repetition position: Nf3 Nf6 Ng1 Ng8.
        let mut rep = Position::startpos();
        for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            let m = parse_uci_move(&mut rep, uci).expect("valid startpos move");
            assert!(rep.make_move(m));
        }
        assert!(rep.is_repetition());
        let (mv_r, info_r) = searcher.search(
            &mut rep,
            SearchLimits {
                depth: Some(3),
                ..SearchLimits::default()
            },
        );
        assert!(
            !mv_r.is_none(),
            "must still return a legal move on non-terminal root"
        );
        assert!(info_r.score.abs() < SCORE_MATE_IN_MAX);
    }

    #[test]
    fn halfmove_fifty_move_and_mate_precedence() {
        let mut searcher = Searcher::new(1);

        // At halfmove 99, quiet Qg6-g7# reaches halfmove 100 as checkmate -> mate-in-1 wins.
        let mut mate99 = Position::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 99 50").unwrap();
        let (mv, info) = searcher.search(
            &mut mate99,
            SearchLimits {
                depth: Some(4),
                ..SearchLimits::default()
            },
        );
        assert_eq!(mv.to_uci(), "g6g7");
        assert_eq!(info.score, SCORE_MATE - 1);

        // At halfmove 99, with no mate-in-1, any quiet move reaches halfmove 100 draw -> score 0.
        let mut draw99 = Position::from_fen("7k/8/5K2/8/8/8/5Q2/8 w - - 99 50").unwrap();
        let (mv_d, info_d) = searcher.search(
            &mut draw99,
            SearchLimits {
                depth: Some(5),
                ..SearchLimits::default()
            },
        );
        assert!(!mv_d.is_none());
        assert_eq!(info_d.score, 0);

        // At halfmove 97, forced mate-in-2 lands on halfmove 100 checkmate -> still mate-in-2.
        let mut mate97 = Position::from_fen("7k/8/5K2/8/8/8/5Q2/8 w - - 97 50").unwrap();
        let (mv_m2, info_m2) = searcher.search(
            &mut mate97,
            SearchLimits {
                depth: Some(5),
                ..SearchLimits::default()
            },
        );
        assert!(!mv_m2.is_none());
        assert_eq!(info_m2.score, SCORE_MATE - 3);
    }

    #[test]
    fn finds_forced_mate_in_3_and_respects_stop() {
        let mut searcher = Searcher::new(1);
        let mut pos = Position::from_fen("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1").unwrap();
        let (mv, info) = searcher.search(
            &mut pos,
            SearchLimits {
                depth: Some(6),
                ..SearchLimits::default()
            },
        );
        assert_eq!(
            info.score,
            SCORE_MATE - 5,
            "expected mate-in-3, got {}",
            info.score
        );
        assert_eq!(info.pv[0], mv);
        assert!(info.pv.len() >= 5);

        // Pre-set stop flag and tiny node budget must still return a legal move safely.
        let stop = Arc::new(AtomicBool::new(true));
        let mut stopped_searcher = Searcher::with_stop_flag(1, stop);
        let mut sp = Position::startpos();
        let (mv_s, _info_s) = stopped_searcher.search(
            &mut sp,
            SearchLimits {
                depth: Some(10),
                ..SearchLimits::default()
            },
        );
        assert!(!mv_s.is_none());

        let (mv_n1, _info_n1) = searcher.search(
            &mut sp,
            SearchLimits {
                nodes: Some(1),
                ..SearchLimits::default()
            },
        );
        assert!(!mv_n1.is_none());
    }

    #[test]
    fn lazy_smp_four_threads_legal_and_joins() {
        let mut searcher = Searcher::new(2);
        searcher.set_threads(4);
        assert_eq!(searcher.threads(), 4);

        let fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1",
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut legal = MoveList::new();
            generate_legal(&mut pos, &mut legal);
            let (mv, info) = searcher.search(
                &mut pos,
                SearchLimits {
                    depth: Some(6),
                    ..SearchLimits::default()
                },
            );
            assert!(
                legal.as_slice().contains(&mv),
                "Lazy SMP returned illegal move {} for {fen}",
                mv.to_uci()
            );
            assert!(!info.pv.is_empty());
            assert_eq!(info.pv[0], mv);
            assert!(info.nodes > 0);
        }

        // Timed multi-threaded run must also stop and join cleanly.
        let mut pos = Position::startpos();
        let mut legal = MoveList::new();
        generate_legal(&mut pos, &mut legal);
        let (mv, info) = searcher.search(
            &mut pos,
            SearchLimits {
                movetime_ms: Some(100),
                ..SearchLimits::default()
            },
        );
        assert!(legal.as_slice().contains(&mv));
        assert!(info.elapsed_ms < 2_000);
    }

    #[test]
    fn proven_mate_early_exit_on_movetime() {
        let mut searcher = Searcher::new(1);
        let mut pos = Position::from_fen("7k/p5p1/8/4B3/8/2Q5/8/7K w - - 0 1").unwrap();
        let (mv, info) = searcher.search(
            &mut pos,
            SearchLimits {
                movetime_ms: Some(5_000),
                ..SearchLimits::default()
            },
        );
        assert!(!mv.is_none());
        assert_eq!(info.score, SCORE_MATE - 3);
        assert_eq!(info.depth, 5);
        assert!(
            info.elapsed_ms < 2_000,
            "expected early exit before 5s movetime, took {} ms",
            info.elapsed_ms
        );
    }

    #[test]
    fn continuation_history_and_pseudo_legal_edge_cases() {
        let mut searcher = Searcher::new(1);
        // Complex position with pins, castling rights, en passant target, and promotions.
        let fens = [
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 1 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "2r3k1/1q1nbppp/r3p3/3pP3/pPpP4/P1Q2N2/2RN1PPP/2R4K b - b3 0 23",
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let (mv, info) = searcher.search(
                &mut pos,
                SearchLimits {
                    depth: Some(5),
                    ..SearchLimits::default()
                },
            );
            let mut verify = Position::from_fen(fen).unwrap();
            let mut legal = MoveList::new();
            generate_legal(&mut verify, &mut legal);
            assert!(legal.as_slice().contains(&mv));
            for &m in &info.pv {
                legal.clear();
                generate_legal(&mut verify, &mut legal);
                assert!(legal.as_slice().contains(&m));
                assert!(verify.make_move(m));
            }
        }
    }

    #[test]
    fn infinite_waits_for_stop_on_forced_mate() {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_trigger = Arc::clone(&stop);
        let done = Arc::new(AtomicBool::new(false));
        let done_check = Arc::clone(&done);

        let handle = std::thread::spawn(move || {
            let mut searcher = Searcher::with_stop_flag(1, stop);
            let mut pos = Position::from_fen("7k/p5p1/8/4B3/8/2Q5/8/7K w - - 0 1").unwrap();
            let res = searcher.search(
                &mut pos,
                SearchLimits {
                    infinite: true,
                    ..SearchLimits::default()
                },
            );
            done_check.store(true, Ordering::Release);
            res
        });

        std::thread::sleep(std::time::Duration::from_millis(120));
        assert!(
            !done.load(Ordering::Acquire),
            "infinite search exited before stop was signalled"
        );
        stop_trigger.store(true, Ordering::Release);
        let (mv, info) = handle.join().unwrap();
        assert!(!mv.is_none());
        assert_eq!(info.score, SCORE_MATE - 3);
    }

    #[test]
    fn lazy_smp_reuses_helper_heuristics_across_searches() {
        let mut searcher = Searcher::new(1);
        assert!(searcher.helper_heurs.is_empty());

        searcher.set_threads(4);
        let mut pos = Position::startpos();
        let limits = SearchLimits {
            depth: Some(7),
            ..SearchLimits::default()
        };
        let _ = searcher.search(&mut pos, limits);
        assert_eq!(searcher.helper_heurs.len(), 3);
        let first_ptr = searcher.helper_heurs.as_ptr();

        let _ = searcher.search(&mut pos, limits);
        assert_eq!(searcher.helper_heurs.as_ptr(), first_ptr);
        assert!(
            searcher.helper_heurs.iter().any(|h| {
                h.history
                    .iter()
                    .flat_map(|s| s.iter())
                    .flat_map(|r| r.iter())
                    .any(|&v| v != 0)
            }),
            "expected helpers to retain warmed history across searches"
        );

        searcher.clear();
        assert!(searcher.helper_heurs.iter().all(|h| {
            h.history
                .iter()
                .flat_map(|s| s.iter())
                .flat_map(|r| r.iter())
                .all(|&v| v == 0)
                && h.cont_history.iter().all(|&v| v == 0)
        }));

        searcher.set_threads(1);
        assert!(searcher.helper_heurs.is_empty());
    }

    #[test]
    fn qsearch_delta_pruning_preserves_mate_captures() {
        // After 1. Qh6? no — direct mate-in-1 by capturing a pawn on f7 inside qsearch at high alpha.
        let mut searcher = Searcher::new(1);
        let mut pos = Position::from_fen(
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1",
        )
        .unwrap();
        let local_stop = AtomicBool::new(false);
        let mut ctx = SearchCtx::new(
            &searcher.tt,
            &searcher.stop,
            &local_stop,
            None,
            &searcher.lmr,
            &mut searcher.heur,
            0,
            SearchLimits::default(),
        );
        let q = ctx.qsearch(&mut pos, SCORE_MATE - 2, SCORE_MATE - 1, 0);
        assert_eq!(q, SCORE_MATE - 1, "qsearch must not delta-prune Qxf7#");
    }

    #[test]
    fn see_move_ordering_tiers_and_mvv_lva() {
        // e4d5: PxR (defended by e6) -> winning SEE; a1a6: RxR (defended by b7) -> equal SEE;
        // f3h4: NxP (undefended) -> winning SEE; d1d5: QxR (defended by e6) -> losing SEE.
        let pos = Position::from_fen("4k3/1p6/r3p3/3r4/4P2p/5N2/8/R2QK3 w - - 0 1").unwrap();
        let mut searcher = Searcher::new(1);
        let mut legal = MoveList::new();
        let mut tmp = pos.clone();
        generate_legal(&mut tmp, &mut legal);
        let find = |uci: &str| {
            legal
                .as_slice()
                .iter()
                .copied()
                .find(|m| m.to_uci() == uci)
                .unwrap_or_else(|| panic!("missing move {uci}"))
        };

        let good_pxr = find("e4d5"); // PxR: SEE +400
        let eq_rxr = find("a1a6"); // RxR: SEE 0
        let good_nxp = find("f3h4"); // NxP: SEE +100
        let bad_qxr = find("d1d5"); // QxR defended by e6: SEE -400
        let quiet_k = find("e1e2");
        let quiet_k2 = find("e1f2");
        let quiet_c = find("a1b1");
        let quiet_h = find("e1f1");

        let local_stop = AtomicBool::new(false);
        let ctx = SearchCtx::new(
            &searcher.tt,
            &searcher.stop,
            &local_stop,
            None,
            &searcher.lmr,
            &mut searcher.heur,
            0,
            SearchLimits::default(),
        );
        ctx.heur.killers[0][0] = quiet_k;
        ctx.heur.killers[0][1] = quiet_k2;
        let prev_mv = find("e1f1"); // arbitrary non-none prev move
        ctx.heur.countermoves[pos.side_to_move().index()][prev_mv.from().index()]
            [prev_mv.to().index()] = quiet_c;

        assert!(pos.see(good_pxr, 0));
        assert!(pos.see(eq_rxr, 0), "RxR traded is equal SEE == 0");
        assert!(
            pos.see(good_nxp, 0),
            "NxP undefended must be winning SEE > 0"
        );
        assert!(
            !pos.see(bad_qxr, 0),
            "QxR defended by pawn must be losing SEE < 0"
        );

        let s = |mv, tt| ctx.score_move(&pos, mv, tt, 0, prev_mv, 1, Some(Piece::Pawn));
        // TT move is strictly highest even when it is a losing capture.
        assert!(s(bad_qxr, bad_qxr) > s(good_pxr, Move::NONE));
        // Good captures (with MVV-LVA ordering among them) beat killers, countermove, and quiets.
        assert!(s(good_pxr, Move::NONE) > s(eq_rxr, Move::NONE));
        assert!(s(eq_rxr, Move::NONE) > s(good_nxp, Move::NONE));
        assert!(s(good_nxp, Move::NONE) > s(quiet_k, Move::NONE));
        assert!(s(quiet_k, Move::NONE) > s(quiet_k2, Move::NONE));
        assert!(s(quiet_k2, Move::NONE) > s(quiet_c, Move::NONE));
        assert!(s(quiet_c, Move::NONE) > s(quiet_h, Move::NONE));
        // Losing captures sit strictly below all quiets.
        assert!(s(quiet_h, Move::NONE) > s(bad_qxr, Move::NONE));
    }

    #[test]
    fn qsearch_see_pruning_skips_losing_capture() {
        // White queen on d1 can play losing Nxd5? No, Qxd5 where d5 pawn is defended by e6 pawn.
        // Without SEE pruning, qsearch would evaluate Qxd5 (+100 - 900); with stand_pat,
        // wait: a rook on h1 capturing a pawn on h5 defended by g6 pawn is a losing capture
        // where delta pruning (stand_pat + 100 + 200 >= alpha) does NOT prune it, so SEE pruning must.
        let mut pos = Position::from_fen("4k3/8/6p1/7p/8/8/8/4K2R w - - 0 1").unwrap();
        let mut searcher = Searcher::new(1);
        let local_stop = AtomicBool::new(false);
        let mut ctx = SearchCtx::new(
            &searcher.tt,
            &searcher.stop,
            &local_stop,
            None,
            &searcher.lmr,
            &mut searcher.heur,
            0,
            SearchLimits::default(),
        );
        let stand_pat = evaluate(&pos);
        // Set alpha = stand_pat + 50 so delta pruning (stand_pat + 100 + 200 >= alpha) cannot fire,
        // and only SEE pruning skips the losing capture Rxh5.
        let q = ctx.qsearch(&mut pos, stand_pat + 50, stand_pat + 60, 0);
        assert_eq!(
            q, stand_pat,
            "qsearch must not spend nodes exploring losing Rxh5"
        );
        assert_eq!(
            ctx.nodes, 1,
            "expected only the root qsearch node after SEE-pruning Rxh5"
        );
    }

    #[test]
    fn deep_singular_and_probcut_search_is_legal_and_safe() {
        // Kiwipete at depth 9 exercises singular extensions, double extensions, multi-cut, and ProbCut.
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        let mut searcher = Searcher::new(4);
        let mut pos = Position::from_fen(fen).unwrap();
        let (mv, info) = searcher.search(
            &mut pos,
            SearchLimits {
                depth: Some(9),
                ..SearchLimits::default()
            },
        );
        let mut verify = Position::from_fen(fen).unwrap();
        let mut legal = MoveList::new();
        generate_legal(&mut verify, &mut legal);
        assert!(legal.as_slice().contains(&mv));
        assert_eq!(info.depth, 9);
        assert!(!info.pv.is_empty());
        assert_eq!(info.pv[0], mv);
        for &m in &info.pv {
            legal.clear();
            generate_legal(&mut verify, &mut legal);
            assert!(legal.as_slice().contains(&m));
            assert!(verify.make_move(m));
        }

        // Losing-only-move non-PV position: must return exact mate distance, never stalemate/bogus score.
        let mate_in_1_victim = "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1";
        let mut mp = Position::from_fen(mate_in_1_victim).unwrap();
        let (mmv, minfo) = searcher.search(
            &mut mp,
            SearchLimits {
                depth: Some(4),
                ..SearchLimits::default()
            },
        );
        assert!(mmv.is_none());
        assert_eq!(minfo.score, -SCORE_MATE);
    }

    #[test]
    fn quiet_check_exemption_finds_discovered_check_mate() {
        // White has R vs R+N+3P (static_eval well below 0), so at depth 3 with alpha=0, beta=1
        // futility pruning (static_eval + 380 <= 0) fires for all quiet moves after legal_count >= 1.
        // Putting quiet move h1g1 first via killer ensures e1e8# must be saved by pos.gives_check.
        let fen = "6k1/5ppp/8/8/8/8/r1n5/4R2K w - - 0 1";
        let mut pos = Position::from_fen(fen).unwrap();
        let mut searcher = Searcher::new(1);
        let (mv, info) = searcher.search(
            &mut pos,
            SearchLimits {
                depth: Some(4),
                ..SearchLimits::default()
            },
        );
        assert_eq!(mv.to_uci(), "e1e8", "expected quiet check Re8#");
        assert_eq!(info.score, SCORE_MATE - 1);

        // Clear TT so the non-PV node actually runs move ordering and futility pruning.
        searcher.clear();
        let local_stop = AtomicBool::new(false);
        let mut ctx = SearchCtx::new(
            &searcher.tt,
            &searcher.stop,
            &local_stop,
            None,
            &searcher.lmr,
            &mut searcher.heur,
            0,
            SearchLimits::default(),
        );
        let mut legal = MoveList::new();
        generate_legal(&mut pos, &mut legal);
        let killer = legal
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == "h1g1")
            .unwrap();
        ctx.heur.killers[1][0] = killer;
        assert!(
            evaluate(&pos) + FUTILITY_MARGINS[3] <= 0,
            "test setup must trigger futility pruning margin at alpha=0"
        );
        let s = ctx.alpha_beta(&mut pos, 3, 0, 1, 1, false, Move::NONE);
        assert_eq!(
            s,
            SCORE_MATE - 2,
            "quiet check Re8# must not be pruned by futility"
        );
    }

    #[test]
    fn nnue_parity_embedded_model_matches_meta_json() {
        let net = Network::from_bytes(include_bytes!("../data/matfish_hl256_quiet4m.mfnn"))
            .expect("embedded matfish_hl256_quiet4m.mfnn must parse cleanly");
        assert_eq!(net.hl(), 256);
        assert_eq!(net.qa(), 255);
        assert_eq!(net.qb(), 64);
        assert_eq!(net.scale(), 400);

        // Exact reference quant_i64_cp values from crates/matfish/data/matfish_hl256_quiet4m.mfnn.meta.json
        let refs = [
            ("3R4/5pk1/6p1/7p/4B2P/2rP2P1/5PK1/8 w - - 11 60", 657),
            ("8/p3k3/5p1p/1P1r4/P6P/2p2bK1/5P2/8 b - - 1 38", 1070),
            (
                "r2k3r/ppp3pp/5p2/3P1b2/1b6/1P6/PB3PPP/2RK3R w - - 2 19",
                -650,
            ),
            (
                "r1bqk3/1pp2p2/3b1n1r/1Pnp2N1/4p2P/2Q3P1/PB1PP1B1/RN2KR2 b Qq - 4 16",
                59,
            ),
            (
                "r1b1k2r/b1qnnp2/p3p1pp/1p1pP3/1P1P1PPB/5N2/2N1B2P/R2Q1K1R w kq b6 0 22",
                68,
            ),
        ];

        for (fen, expected) in refs {
            let pos = Position::from_fen(fen).unwrap();
            let got = crate::nnue::evaluate_position(&net, &pos);
            assert_eq!(got, expected, "NNUE quant_i64 mismatch for {fen}");
        }
    }

    #[test]
    fn nnue_incremental_accumulator_matches_fresh_refresh_across_bench_fens() {
        let net = Arc::new(
            Network::from_bytes(include_bytes!("../data/matfish_hl256_quiet4m.mfnn"))
                .expect("embedded matfish_hl256_quiet4m.mfnn must parse cleanly"),
        );
        let mut searcher = Searcher::new(4);
        searcher.set_nnue(Some(net));
        searcher.set_use_nnue(true);
        searcher.verify_acc = true;

        let mut total_nodes = 0u64;
        for fen in BENCH_FENS {
            searcher.clear();
            let mut pos = Position::from_fen(fen).unwrap();
            let (mv, info) = searcher.search(
                &mut pos,
                SearchLimits {
                    depth: Some(3),
                    ..SearchLimits::default()
                },
            );
            assert!(!mv.is_none(), "no move found for {fen}");
            assert!(info.nodes > 0);
            total_nodes += info.nodes;
        }
        assert!(total_nodes > 0);

        // Also verify incremental accumulator parity under 4-thread Lazy SMP.
        searcher.set_threads(4);
        for fen in &BENCH_FENS[..4] {
            searcher.clear();
            let mut pos = Position::from_fen(fen).unwrap();
            let (mv, info) = searcher.search(
                &mut pos,
                SearchLimits {
                    depth: Some(5),
                    ..SearchLimits::default()
                },
            );
            assert!(!mv.is_none(), "no 4T move found for {fen}");
            assert!(info.nodes > 0);
        }
    }

    #[test]
    fn tb_search_integration_kbnk_underpromo_and_fifty_move_fallback() {
        let tb_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("matfish-tb")
            .join("data");
        let tb = Arc::new(tb::load_dir(&tb_dir).expect("load matfish-tb data"));

        let mut searcher = Searcher::new(2);
        searcher.set_tb(Some(Arc::clone(&tb)));
        searcher.set_use_tb(true);

        // 1. KPK Rook underpromotion (=R beats =Q stalemate!)
        let mut kpk = Position::from_fen("8/1P6/8/8/8/8/5K2/7k w - - 0 1").unwrap();
        let (mv, info) = searcher.search(
            &mut kpk,
            SearchLimits {
                depth: Some(1),
                ..SearchLimits::default()
            },
        );
        assert_eq!(mv.to_uci(), "b7b8r");
        assert_eq!(info.score, SCORE_MATE - 3);

        // 2. KBNK mate-in-33 (dtm=65) instant root hit
        let raw_kbnk = tb.raw_table(matfish_tb::TbKind::Kbnk);
        let idx = raw_kbnk.iter().position(|&b| b == 65).unwrap();
        let tpos = matfish_tb::movegen::index_to_pos(matfish_tb::TbKind::Kbnk, idx);
        let mut board = [[None; 8]; 8];
        board[(tpos.wk >> 3) as usize][(tpos.wk & 7) as usize] = Some('K');
        board[(tpos.bk >> 3) as usize][(tpos.bk & 7) as usize] = Some('k');
        board[(tpos.p1 >> 3) as usize][(tpos.p1 & 7) as usize] = Some('B');
        board[(tpos.p2 >> 3) as usize][(tpos.p2 & 7) as usize] = Some('N');
        let mut kbnk_fen = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for &cell in &board[r] {
                match cell {
                    Some(ch) => {
                        if empty > 0 {
                            kbnk_fen.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        kbnk_fen.push(ch);
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                kbnk_fen.push((b'0' + empty) as char);
            }
            if r > 0 {
                kbnk_fen.push('/');
            }
        }
        kbnk_fen.push_str(match tpos.stm {
            matfish_tb::Color::White => " w - - 0 1",
            matfish_tb::Color::Black => " b - - 0 1",
        });
        let mut kbnk = Position::from_fen(&kbnk_fen).unwrap();
        let (kmv, kinfo) = searcher.search(
            &mut kbnk,
            SearchLimits {
                depth: Some(1),
                ..SearchLimits::default()
            },
        );
        assert!(!kmv.is_none());
        assert_eq!(kinfo.score, SCORE_MATE - 65);
        assert_eq!(kinfo.nodes, 1);

        // 3. 50-move fallback: halfmove=90 with KRK dtm=21 must NOT return instant TB win
        let raw_krk = tb.raw_table(matfish_tb::TbKind::Krk);
        let ridx = raw_krk.iter().position(|&b| b == 21).unwrap();
        let rpos = matfish_tb::movegen::index_to_pos(matfish_tb::TbKind::Krk, ridx);
        let mut rboard = [[None; 8]; 8];
        rboard[(rpos.wk >> 3) as usize][(rpos.wk & 7) as usize] = Some('K');
        rboard[(rpos.bk >> 3) as usize][(rpos.bk & 7) as usize] = Some('k');
        rboard[(rpos.p1 >> 3) as usize][(rpos.p1 & 7) as usize] = Some('R');
        let mut krk_fen = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for &cell in &rboard[r] {
                match cell {
                    Some(ch) => {
                        if empty > 0 {
                            krk_fen.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        krk_fen.push(ch);
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                krk_fen.push((b'0' + empty) as char);
            }
            if r > 0 {
                krk_fen.push('/');
            }
        }
        let stm_ch = if rpos.stm == matfish_tb::Color::White {
            'w'
        } else {
            'b'
        };
        let mut krk90 = Position::from_fen(&format!("{krk_fen} {stm_ch} - - 90 50")).unwrap();
        let (rmv, rinfo) = searcher.search(
            &mut krk90,
            SearchLimits {
                depth: Some(3),
                ..SearchLimits::default()
            },
        );
        assert!(!rmv.is_none());
        assert!(
            rinfo.nodes > 1,
            "expected fallback to normal search at halfmove=90, got instant TB hit"
        );
        assert_ne!(
            rinfo.score,
            SCORE_MATE - 21,
            "must not claim pure-DTM mate-in-21 when halfmove=90 exceeds 50-move rule"
        );

        // 4. qsearch TB probe catches 0-byte draws (KBK/KK) and KPK promotion stalemate at depth 1
        let mut kbk = Position::from_fen("8/8/4k3/8/8/4K3/4B3/8 w - - 0 1").unwrap();
        let (_, kbk_info) = searcher.search(
            &mut kbk,
            SearchLimits {
                depth: Some(1),
                ..SearchLimits::default()
            },
        );
        assert_eq!(
            kbk_info.score, 0,
            "KBK must score 0 at depth 1 via qsearch TB probe"
        );

        let mut kk = Position::from_fen("8/8/4k3/8/8/4K3/8/8 w - - 0 1").unwrap();
        let (_, kk_info) = searcher.search(
            &mut kk,
            SearchLimits {
                depth: Some(1),
                ..SearchLimits::default()
            },
        );
        assert_eq!(
            kk_info.score, 0,
            "KK must score 0 at depth 1 via qsearch TB probe"
        );

        // KPK halfmove=98: root TB skipped (98+3 > 99), pawn move resets halfmove=0 so
        // qsearch TB probe at depth 1 must find =R mate-in-2 immediately!
        let mut kpk98 = Position::from_fen("8/1P6/8/8/8/8/5K2/7k w - - 98 50").unwrap();
        let (k98_mv, k98_info) = searcher.search(
            &mut kpk98,
            SearchLimits {
                depth: Some(1),
                ..SearchLimits::default()
            },
        );
        assert_eq!(k98_mv.to_uci(), "b7b8r");
        assert_eq!(k98_info.score, SCORE_MATE - 3);
    }
}
