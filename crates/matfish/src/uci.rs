//! UCI protocol driver with non-blocking worker-thread search.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::movegen::parse_uci_move;
use crate::nnue::Network;
use crate::perft::divide;
use crate::position::Position;
use crate::search::{SearchInfo, SearchLimits, Searcher};
use crate::tb::{self, Tablebases};
use crate::types::{Color, SCORE_MATE, SCORE_MATE_IN_MAX, STARTPOS_FEN, Square};

const DEFAULT_HASH_MB: usize = 16;
const MAX_THREADS: usize = 64;
const EMBEDDED_EVAL_NAME: &str = "<embedded>";
const DEFAULT_NNUE_BYTES: &[u8] = include_bytes!("../data/matfish_hl256_quiet4m.mfnn");

fn load_embedded_nnue() -> Option<Arc<Network>> {
    Network::from_bytes(DEFAULT_NNUE_BYTES).ok().map(Arc::new)
}

fn parse_setoption_line(raw_line: &str) -> Option<(String, String)> {
    let mut name_end_tok: Option<usize> = None;
    let mut value_span: Option<(usize, usize)> = None;
    let bytes = raw_line.as_bytes();
    let mut i = 0;

    // Skip the leading `setoption` token.
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }

    // Walk remaining whitespace-delimited tokens while retaining exact byte offsets.
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let tok_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let tok = &raw_line[tok_start..i];
        if tok.eq_ignore_ascii_case("name") && name_end_tok.is_none() {
            name_end_tok = Some(i);
        } else if tok.eq_ignore_ascii_case("value") && value_span.is_none() {
            value_span = Some((tok_start, i));
            break;
        }
    }

    let name_start = name_end_tok?;
    let name_end = value_span.map_or(raw_line.len(), |(vs, _)| vs);
    let name = raw_line[name_start..name_end].trim();
    if name.is_empty() {
        return None;
    }
    let value = value_span
        .map(|(_, ve)| raw_line[ve..].trim())
        .unwrap_or("");
    Some((name.to_string(), value.to_string()))
}

fn parse_bool(value: &str) -> Option<bool> {
    if value.eq_ignore_ascii_case("true") || value == "1" || value.eq_ignore_ascii_case("on") {
        Some(true)
    } else if value.eq_ignore_ascii_case("false")
        || value == "0"
        || value.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

struct UciEngine {
    pos: Position,
    base_fen: String,
    move_history: Vec<String>,
    hash_mb: usize,
    threads: usize,
    use_nnue: bool,
    eval_file: String,
    nnue: Option<Arc<Network>>,
    use_tb: bool,
    tb_path: String,
    tb: Option<Arc<Tablebases>>,
    searcher: Option<Searcher>,
    worker: Option<(Arc<AtomicBool>, JoinHandle<Searcher>)>,
}

impl UciEngine {
    fn new() -> Self {
        let nnue = load_embedded_nnue();
        let (tb, tb_path) = match tb::auto_load() {
            Some((tables, path)) => (Some(Arc::new(tables)), path.to_string_lossy().into_owned()),
            None => (None, String::new()),
        };
        let mut searcher = Searcher::new(DEFAULT_HASH_MB);
        searcher.set_nnue(nnue.clone());
        searcher.set_use_nnue(true);
        searcher.set_tb(tb.clone());
        searcher.set_use_tb(true);

        Self {
            pos: Position::startpos(),
            base_fen: STARTPOS_FEN.to_string(),
            move_history: Vec::new(),
            hash_mb: DEFAULT_HASH_MB,
            threads: 1,
            use_nnue: true,
            eval_file: EMBEDDED_EVAL_NAME.to_string(),
            nnue,
            use_tb: true,
            tb_path,
            tb,
            searcher: Some(searcher),
            worker: None,
        }
    }

    fn stop_and_join(&mut self) {
        if let Some((stop, handle)) = self.worker.take() {
            stop.store(true, Ordering::SeqCst);
            if let Ok(searcher) = handle.join() {
                self.searcher = Some(searcher);
            } else {
                // Recover cleanly if a worker ever panicked.
                let mut s = Searcher::new(self.hash_mb);
                s.set_threads(self.threads);
                s.set_nnue(self.nnue.clone());
                s.set_use_nnue(self.use_nnue);
                s.set_tb(self.tb.clone());
                s.set_use_tb(self.use_tb);
                self.searcher = Some(s);
            }
        }
    }

    fn handle_line(&mut self, line: &str) -> bool {
        let line = line.trim_start_matches('\u{feff}');
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            return true;
        }
        match tokens[0] {
            "uci" => {
                println!("id name matfish 0.1.0");
                println!("id author matfish");
                println!("option name Hash type spin default {DEFAULT_HASH_MB} min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max {MAX_THREADS}");
                println!("option name UseNNUE type check default true");
                println!("option name EvalFile type string default {EMBEDDED_EVAL_NAME}");
                println!("option name UseTB type check default true");
                println!("option name MFTBPath type string default <empty>");
                println!("uciok");
                flush_stdout();
            }
            "isready" => {
                println!("readyok");
                flush_stdout();
            }
            "setoption" => self.cmd_setoption(line),
            "ucinewgame" => {
                self.stop_and_join();
                self.pos = Position::startpos();
                self.base_fen = STARTPOS_FEN.to_string();
                self.move_history.clear();
                if let Some(s) = self.searcher.as_mut() {
                    s.clear();
                }
            }
            "position" => self.cmd_position(&tokens[1..]),
            "go" => self.cmd_go(&tokens[1..]),
            "stop" => self.stop_and_join(),
            "bench" => self.cmd_bench(&tokens[1..]),
            "perft" => self.cmd_perft(&tokens[1..]),
            "d" => self.cmd_display(),
            "quit" => {
                self.stop_and_join();
                return false;
            }
            _ => {}
        }
        true
    }

    fn cmd_setoption(&mut self, raw_line: &str) {
        let Some((name, value)) = parse_setoption_line(raw_line) else {
            return;
        };

        if name.eq_ignore_ascii_case("Hash") {
            if let Ok(mb) = value.parse::<usize>() {
                self.stop_and_join();
                self.hash_mb = mb.clamp(1, 4096);
                if let Some(s) = self.searcher.as_mut() {
                    s.resize_tt(self.hash_mb);
                }
            }
        } else if name.eq_ignore_ascii_case("Threads") {
            if let Ok(n) = value.parse::<usize>() {
                self.stop_and_join();
                self.threads = n.clamp(1, MAX_THREADS);
                if let Some(s) = self.searcher.as_mut() {
                    s.set_threads(self.threads);
                }
            }
        } else if name.eq_ignore_ascii_case("UseNNUE") {
            if let Some(enabled) = parse_bool(&value) {
                self.stop_and_join();
                self.use_nnue = enabled;
                if let Some(s) = self.searcher.as_mut() {
                    s.set_use_nnue(enabled);
                }
                println!(
                    "info string UseNNUE set to {} (network {})",
                    enabled,
                    if self.nnue.is_some() {
                        "loaded"
                    } else {
                        "unavailable"
                    }
                );
                flush_stdout();
            }
        } else if name.eq_ignore_ascii_case("EvalFile") {
            self.stop_and_join();
            let trimmed = value.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(EMBEDDED_EVAL_NAME) {
                self.nnue = load_embedded_nnue();
                self.eval_file = EMBEDDED_EVAL_NAME.to_string();
                if let Some(s) = self.searcher.as_mut() {
                    s.set_nnue(self.nnue.clone());
                }
                println!("info string loaded embedded NNUE network");
            } else {
                match Network::load_file(Path::new(trimmed)) {
                    Ok(net) => {
                        let arc = Arc::new(net);
                        let hl = arc.hl();
                        self.nnue = Some(Arc::clone(&arc));
                        self.eval_file = trimmed.to_string();
                        if let Some(s) = self.searcher.as_mut() {
                            s.set_nnue(Some(arc));
                        }
                        println!("info string loaded NNUE file '{trimmed}' (hl={hl})");
                    }
                    Err(e) => {
                        println!("info string {e}");
                    }
                }
            }
            flush_stdout();
        } else if name.eq_ignore_ascii_case("UseTB") {
            if let Some(enabled) = parse_bool(&value) {
                self.stop_and_join();
                self.use_tb = enabled;
                if let Some(s) = self.searcher.as_mut() {
                    s.set_use_tb(enabled);
                }
                println!(
                    "info string UseTB set to {} (tb {})",
                    enabled,
                    if self.tb.is_some() {
                        "loaded"
                    } else {
                        "unavailable"
                    }
                );
                flush_stdout();
            }
        } else if name.eq_ignore_ascii_case("MFTBPath") {
            self.stop_and_join();
            let trimmed = value.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("<empty>") {
                self.tb = None;
                self.tb_path.clear();
                if let Some(s) = self.searcher.as_mut() {
                    s.set_tb(None);
                }
                println!("info string tablebases unloaded");
            } else {
                match tb::load_dir(Path::new(trimmed)) {
                    Ok(tables) => {
                        let arc = Arc::new(tables);
                        self.tb = Some(Arc::clone(&arc));
                        self.tb_path = trimmed.to_string();
                        if let Some(s) = self.searcher.as_mut() {
                            s.set_tb(Some(arc));
                        }
                        println!("info string loaded tablebases from '{trimmed}'");
                    }
                    Err(e) => {
                        println!("info string {e}");
                    }
                }
            }
            flush_stdout();
        }
    }

    fn cmd_position(&mut self, args: &[&str]) {
        self.stop_and_join();
        if args.is_empty() {
            return;
        }
        let (mut fen, rest_idx) = if args[0] == "startpos" {
            (STARTPOS_FEN.to_string(), 1)
        } else if args[0] == "fen" {
            let mut end = 1;
            while end < args.len() && args[end] != "moves" {
                end += 1;
            }
            if end == 1 {
                println!("info string invalid fen: missing FEN string");
                flush_stdout();
                return;
            }
            (args[1..end].join(" "), end)
        } else {
            return;
        };

        let mut new_pos = match Position::from_fen(&fen) {
            Ok(p) => p,
            Err(e) => {
                println!("info string invalid fen: {e}");
                flush_stdout();
                return;
            }
        };

        let mut applied_moves = Vec::new();
        if rest_idx < args.len() && args[rest_idx] == "moves" {
            for &mv_str in &args[rest_idx + 1..] {
                match parse_uci_move(&mut new_pos, mv_str) {
                    Some(mv) => {
                        if new_pos.make_move(mv) {
                            applied_moves.push(mv_str.to_string());
                            // Keep undo stack well below Position's MAX_HISTORY so search never panics.
                            if (new_pos.halfmove() == 0 && applied_moves.len() >= 256)
                                || applied_moves.len() >= 800
                            {
                                let rebased = new_pos.to_fen();
                                if let Ok(rebuilt) = Position::from_fen(&rebased) {
                                    fen = rebased;
                                    new_pos = rebuilt;
                                    applied_moves.clear();
                                }
                            }
                        } else {
                            println!("info string illegal move: {mv_str}");
                            flush_stdout();
                            break;
                        }
                    }
                    None => {
                        println!("info string invalid move: {mv_str}");
                        flush_stdout();
                        break;
                    }
                }
            }
        }

        self.pos = new_pos;
        self.base_fen = fen;
        self.move_history = applied_moves;
    }

    fn cmd_go(&mut self, args: &[&str]) {
        self.stop_and_join();
        let limits = parse_go_limits(args, self.pos.side_to_move());

        let Some(mut searcher) = self.searcher.take() else {
            return;
        };
        let stop = Arc::new(AtomicBool::new(false));
        searcher.set_stop_flag(Arc::clone(&stop));
        searcher.set_threads(self.threads);

        let base_fen = self.base_fen.clone();
        let move_history = self.move_history.clone();

        let handle = thread::spawn(move || {
            let mut pos = Position::from_fen(&base_fen).unwrap_or_else(|_| Position::startpos());
            for mv_str in &move_history {
                if let Some(mv) = parse_uci_move(&mut pos, mv_str) {
                    let _ = pos.make_move(mv);
                } else {
                    break;
                }
            }

            let (best_move, _info) = searcher.search_with_cb(&mut pos, limits, print_info);
            println!("bestmove {}", best_move.to_uci());
            flush_stdout();
            searcher
        });

        self.worker = Some((stop, handle));
    }

    fn cmd_bench(&mut self, args: &[&str]) {
        self.stop_and_join();
        let depth = args
            .first()
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(8)
            .max(1);
        let Some(searcher) = self.searcher.as_mut() else {
            return;
        };
        let (nodes, elapsed_ms) = searcher.bench(depth);
        let nps = (nodes * 1000)
            .checked_div(elapsed_ms)
            .unwrap_or(nodes * 1000);
        let nnue_status = if searcher.use_nnue() { "true" } else { "false" };
        let tb_status = if searcher.use_tb() {
            "loaded"
        } else if searcher.has_tb() {
            "disabled"
        } else {
            "none"
        };
        println!(
            "info string bench depth {depth} threads {} UseNNUE {nnue_status} EvalFile {} UseTB {} TB {tb_status} nodes {nodes} time {elapsed_ms} nps {nps}",
            searcher.threads(),
            self.eval_file,
            self.use_tb
        );
        println!("{nodes} nodes {nps} nps");
        flush_stdout();
    }

    fn cmd_perft(&mut self, args: &[&str]) {
        self.stop_and_join();
        let depth = args
            .first()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(1);
        let start = Instant::now();
        let entries = divide(&mut self.pos, depth);
        let mut total = if depth == 0 { 1u64 } else { 0u64 };
        for (mv, count) in entries {
            println!("{}: {count}", mv.to_uci());
            total = total.saturating_add(count);
        }
        let elapsed_ms = start.elapsed().as_millis() as u64;
        println!("Nodes searched: {total}");
        println!("Time: {elapsed_ms}ms");
        flush_stdout();
    }

    fn cmd_display(&mut self) {
        self.stop_and_join();
        println!("+---+---+---+---+---+---+---+---+");
        for rank in (0u8..8).rev() {
            let mut row = String::from("|");
            for file in 0u8..8 {
                let sq = Square::from_file_rank(file, rank);
                let ch = match self.pos.piece_on(sq) {
                    Some((color, piece)) => piece.piece_char(color),
                    None => ' ',
                };
                row.push(' ');
                row.push(ch);
                row.push_str(" |");
            }
            println!("{row} {}", rank + 1);
            println!("+---+---+---+---+---+---+---+---+");
        }
        println!("  a   b   c   d   e   f   g   h");
        println!("Fen: {}", self.pos.to_fen());
        println!("Key: {:016x}", self.pos.hash());
        let side = match self.pos.side_to_move() {
            Color::White => "white",
            Color::Black => "black",
        };
        println!("Side: {side}");
        println!("In check: {}", self.pos.in_check());
        println!("Halfmove: {}", self.pos.halfmove());
        flush_stdout();
    }
}

fn parse_go_limits(args: &[&str], stm: Color) -> SearchLimits {
    let mut depth: Option<u8> = None;
    let mut nodes: Option<u64> = None;
    let mut movetime_ms: Option<u64> = None;
    let mut wtime: Option<u64> = None;
    let mut btime: Option<u64> = None;
    let mut winc: Option<u64> = None;
    let mut binc: Option<u64> = None;
    let mut movestogo: Option<u64> = None;
    let mut infinite = false;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "depth" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u8>().ok()) {
                    depth = Some(v);
                }
                i += 2;
            }
            "nodes" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    nodes = Some(v);
                }
                i += 2;
            }
            "movetime" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    movetime_ms = Some(v);
                }
                i += 2;
            }
            "wtime" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    wtime = Some(v);
                }
                i += 2;
            }
            "btime" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    btime = Some(v);
                }
                i += 2;
            }
            "winc" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    winc = Some(v);
                }
                i += 2;
            }
            "binc" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    binc = Some(v);
                }
                i += 2;
            }
            "movestogo" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    movestogo = Some(v);
                }
                i += 2;
            }
            "infinite" => {
                infinite = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let mut soft_ms = None;
    let mut hard_ms = None;
    if !infinite && movetime_ms.is_none() {
        let (time_opt, inc_opt) = match stm {
            Color::White => (wtime, winc),
            Color::Black => (btime, binc),
        };
        if let Some(time) = time_opt {
            let inc = inc_opt.unwrap_or(0);
            let (s, h) = allocate_time(time, inc, movestogo);
            soft_ms = Some(s);
            hard_ms = Some(h);
        }
    }

    SearchLimits {
        depth,
        nodes,
        movetime_ms,
        soft_ms,
        hard_ms,
        infinite,
    }
}

/// Smooth, monotonic time allocation with no discontinuity across low-time thresholds.
/// `soft = time / movestogo + inc * 3 / 4`, clamped smoothly to `time * 8 / 10`.
fn allocate_time(time: u64, inc: u64, movestogo: Option<u64>) -> (u64, u64) {
    let mtg = movestogo.unwrap_or(25).max(1);
    let max_budget = ((time / 10).saturating_mul(8) + (time % 10) * 8 / 10).max(1);
    let inc_part = (inc / 4)
        .saturating_mul(3)
        .saturating_add((inc % 4) * 3 / 4);
    let base_soft = (time / mtg).saturating_add(inc_part);
    let soft = base_soft.clamp(1, max_budget);
    let hard = soft.saturating_mul(3).min(max_budget).max(soft);
    (soft, hard)
}

fn format_score(score: i32) -> String {
    if score >= SCORE_MATE_IN_MAX {
        let plies = (SCORE_MATE - score).max(0);
        if plies == 0 {
            "mate 0".to_string()
        } else {
            format!("mate {}", (plies + 1) / 2)
        }
    } else if score <= -SCORE_MATE_IN_MAX {
        let plies = (SCORE_MATE + score).max(0);
        if plies == 0 {
            "mate 0".to_string()
        } else {
            format!("mate -{}", (plies + 1) / 2)
        }
    } else {
        format!("cp {score}")
    }
}

fn print_info(info: &SearchInfo) {
    let nps = (info.nodes * 1000)
        .checked_div(info.elapsed_ms)
        .unwrap_or(info.nodes * 1000);
    let pv_str = info
        .pv
        .iter()
        .map(|m| m.to_uci())
        .collect::<Vec<_>>()
        .join(" ");
    if pv_str.is_empty() {
        println!(
            "info depth {} seldepth {} score {} nodes {} nps {} time {} hashfull {}",
            info.depth,
            info.seldepth,
            format_score(info.score),
            info.nodes,
            nps,
            info.elapsed_ms,
            info.hashfull,
        );
    } else {
        println!(
            "info depth {} seldepth {} score {} nodes {} nps {} time {} hashfull {} pv {}",
            info.depth,
            info.seldepth,
            format_score(info.score),
            info.nodes,
            nps,
            info.elapsed_ms,
            info.hashfull,
            pv_str
        );
    }
    flush_stdout();
}

#[inline(always)]
fn flush_stdout() {
    let _ = io::stdout().flush();
}

/// Run the UCI loop reading commands from stdin and writing responses to stdout.
pub fn run() {
    let mut engine = UciEngine::new();
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        line.clear();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                if !engine.handle_line(&line) {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    engine.stop_and_join();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_score_handles_cp_and_mates() {
        assert_eq!(format_score(0), "cp 0");
        assert_eq!(format_score(-135), "cp -135");
        assert_eq!(format_score(SCORE_MATE), "mate 0");
        assert_eq!(format_score(-SCORE_MATE), "mate 0");
        assert_eq!(format_score(SCORE_MATE - 1), "mate 1");
        assert_eq!(format_score(SCORE_MATE - 3), "mate 2");
        assert_eq!(format_score(-SCORE_MATE + 2), "mate -1");
        assert_eq!(format_score(-SCORE_MATE + 5), "mate -3");
    }

    #[test]
    fn parse_go_limits_handles_edge_cases() {
        let l1 = parse_go_limits(&["depth", "6", "nodes", "500"], Color::White);
        assert_eq!(l1.depth, Some(6));
        assert_eq!(l1.nodes, Some(500));
        assert_eq!(l1.movetime_ms, None);

        let l2 = parse_go_limits(
            &["wtime", "1", "btime", "1", "winc", "0", "binc", "0"],
            Color::White,
        );
        assert!(l2.soft_ms.unwrap() >= 1);
        assert!(l2.hard_ms.unwrap() >= 1);

        let l3 = parse_go_limits(&["wtime", "0", "btime", "0"], Color::Black);
        assert!(l3.soft_ms.unwrap() >= 1);
        assert!(l3.hard_ms.unwrap() >= 1);

        let l4 = parse_go_limits(
            &["wtime", "1000", "btime", "1000", "infinite"],
            Color::White,
        );
        assert_eq!(l4.soft_ms, None);
        assert_eq!(l4.hard_ms, None);
        assert!(l4.infinite);
        assert!(!l1.infinite);
    }

    #[test]
    fn bom_prefix_and_long_position_history_are_safe() {
        let mut engine = UciEngine::new();
        assert!(engine.handle_line("\u{feff}isready"));
        assert!(engine.handle_line("setoption name Hash value 1"));
        assert_eq!(engine.hash_mb, 1);

        // 1032 moves would overflow Position::MAX_HISTORY (1024) without rebasing.
        let mut args = vec!["startpos", "moves"];
        for _ in 0..258 {
            args.extend(["g1f3", "g8f6", "f3g1", "f6g8"]);
        }
        engine.cmd_position(&args);
        assert!(engine.move_history.len() < 800);
        let searcher = engine.searcher.as_mut().unwrap();
        let (mv, _info) = searcher.search(
            &mut engine.pos,
            SearchLimits {
                depth: Some(6),
                ..SearchLimits::default()
            },
        );
        assert!(!mv.is_none());
    }

    #[test]
    fn smooth_time_allocation_has_no_cliff() {
        let mut prev_soft = 0u64;
        let mut prev_hard = 0u64;
        for time in 0..=2_000u64 {
            let (soft, hard) = allocate_time(time, 0, None);
            let max_budget = (time * 8 / 10).max(1);
            assert!(soft >= 1, "soft must be >= 1 at time={time}");
            assert!(soft <= hard, "soft={soft} > hard={hard} at time={time}");
            assert!(
                hard <= max_budget,
                "hard={hard} > max_budget={max_budget} at time={time}"
            );
            assert!(
                soft >= prev_soft,
                "soft dropped from {prev_soft} to {soft} at time={time}"
            );
            assert!(
                hard >= prev_hard,
                "hard dropped from {prev_hard} to {hard} at time={time}"
            );
            prev_soft = soft;
            prev_hard = hard;
        }

        // Explicitly check the former 50ms -> 51ms cliff.
        let (s50, h50) = allocate_time(50, 0, None);
        let (s51, h51) = allocate_time(51, 0, None);
        assert!(
            s51 >= s50 && s51 - s50 <= 1,
            "50->51 soft cliff: {s50} -> {s51}"
        );
        assert!(
            h51 >= h50 && h51 - h50 <= 3,
            "50->51 hard cliff: {h50} -> {h51}"
        );

        // Increment and movestogo clamping.
        let (si, hi) = allocate_time(1_000, 1_000, None);
        assert_eq!(si, 790);
        assert_eq!(hi, 800);

        let (sm, hm) = allocate_time(1_000, 0, Some(1));
        assert_eq!(sm, 800);
        assert_eq!(hm, 800);

        // Overflow safety on extreme inputs.
        let (sx, hx) = allocate_time(u64::MAX, u64::MAX, Some(0));
        assert!(sx >= 1 && sx <= hx);
    }

    #[test]
    fn setoption_threads_clamps_to_supported_range() {
        let mut engine = UciEngine::new();
        assert_eq!(engine.threads, 1);

        engine.handle_line("setoption name Threads value 4");
        assert_eq!(engine.threads, 4);
        assert_eq!(engine.searcher.as_ref().unwrap().threads(), 4);

        engine.handle_line("setoption name Threads value 0");
        assert_eq!(engine.threads, 1);
        assert_eq!(engine.searcher.as_ref().unwrap().threads(), 1);

        engine.handle_line("setoption name Threads value 256");
        assert_eq!(engine.threads, MAX_THREADS);
        assert_eq!(engine.searcher.as_ref().unwrap().threads(), MAX_THREADS);
    }

    #[test]
    fn uci_nnue_and_tb_options_default_and_toggle() {
        let mut engine = UciEngine::new();
        assert!(engine.use_nnue);
        assert!(engine.nnue.is_some());
        assert_eq!(engine.eval_file, EMBEDDED_EVAL_NAME);
        assert!(engine.searcher.as_ref().unwrap().use_nnue());
        assert!(engine.use_tb);

        engine.handle_line("setoption name UseNNUE value false");
        assert!(!engine.use_nnue);
        assert!(!engine.searcher.as_ref().unwrap().use_nnue());

        engine.handle_line("setoption name UseNNUE value true");
        assert!(engine.use_nnue);
        assert!(engine.searcher.as_ref().unwrap().use_nnue());

        // Invalid EvalFile keeps existing loaded network intact.
        engine.handle_line("setoption name EvalFile value nonexistent_file_12345.mfnn");
        assert!(engine.nnue.is_some());
        assert_eq!(engine.eval_file, EMBEDDED_EVAL_NAME);

        // Reload embedded network explicitly.
        engine.handle_line("setoption name EvalFile value <embedded>");
        assert!(engine.nnue.is_some());
        assert_eq!(engine.eval_file, EMBEDDED_EVAL_NAME);

        // Toggle UseTB and MFTBPath.
        engine.handle_line("setoption name UseTB value false");
        assert!(!engine.use_tb);
        assert!(!engine.searcher.as_ref().unwrap().use_tb());

        engine.handle_line("setoption name UseTB value true");
        assert!(engine.use_tb);

        engine.handle_line("setoption name MFTBPath value <empty>");
        assert!(engine.tb.is_none());
        assert!(!engine.searcher.as_ref().unwrap().has_tb());
        assert!(!engine.searcher.as_ref().unwrap().use_tb());

        let tb_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("matfish-tb")
            .join("data");
        engine.handle_line(&format!(
            "setoption name MFTBPath value {}",
            tb_dir.display()
        ));
        assert!(engine.tb.is_some());
        assert!(engine.searcher.as_ref().unwrap().has_tb());
        assert!(engine.searcher.as_ref().unwrap().use_tb());

        // Load a real .mfnn file from disk via EvalFile.
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("data")
            .join("matfish_hl256_quiet4m.mfnn");
        engine.handle_line(&format!(
            "setoption name EvalFile value {}",
            model_path.display()
        ));
        assert!(engine.nnue.is_some());
        assert_eq!(engine.eval_file, model_path.display().to_string());

        // Consecutive spaces and `value` keyword inside EvalFile/MFTBPath value are preserved.
        assert_eq!(
            parse_setoption_line("setoption name EvalFile value C:\\My  Nets\\value\\net.mfnn"),
            Some((
                "EvalFile".to_string(),
                "C:\\My  Nets\\value\\net.mfnn".to_string()
            ))
        );
        assert_eq!(
            parse_setoption_line("  setoption  name  MFTBPath  value  D:\\tb  dir\\data  "),
            Some(("MFTBPath".to_string(), "D:\\tb  dir\\data".to_string()))
        );
        assert_eq!(
            parse_setoption_line("setoption name EvalFile value"),
            Some(("EvalFile".to_string(), String::new()))
        );
        assert_eq!(parse_setoption_line("setoption name value foo"), None);
    }
}
