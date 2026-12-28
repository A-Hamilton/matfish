//! CLI generator for `matfish-tb`: solves, independently verifies, and writes `.mftb` tables.

use std::path::PathBuf;
use std::time::Instant;

use matfish_tb::Tablebases;

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data"));

    println!("matfish-tb: generating exact endgame tablebases...");
    let total_start = Instant::now();
    let (tbs, gen_report) = match Tablebases::generate_all() {
        Ok(res) => res,
        Err(err) => {
            eprintln!("generation failed: {err}");
            std::process::exit(1);
        }
    };

    for (stats, elapsed) in &gen_report.tables {
        println!(
            "  SOLVE {:4} | entries={:>9} | legal={:>9} | W={:>8} D={:>8} L={:>8} | maxDTM(W/B)={:>2}/{:>2} plies ({:>2}/{:>2} moves) | {:.2?}",
            stats.kind.name(),
            stats.total_entries,
            stats.legal_states,
            stats.win_states,
            stats.draw_states,
            stats.loss_states,
            stats.max_dtm_white,
            stats.max_dtm_black,
            stats.max_dtm_white.div_ceil(2),
            stats.max_dtm_black / 2,
            elapsed,
        );
    }

    println!("matfish-tb: running independent verify_all() proof checker...");
    let verify_start = Instant::now();
    let verify_report = match tbs.verify_all() {
        Ok(rep) => rep,
        Err(err) => {
            eprintln!("VERIFICATION FAILED: {err}");
            std::process::exit(2);
        }
    };
    let verify_elapsed = verify_start.elapsed();

    for tv in &verify_report.tables {
        println!(
            "  PROOF {:4} | verified={:>9} | mates={:>6} | stalemates={:>6} | maxDTM(W/B)={:>2}/{:>2} plies | OK",
            tv.kind.name(),
            tv.verified_states,
            tv.checkmates,
            tv.stalemates,
            tv.max_dtm_white,
            tv.max_dtm_black,
        );
    }
    println!("  verify_all() passed 100% in {verify_elapsed:.2?}");

    println!(
        "matfish-tb: exporting .mftb files to {} ...",
        out_dir.display()
    );
    let file_stats = match tbs.save_dir(&out_dir) {
        Ok(fs) => fs,
        Err(err) => {
            eprintln!("export failed: {err}");
            std::process::exit(3);
        }
    };

    let mut total_raw = 0usize;
    let mut total_file = 0usize;
    for fs in &file_stats {
        total_raw += fs.raw_bytes;
        total_file += fs.file_bytes;
        let ratio = (fs.file_bytes as f64) * 100.0 / (fs.raw_bytes as f64);
        println!(
            "  FILE  {:8} | raw={:>9} B | file={:>9} B ({:5.1}%) | {} | checksum={:#018x}",
            fs.kind.filename(),
            fs.raw_bytes,
            fs.file_bytes,
            ratio,
            if fs.compressed { "packed" } else { "raw" },
            fs.checksum,
        );
    }
    println!(
        "  TOTAL          | raw={:>9} B | file={:>9} B ({:5.1}%) | elapsed={:.2?}",
        total_raw,
        total_file,
        (total_file as f64) * 100.0 / (total_raw as f64),
        total_start.elapsed(),
    );

    // Quick reload check from disk to confirm serialized bytes match checksums.
    if let Err(err) = Tablebases::load_dir(&out_dir) {
        eprintln!("reload verification failed: {err}");
        std::process::exit(4);
    }
    println!("  load_dir() round-trip checksum check: OK");
}
