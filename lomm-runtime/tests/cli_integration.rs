//! End-to-end CLI tests using the compiled `lomm` binary.
//!
//! Requires fixture files in `tests/fixtures/`. See tests/fixtures/README.md.
//! All tests skip gracefully if fixtures are absent.

use std::path::PathBuf;
use std::process::Command;

fn fixture_model() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent().unwrap()
        .join("tests/fixtures/tinyllama.gguf")
}

fn fixture_tokenizer() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent().unwrap()
        .join("tests/fixtures/tokenizer.json")
}

fn fixtures_available() -> bool {
    fixture_model().exists() && fixture_tokenizer().exists()
}

fn lomm_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_lomm"))
}

// ── run command ─────────────────────────────────────────────────────────────

#[test]
#[ignore = "requires real model inference; run with --ignored on capable hardware"]
fn cli_run_exits_successfully() {
    if !fixtures_available() {
        eprintln!("SKIP: fixtures not found");
        return;
    }
    let status = Command::new(lomm_bin())
        .args(["run",
               fixture_model().to_str().unwrap(),
               fixture_tokenizer().to_str().unwrap(),
               "Hi"])
        .status()
        .expect("failed to spawn lomm");

    assert!(status.success(), "lomm exited with status: {}", status);
}

#[test]
#[ignore = "requires real model inference; run with --ignored on capable hardware"]
fn cli_run_produces_nonempty_stdout() {
    if !fixtures_available() {
        eprintln!("SKIP: fixtures not found");
        return;
    }
    let output = Command::new(lomm_bin())
        .args(["run",
               fixture_model().to_str().unwrap(),
               fixture_tokenizer().to_str().unwrap(),
               "The capital of France is"])
        .output()
        .expect("failed to spawn lomm");

    assert!(output.status.success(), "stderr: {}", String::from_utf8_lossy(&output.stderr));

    let stdout = String::from_utf8_lossy(&output.stdout);
    eprintln!("stdout: {:?}", stdout);
    assert!(!stdout.trim().is_empty(), "expected output on stdout, got nothing");
}

#[test]
#[ignore = "requires real model inference; run with --ignored on capable hardware"]
fn cli_run_short_prompt_completes_without_hang() {
    if !fixtures_available() {
        eprintln!("SKIP: fixtures not found");
        return;
    }
    // Verify the process completes within a reasonable wall-clock time.
    // max_tokens defaults to 512 — a 10-token prompt should finish quickly.
    let start = std::time::Instant::now();
    let status = Command::new(lomm_bin())
        .args(["run",
               fixture_model().to_str().unwrap(),
               fixture_tokenizer().to_str().unwrap(),
               "Say: OK"])
        .status()
        .expect("failed to spawn lomm");

    let elapsed = start.elapsed();
    assert!(status.success());
    // Should produce some output and exit — if it hangs this will timeout in CI.
    eprintln!("Completed in {:.1}s", elapsed.as_secs_f64());
}

// ── repl ────────────────────────────────────────────────────────────────────

#[test]
#[ignore = "requires real model inference; run with --ignored on capable hardware"]
fn cli_repl_reads_stdin_and_produces_output() {
    if !fixtures_available() {
        eprintln!("SKIP: fixtures not found");
        return;
    }
    use std::io::Write;
    use std::process::Stdio;

    let mut child = Command::new(lomm_bin())
        .args(["run",
               fixture_model().to_str().unwrap(),
               fixture_tokenizer().to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn lomm");

    // Send one completion-style prompt then close stdin (EOF → REPL exits).
    if let Some(mut stdin) = child.stdin.take() {
        writeln!(stdin, "The capital of France is").ok();
        // dropping stdin signals EOF
    }

    let output = child.wait_with_output().expect("failed to wait");
    let stdout = String::from_utf8_lossy(&output.stdout);
    eprintln!("REPL stdout: {:?}", stdout);
    assert!(!stdout.trim().is_empty(), "expected REPL output on stdout");
}

// ── error paths ─────────────────────────────────────────────────────────────

#[test]
fn cli_run_missing_model_file_exits_nonzero() {
    let output = Command::new(lomm_bin())
        .args(["run",
               "/tmp/does_not_exist.gguf",
               "/tmp/also_missing.json",
               "hello"])
        .output()
        .expect("failed to spawn lomm");

    assert!(!output.status.success(), "expected nonzero exit for missing files");
}

#[test]
fn cli_no_args_prints_help() {
    let output = Command::new(lomm_bin())
        .output()
        .expect("failed to spawn lomm");

    // clap exits with code 2 and prints help when no subcommand given
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let combined = format!("{}{}", stdout, stderr);
    assert!(combined.contains("lomm") || combined.contains("Usage"),
        "expected help text, got: {}", combined);
}
