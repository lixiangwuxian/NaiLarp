//! The Defender-exclusion launcher (`docs/launchers/2b-...RunAsAdmin.bat`)
//! hands the pipeline cache path to an elevated PowerShell. Its PowerShell
//! lines are run here through `cmd`, as the launcher runs them, with the
//! `*-MpPreference` call swapped for `Write-Output`: a path with spaces,
//! quotes, `&`, `%` or `$(...)` must come out as the same one path.
#![cfg(windows)]


use std::io::{self, Read};
use std::os::windows::process::CommandExt;
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const LAUNCHER: &str =
    include_str!("../../../docs/launchers/2b-Optional-Defender-Exclusion-RunAsAdmin.bat");


const SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(20);

fn drain_pipe(pipe: Option<impl Read + Send + 'static>) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut reader) = pipe {
            let _ = reader.read_to_end(&mut buf);
        }
        buf
    })
}

fn run_bounded(mut cmd: Command) -> io::Result<Output> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout_reader = drain_pipe(child.stdout.take());
    let stderr_reader = drain_pipe(child.stderr.take());
    let deadline = Instant::now() + SUBPROCESS_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    break Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "subprocess timed out",
                    ));
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(err) => break Err(err),
        }
    };
    let status = match status {
        Ok(status) => status,
        Err(err) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(err);
        }
    };
    let stdout = stdout_reader
        .join()
        .map_err(|_| io::Error::other("stdout reader thread panicked"))?;
    let stderr = stderr_reader
        .join()
        .map_err(|_| io::Error::other("stderr reader thread panicked"))?;
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

#[test]
fn the_pipeline_path_comes_from_config_get() {
    let lines: Vec<&str> = LAUNCHER.lines().collect();
    let data_default = lines
        .iter()
        .position(|l| l.contains("LARP_DATA_DIR") && l.contains(r"%LARP_ROOT%\data"))
        .expect("the LARP_DATA_DIR default for settings.ini overrides");
    let call = lines
        .iter()
        .position(|l| l.starts_with("for /f") && l.contains("larp.exe"))
        .expect("the larp.exe call");
    assert!(
        data_default < call,
        "LARP_DATA_DIR default must precede larp.exe config"
    );
    let line = lines[call];
    assert!(line.contains("config --get pipelines"), "{line}");
    assert!(
        line.contains("\"delims=\""),
        "the whole line is the path: {line}"
    );
}

#[test]
fn larp_exe_output_is_read_as_utf_8() {
    // larp.exe prints the path as UTF-8, so `for /f` must read it before the
    // console code page is put back.
    let lines: Vec<&str> = LAUNCHER.lines().collect();
    let at = |what: &dyn Fn(&str) -> bool| lines.iter().position(|l| what(l)).expect("line");
    let utf8 = at(&|l| l.starts_with("chcp 65001"));
    let call = at(&|l| l.starts_with("for /f") && l.contains("larp.exe"));
    let restore = at(&|l| l.contains("chcp %LARP_OLD_CP%"));
    assert!(
        utf8 < call && call < restore,
        "chcp 65001 at {utf8}, larp.exe at {call}, restore at {restore}"
    );
}

#[test]
fn the_elevated_powershell_gets_the_cache_path_whole() {
    let lines: Vec<&str> = LAUNCHER
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("powershell "))
        .collect();
    assert_eq!(lines.len(), 2, "the add and remove lines");
    let path = r"C:\Games\It's a $(Write-Output pwned) & 50%\Game.larp-cache\pipelines";

    // Wine does not ship PowerShell. Put a tiny cmd shim in the working
    // directory so this tests cmd's command/argument handling and the exact
    // environment value without depending on an installed PowerShell runtime.
    let root = std::env::temp_dir().join(format!("larp-defender-launcher-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("temporary directory");
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone());
    std::fs::write(
        root.join("powershell.cmd"),
        "@echo off\r\nsetlocal EnableDelayedExpansion\r\necho ARGS:%*\r\necho PATH:!PIPELINES!\r\n",
    )
    .expect("PowerShell test shim");

    for line in lines {
        let shown = line.replace("Add-MpPreference -ExclusionPath", "Write-Output");
        let shown = shown.replace("Remove-MpPreference -ExclusionPath", "Write-Output");
        assert_ne!(shown, line, "a *-MpPreference call");
        let mut cmd = Command::new("cmd");
        cmd
            .raw_arg("/d /c")
            .raw_arg(&shown)
            .current_dir(&root)
            .env("PATH", &root)
            .env("PATHEXT", ".CMD")
            .env("PIPELINES", path)
            ;
        let out = run_bounded(cmd)
            .expect("cmd");
        assert!(
            out.status.success(),
            "{line}\nstderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(said.contains("-NoProfile -Command"), "{line}\n{said}");
        assert!(
            said.contains("Write-Output $env:PIPELINES"),
            "{line}\n{said}"
        );
        assert!(
            said.lines().any(|value| value == format!("PATH:{path}")),
            "{line}\n{said}"
        );
    }
}
