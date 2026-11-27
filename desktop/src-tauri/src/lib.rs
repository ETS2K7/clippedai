use serde::Serialize;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, RunEvent, State};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

const DEFAULT_PORT: u16 = 8000;

struct BackendState {
    child: Option<Child>,
    port: u16,
    managed_by_app: bool,
    python_path: Option<String>,
    project_root: Option<String>,
    last_error: Option<String>,
}

impl Default for BackendState {
    fn default() -> Self {
        Self {
            child: None,
            port: DEFAULT_PORT,
            managed_by_app: false,
            python_path: None,
            project_root: None,
            last_error: None,
        }
    }
}

struct BackendManager(Mutex<BackendState>);

#[derive(Serialize)]
struct BackendInfo {
    url: String,
    port: u16,
    managed_by_app: bool,
    running: bool,
    python_path: Option<String>,
    project_root: Option<String>,
    last_error: Option<String>,
}

#[derive(Serialize)]
struct PlatformInfo {
    os: String,
    arch: String,
}

fn find_project_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("CLIPPEDAI_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("backend").join("server.py").is_file() {
            return Some(p);
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
        }
    }
    if let Some(manifest_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
    {
        candidates.push(manifest_root.to_path_buf());
    }

    for start in candidates {
        let mut cur = Some(start.as_path());
        while let Some(dir) = cur {
            if dir.join("backend").join("server.py").is_file() {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

fn find_python_executable(root: &Path) -> String {
    #[cfg(target_os = "windows")]
    let local_candidates = [
        root.join("venv").join("Scripts").join("python.exe"),
        root.join(".venv").join("Scripts").join("python.exe"),
    ];

    #[cfg(not(target_os = "windows"))]
    let local_candidates = [
        root.join("venv").join("bin").join("python3"),
        root.join(".venv").join("bin").join("python3"),
    ];

    for candidate in &local_candidates {
        if candidate.is_file() {
            return candidate.to_string_lossy().to_string();
        }
    }

    #[cfg(target_os = "windows")]
    {
        "python".to_string()
    }
    #[cfg(not(target_os = "windows"))]
    {
        "python3".to_string()
    }
}

fn is_backend_healthy(port: u16) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(350)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));

    let req = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }

    let mut buf = [0u8; 256];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => {
            let resp = String::from_utf8_lossy(&buf[..n]);
            resp.contains("200 OK") && resp.contains("clippedai-engine")
        }
        _ => false,
    }
}

fn pick_available_port(preferred: u16) -> u16 {
    if TcpListener::bind(("127.0.0.1", preferred)).is_ok() {
        return preferred;
    }
    for candidate in (preferred + 1)..=(preferred + 50) {
        if TcpListener::bind(("127.0.0.1", candidate)).is_ok() {
            return candidate;
        }
    }
    TcpListener::bind(("127.0.0.1", 0))
        .and_then(|l| l.local_addr())
        .map(|addr| addr.port())
        .unwrap_or(preferred)
}

fn build_pythonpath(root: &Path) -> String {
    let backend = root.join("backend");
    let talknet = backend.join("fast-asd").join("talknet");
    let sep = if cfg!(target_os = "windows") { ";" } else { ":" };
    let existing = std::env::var("PYTHONPATH").unwrap_or_default();
    if existing.is_empty() {
        format!("{}{}{}", backend.display(), sep, talknet.display())
    } else {
        format!(
            "{}{}{}{}{}",
            backend.display(),
            sep,
            talknet.display(),
            sep,
            existing
        )
    }
}

fn build_enriched_path(python_bin: &str) -> String {
    let sep = if cfg!(target_os = "windows") { ";" } else { ":" };
    let mut entries: Vec<String> = Vec::new();

    if let Some(py_dir) = Path::new(python_bin).parent() {
        let s = py_dir.to_string_lossy().to_string();
        if !s.is_empty() && py_dir.is_dir() {
            entries.push(s);
        }
    }

    #[cfg(target_os = "macos")]
    let extra_dirs = ["/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin"];

    #[cfg(all(unix, not(target_os = "macos")))]
    let extra_dirs = ["/usr/local/bin", "/snap/bin"];

    #[cfg(target_os = "windows")]
    let extra_dirs: [&str; 0] = [];

    for dir in extra_dirs {
        let p = Path::new(dir);
        if p.is_dir() && !entries.iter().any(|e| e == dir) {
            entries.push(dir.to_string());
        }
    }

    if let Ok(existing) = std::env::var("PATH") {
        for part in existing.split(sep) {
            if !part.is_empty() && !entries.iter().any(|e| e == part) {
                entries.push(part.to_string());
            }
        }
    }

    entries.join(sep)
}

fn spawn_backend_locked(state: &mut BackendState) {
    state.last_error = None;

    // If a compatible ClippedAI engine is already healthy on the target port, attach to it.
    if is_backend_healthy(state.port) {
        state.managed_by_app = false;
        return;
    }

    // Choose a free port if the default port is occupied by another service.
    state.port = pick_available_port(DEFAULT_PORT);

    let Some(root) = find_project_root() else {
        state.last_error = Some(
            "Could not locate backend/server.py. Set CLIPPEDAI_ROOT or launch from the ClippedAI repository."
                .to_string(),
        );
        return;
    };

    let python_bin = find_python_executable(&root);
    let server_script = root.join("backend").join("server.py");
    let pythonpath = build_pythonpath(&root);
    let enriched_path = build_enriched_path(&python_bin);

    state.project_root = Some(root.to_string_lossy().to_string());
    state.python_path = Some(python_bin.clone());

    let mut cmd = Command::new(&python_bin);
    cmd.arg(&server_script)
        .current_dir(&root)
        .env("HOST", "127.0.0.1")
        .env("PORT", state.port.to_string())
        .env("RELOAD", "0")
        .env("PYTHONUNBUFFERED", "1")
        .env("PATH", enriched_path)
        .env("PYTHONPATH", pythonpath)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    match cmd.spawn() {
        Ok(child) => {
            state.child = Some(child);
            state.managed_by_app = true;
        }
        Err(err) => {
            state.last_error = Some(format!(
                "Failed to launch Python backend ({}): {}",
                python_bin, err
            ));
        }
    }
}

fn stop_backend_locked(state: &mut BackendState) {
    if let Some(mut child) = state.child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    state.managed_by_app = false;
}

fn snapshot_info(state: &mut BackendState) -> BackendInfo {
    if let Some(child) = state.child.as_mut() {
        if let Ok(Some(status)) = child.try_wait() {
            state.last_error = Some(format!(
                "Backend process exited unexpectedly ({}).",
                status
            ));
            state.child = None;
            state.managed_by_app = false;
        }
    }

    let running = is_backend_healthy(state.port);
    BackendInfo {
        url: format!("http://127.0.0.1:{}", state.port),
        port: state.port,
        managed_by_app: state.managed_by_app,
        running,
        python_path: state.python_path.clone(),
        project_root: state.project_root.clone(),
        last_error: state.last_error.clone(),
    }
}

#[tauri::command]
fn get_backend_info(manager: State<'_, BackendManager>) -> Result<BackendInfo, String> {
    let mut state = manager
        .0
        .lock()
        .map_err(|_| "Backend state lock poisoned".to_string())?;
    Ok(snapshot_info(&mut state))
}

#[tauri::command]
fn restart_backend(manager: State<'_, BackendManager>) -> Result<BackendInfo, String> {
    let mut state = manager
        .0
        .lock()
        .map_err(|_| "Backend state lock poisoned".to_string())?;
    stop_backend_locked(&mut state);
    spawn_backend_locked(&mut state);
    Ok(snapshot_info(&mut state))
}

#[tauri::command]
fn reveal_in_folder(path: String) -> Result<(), String> {
    let target = PathBuf::from(&path);
    if !target.exists() {
        return Err(format!("Path does not exist: {}", path));
    }

    #[cfg(target_os = "macos")]
    {
        let mut cmd = Command::new("open");
        if target.is_file() {
            cmd.arg("-R").arg(&target);
        } else {
            cmd.arg(&target);
        }
        cmd.spawn()
            .map_err(|e| format!("Failed to open Finder: {}", e))?;
        return Ok(());
    }

    #[cfg(target_os = "windows")]
    {
        let mut cmd = Command::new("explorer");
        if target.is_file() {
            cmd.arg(format!("/select,{}", target.display()));
        } else {
            cmd.arg(&target);
        }
        cmd.spawn()
            .map_err(|e| format!("Failed to open Explorer: {}", e))?;
        return Ok(());
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let folder = if target.is_file() {
            target.parent().unwrap_or(&target)
        } else {
            &target
        };
        Command::new("xdg-open")
            .arg(folder)
            .spawn()
            .map_err(|e| format!("Failed to open file manager: {}", e))?;
        Ok(())
    }
}

#[tauri::command]
fn get_platform_info() -> PlatformInfo {
    PlatformInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(BackendManager(Mutex::new(BackendState::default())))
        .setup(|app| {
            let manager = app.state::<BackendManager>();
            if let Ok(mut state) = manager.0.lock() {
                spawn_backend_locked(&mut state);
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_info,
            restart_backend,
            reveal_in_folder,
            get_platform_info,
        ])
        .build(tauri::generate_context!())
        .expect("error while building ClippedAI desktop application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            let manager = app_handle.state::<BackendManager>();
            if let Ok(mut state) = manager.0.lock() {
                stop_backend_locked(&mut state);
            };
        }
    });
}
