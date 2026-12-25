use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    sync::Mutex,
    time::Duration,
};

use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Manager, RunEvent, WindowEvent,
};
use tauri_plugin_shell::{
    process::{CommandChild, CommandEvent},
    ShellExt,
};

const BACKEND_HOST: &str = "127.0.0.1";
const BACKEND_PORT: u16 = 3001;
const HEALTH_TIMEOUT: Duration = Duration::from_millis(600);

/// Holds the child process handle *only* when this app spawned the backend.
/// If a `kb serve` instance was already running on port 3001, we attach to it
/// and leave it running when the desktop window quits.
struct SidecarState(Mutex<Option<CommandChild>>);

#[derive(Debug, PartialEq, Eq)]
enum HealthStatus {
    Ready,
    ForeignProcess,
    Down,
}

fn check_local_backend(host: &str, port: u16) -> HealthStatus {
    let Ok(addr) = format!("{host}:{port}").parse::<SocketAddr>() else {
        return HealthStatus::Down;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, HEALTH_TIMEOUT) else {
        return HealthStatus::Down;
    };
    let _ = stream.set_read_timeout(Some(HEALTH_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HEALTH_TIMEOUT));

    let request = format!(
        "GET /api/health HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return HealthStatus::ForeignProcess;
    }

    let mut response = String::new();
    if stream.read_to_string(&mut response).is_err() {
        return HealthStatus::ForeignProcess;
    }
    let Some((_, body)) = response.split_once("\r\n\r\n") else {
        return HealthStatus::ForeignProcess;
    };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(body.trim()) else {
        return HealthStatus::ForeignProcess;
    };
    let is_ok = json.get("status").and_then(|v| v.as_str()) == Some("ok");
    let is_kb = json.get("app").and_then(|v| v.as_str()) == Some("knowledgebase")
        || json.get("indexed").is_some();

    if is_ok && is_kb {
        HealthStatus::Ready
    } else {
        HealthStatus::ForeignProcess
    }
}

fn ensure_sidecar_running(app: &AppHandle) {
    match check_local_backend(BACKEND_HOST, BACKEND_PORT) {
        HealthStatus::Ready => {
            println!("Attached to existing knowledgeBase backend on http://{BACKEND_HOST}:{BACKEND_PORT}");
            return;
        }
        HealthStatus::ForeignProcess => {
            eprintln!("Port {BACKEND_PORT} is already in use by another process; cannot start kb-backend.");
            return;
        }
        HealthStatus::Down => {}
    }

    let state = app.state::<SidecarState>();
    if let Ok(guard) = state.0.lock() {
        if guard.is_some() {
            return;
        }
    }

    let data_dir = app.path().app_data_dir().ok();
    let app_handle = app.clone();
    tauri::async_runtime::spawn(async move {
        let mut command = match app_handle.shell().sidecar("kb-backend") {
            Ok(cmd) => cmd,
            Err(err) => {
                eprintln!("Failed to locate kb-backend sidecar: {err}");
                return;
            }
        };

        let mut args = vec![
            "--host".to_string(),
            BACKEND_HOST.to_string(),
            "--port".to_string(),
            BACKEND_PORT.to_string(),
            "--watch-stdin".to_string(),
        ];
        if let Some(dir) = data_dir {
            args.push("--data-dir".to_string());
            args.push(dir.to_string_lossy().into_owned());
        }
        command = command.args(args);

        match command.spawn() {
            Ok((mut rx, child)) => {
                let state = app_handle.state::<SidecarState>();
                if let Ok(mut guard) = state.0.lock() {
                    *guard = Some(child);
                }
                println!("Started kb-backend sidecar on http://{BACKEND_HOST}:{BACKEND_PORT}");

                while let Some(event) = rx.recv().await {
                    match event {
                        CommandEvent::Stdout(line) => {
                            print!("[kb-backend] {}", String::from_utf8_lossy(&line));
                        }
                        CommandEvent::Stderr(line) => {
                            eprint!("[kb-backend] {}", String::from_utf8_lossy(&line));
                        }
                        CommandEvent::Terminated(payload) => {
                            eprintln!("kb-backend exited: {payload:?}");
                            let state = app_handle.state::<SidecarState>();
                            if let Ok(mut guard) = state.0.lock() {
                                *guard = None;
                            }
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Err(err) => eprintln!("Failed to spawn kb-backend sidecar: {err}"),
        }
    });
}

fn stop_sidecar(app: &AppHandle) {
    let state = app.state::<SidecarState>();
    if let Ok(mut guard) = state.0.lock() {
        if let Some(child) = guard.take() {
            let _ = child.kill();
            println!("Stopped kb-backend sidecar.");
        }
    }
}

fn show_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(SidecarState(Mutex::new(None)))
        .setup(|app| {
            let handle = app.handle().clone();
            ensure_sidecar_running(&handle);

            let open_item = MenuItem::with_id(&handle, "open", "Open knowledgeBase", true, None::<&str>)?;
            let restart_item = MenuItem::with_id(&handle, "restart", "Restart Backend", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(&handle, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(&handle, &[&open_item, &restart_item, &quit_item])?;

            let mut tray = TrayIconBuilder::new()
                .tooltip("knowledgeBase — MCP on http://127.0.0.1:3001/api/mcp")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "open" => show_main_window(app),
                    "restart" => {
                        let handle = app.clone();
                        tauri::async_runtime::spawn(async move {
                            stop_sidecar(&handle);
                            std::thread::sleep(Duration::from_millis(300));
                            ensure_sidecar_running(&handle);
                        });
                    }
                    "quit" => {
                        stop_sidecar(app);
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show_main_window(tray.app_handle());
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray = tray.icon(icon.clone());
            }
            tray.build(app)?;

            Ok(())
        })
        .on_window_event(|window, event| {
            // Keep running in the tray when the window closes so MCP stays available.
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building knowledgeBase desktop app");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            stop_sidecar(app_handle);
        }
    });
}
