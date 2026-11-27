# ClippedAI Desktop

Cross-platform desktop studio for ClippedAI built with **Tauri v2**, **React**, **TypeScript**, and **Vite**, backed by the local Python engine in `backend/server.py`.

## Prerequisites

- **Python 3.10+** with the ClippedAI backend virtual environment installed (`venv/` or `.venv/`)
- **FFmpeg 6.0+** available on your system `PATH`
- **Node.js 20+** and **pnpm** (or npm)
- **Rust toolchain** (`rustup` / `cargo`) for Tauri desktop builds
  - **macOS**: Xcode Command Line Tools
  - **Windows**: Microsoft C++ Build Tools + WebView2 (pre-installed on Windows 10/11)
  - **Linux**: `libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `libayatana-appindicator3-dev`, `librsvg2-dev`

## Development

```bash
cd desktop
pnpm install
pnpm tauri:dev
```

When launched via `pnpm tauri:dev`, the desktop shell automatically:
1. Detects your repository root and local Python `venv` (macOS, Windows, or Linux).
2. Starts `backend/server.py` on `http://127.0.0.1:8000` (or attaches if an instance is already running, or picks a free port if 8000 is occupied by another service).
3. Stops the managed Python process cleanly when you quit the app.

## Building Native Installers

```bash
cd desktop
pnpm tauri:build
```

Native bundles are written to `desktop/src-tauri/target/release/bundle/`:
- **macOS**: `.app` and `.dmg`
- **Windows**: `.msi` and `.exe` (NSIS)
- **Linux**: `.AppImage` and `.deb`
