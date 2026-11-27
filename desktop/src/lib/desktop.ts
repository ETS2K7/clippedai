import type { DesktopBackendInfo } from "../types";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function getDesktopBackendInfo(): Promise<DesktopBackendInfo | null> {
  if (!isTauriRuntime()) return null;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    return await invoke<DesktopBackendInfo>("get_backend_info");
  } catch {
    return null;
  }
}

export async function restartDesktopBackend(): Promise<DesktopBackendInfo | null> {
  if (!isTauriRuntime()) return null;
  const { invoke } = await import("@tauri-apps/api/core");
  return await invoke<DesktopBackendInfo>("restart_backend");
}

export async function revealInFolder(targetPath: string): Promise<boolean> {
  if (!isTauriRuntime()) return false;
  const { invoke } = await import("@tauri-apps/api/core");
  await invoke("reveal_in_folder", { path: targetPath });
  return true;
}

export async function pickLocalVideoFile(): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  const { open } = await import("@tauri-apps/plugin-dialog");
  const selected = await open({
    multiple: false,
    directory: false,
    title: "Select a video file",
    filters: [
      {
        name: "Video Files",
        extensions: ["mp4", "mov", "mkv", "webm", "m4v", "avi"],
      },
    ],
  });
  if (typeof selected === "string") {
    return selected;
  }
  return null;
}

export async function subscribeFileDrop(
  onDrop: (paths: string[]) => void,
  onHover?: (hovering: boolean) => void
): Promise<() => void> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  const { getCurrentWebview } = await import("@tauri-apps/api/webview");
  const unlisten = await getCurrentWebview().onDragDropEvent((event) => {
    if (event.payload.type === "over") {
      onHover?.(true);
    } else if (event.payload.type === "drop") {
      onHover?.(false);
      onDrop(event.payload.paths);
    } else {
      onHover?.(false);
    }
  });
  return unlisten;
}

export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fallback below
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.focus();
    area.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(area);
    return ok;
  } catch {
    return false;
  }
}

export async function openExternalUrl(url: string): Promise<void> {
  if (isTauriRuntime()) {
    const { openUrl } = await import("@tauri-apps/plugin-opener");
    await openUrl(url);
    return;
  }
  window.open(url, "_blank", "noopener,noreferrer");
}

export async function setWindowFullscreen(enabled: boolean): Promise<void> {
  if (isTauriRuntime()) {
    try {
      const { getCurrentWindow } = await import("@tauri-apps/api/window");
      await getCurrentWindow().setFullscreen(enabled);
    } catch {
      // Ignore if OS blocks fullscreen transition
    }
    return;
  }
  try {
    if (enabled && !document.fullscreenElement) {
      await document.documentElement.requestFullscreen();
    } else if (!enabled && document.fullscreenElement) {
      await document.exitFullscreen();
    }
  } catch {
    // Fallback to full-viewport CSS overlay
  }
}

export async function getPlatformLabel(): Promise<string> {
  if (!isTauriRuntime()) return "Folder";
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    const info = await invoke<{ os: string; arch: string }>("get_platform_info");
    if (info.os === "macos") return "Finder";
    if (info.os === "windows") return "Explorer";
    return "File Manager";
  } catch {
    return "Folder";
  }
}
