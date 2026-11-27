import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const host = process.env.TAURI_DEV_HOST;
const backendUrl = process.env.CLIPPEDAI_BACKEND_URL || "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    host: host || "127.0.0.1",
    hmr: host
      ? {
          protocol: "ws",
          host,
          port: 1421,
        }
      : undefined,
    proxy: {
      "/api": backendUrl,
      "/clips": backendUrl,
      "/media": backendUrl,
      "/health": backendUrl,
    },
  },
  build: {
    target: "esnext",
  },
});
