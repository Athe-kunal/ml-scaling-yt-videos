import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Ports can be overridden so two PaperForge instances (different pack folders) can run side by side.
const appPort = Number(process.env.PAPERFORGE_APP_PORT ?? 5173);
const runnerPort = Number(process.env.PAPERFORGE_RUNNER_PORT ?? 8765);

export default defineConfig({
  plugins: [react()],
  server: { port: appPort, strictPort: true, host: "127.0.0.1", proxy: { "/api": `http://127.0.0.1:${runnerPort}` } },
});
