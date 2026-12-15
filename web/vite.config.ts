import { defineConfig } from "vite";

// In development the page runs on Vite's port and talks to the Python server.
export default defineConfig({
  server: { proxy: { "/api": "http://localhost:7860" } },
});
