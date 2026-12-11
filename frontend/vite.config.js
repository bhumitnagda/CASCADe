import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const VENDOR_CHUNKS = [
  ["opensheetmusicdisplay", "vendor-notation"],
  ["tone", "vendor-audio"],
  ["recharts", "vendor-charts"],
  ["d3-", "vendor-charts"],
];

export default defineConfig({
  plugins: [react()],
  build: {
    // Notation (OSMD) and audio (Tone) are intentionally large; they are split
    // into their own cacheable chunks rather than hidden from the size check.
    chunkSizeWarningLimit: 1600,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return undefined;
          const match = VENDOR_CHUNKS.find(([needle]) => id.includes(`node_modules/${needle}`));
          return match ? match[1] : undefined;
        },
      },
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
  },
});
