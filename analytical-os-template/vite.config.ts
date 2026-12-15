import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const sharedSkinsDir = path.resolve(__dirname, "../assets/skins");
const vendoredSkinsDir = path.resolve(__dirname, "./src/vendored-skins");
const resolvedSkinsDir = fs.existsSync(path.join(sharedSkinsDir, "tokens.css"))
  ? sharedSkinsDir
  : vendoredSkinsDir;

export default defineConfig({
  base: "/adam/analytical-os/",
  plugins: [react()],
  resolve: {
    alias: {
      "@adam-skins": resolvedSkinsDir,
      "@skins": sharedSkinsDir,
      "@cartridges": path.resolve(__dirname, "../assets/cartridges"),
    },
  },
  server: {
    fs: {
      allow: [path.resolve(__dirname, "..")],
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});