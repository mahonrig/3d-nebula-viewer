import { rmSync } from "node:fs";
import { fileURLToPath } from "node:url";

// The built site goes to ../docs, which GitHub Pages serves. The scene data lives there too (docs/data) and is never touched by a build.
const docs = fileURLToPath(new URL("../docs/", import.meta.url));
const clearOldAssets = { name: "clear-old-assets", apply: "build", buildStart() { rmSync(docs + "assets", { recursive: true, force: true }); } };

export default {
  base: "./",
  publicDir: docs,
  plugins: [clearOldAssets],
  build: { outDir: docs, emptyOutDir: false, copyPublicDir: false, assetsInlineLimit: 0, chunkSizeWarningLimit: 4000 },
};
