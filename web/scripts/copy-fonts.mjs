// Copy the Inter variable font (latin subset) next to the built CSS so the UI works offline.
import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const src = join(here, "..", "node_modules", "@fontsource-variable", "inter", "files");
const dest = join(here, "..", "..", "src", "ragline", "web", "static", "fonts");
mkdirSync(dest, { recursive: true });
for (const f of ["inter-latin-wght-normal.woff2"]) copyFileSync(join(src, f), join(dest, f));
console.log(`fonts -> ${dest}`);
