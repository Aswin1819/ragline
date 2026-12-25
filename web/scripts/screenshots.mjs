// Capture the README screenshots of the inspector UI with the system Chrome.
//   ragline serve -c examples/quickstart.yaml & ragline ui &   then:   npm run screenshots
// Writes PNGs to docs/images/. Set CHROME_PATH if Chrome is not in a standard place.
import { existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const here = dirname(fileURLToPath(import.meta.url));
const out = join(here, "..", "..", "docs", "images");
const base = process.env.RAGLINE_UI ?? "http://localhost:3107";
const chrome =
  process.env.CHROME_PATH ??
  [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
  ].find((p) => existsSync(p));

const shots = [
  { file: "ui-overview.png", tab: "overview", theme: "light", ready: "#ov-body .card" },
  {
    file: "ui-retrieval-lab.png",
    tab: "lab",
    theme: "light",
    fill: ["#lab-query", "What does the else clause on a loop do?"],
    submit: "#lab-form button[type=submit]",
    ready: "#lab-results article",
  },
  {
    file: "ui-answer-dark.png",
    tab: "answer",
    theme: "dark",
    fill: ["#ans-query", "How do I handle an exception in Python?"],
    submit: "#ans-form button[type=submit]",
    ready: "#ans-body section",
    timeout: 180_000,
  },
  { file: "ui-benchmarks.png", tab: "bench", theme: "light", ready: "#bench-body section" },
  { file: "ui-benchmarks-dark.png", tab: "bench", theme: "dark", ready: "#bench-body section" },
  { file: "ui-mobile.png", tab: "bench", theme: "dark", ready: "#bench-body section", mobile: true },
];

mkdirSync(out, { recursive: true });
const browser = await puppeteer.launch({ executablePath: chrome, headless: true });
try {
  for (const s of shots) {
    const page = await browser.newPage();
    await page.setViewport(s.mobile ? { width: 390, height: 844, deviceScaleFactor: 2 } : { width: 1440, height: 960 });
    await page.evaluateOnNewDocument((t) => localStorage.setItem("ragline-theme", t), s.theme);
    await page.goto(`${base}/#${s.tab}`, { waitUntil: "networkidle0" });
    if (s.fill) await page.type(s.fill[0], s.fill[1]);
    if (s.submit) await page.click(s.submit);
    await page.waitForSelector(s.ready, { timeout: s.timeout ?? 60_000 });
    await new Promise((r) => setTimeout(r, 400));
    if (s.scrollTo) await page.$eval(s.scrollTo, (el) => window.scrollTo(0, el.offsetTop - 220));
    await page.screenshot({ path: join(out, s.file) });
    console.log(`wrote docs/images/${s.file}`);
    await page.close();
  }
} finally {
  await browser.close();
}
