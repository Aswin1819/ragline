// Ragline inspector: plain ES module, no runtime dependencies, no build step for the JS.
// Styling comes from app.css (Tailwind, built from web/src/input.css).
//
// Layout of this file:
//   1. utilities (API client, DOM builder, formatters, shared components)
//   2. one section per tab: Overview, Documents, Retrieval lab, Ask, Benchmarks
//   3. theme, tab routing, startup
//
// Safety rule used throughout: data from the API is only ever inserted as text
// (text nodes via h()). API data is never assigned to innerHTML.

// ════════════════════════════════════════════════════════════════════
// 1. Utilities
// ════════════════════════════════════════════════════════════════════

// window.RAGLINE_API is set by /config.js (served by the backend). An empty string
// means "same origin", so "/api/stats" is fetched from wherever this page came from.
const API_BASE = String(window.RAGLINE_API ?? "").replace(/\/+$/, "");

class ApiError extends Error {
  constructor(title, message) {
    super(message);
    this.title = title;
  }
}

/** Call the API and return parsed JSON. Throws ApiError with a plain-language title and detail. */
async function api(path, { method = "GET", body } = {}) {
  // X-Ragline marks requests from a Ragline client; the API refuses POSTs without it.
  const opts = { method, headers: { Accept: "application/json", "X-Ragline": "1" } };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  let resp;
  try {
    resp = await fetch(API_BASE + path, opts);
  } catch {
    throw new ApiError(
      "Can't reach the Ragline API",
      `Nothing answered at ${API_BASE || location.origin}. Start it with "ragline serve -c your-config.yaml", then try again.`,
    );
  }
  const raw = await resp.text();
  let data = null;
  try {
    data = raw ? JSON.parse(raw) : null;
  } catch {
    /* non-JSON body; handled below */
  }
  if (!resp.ok) {
    // FastAPI errors look like {"detail": "..."}; validation errors make detail an array.
    let detail = data && data.detail !== undefined ? data.detail : raw.slice(0, 500);
    if (Array.isArray(detail)) detail = detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
    else if (typeof detail !== "string") detail = JSON.stringify(detail);
    const title =
      resp.status === 409
        ? "Already running"
        : resp.status >= 500
          ? "The server hit an error"
          : "The request was rejected";
    throw new ApiError(title, `${detail || resp.statusText} (HTTP ${resp.status} from ${path})`);
  }
  if (data === null && raw) throw new ApiError("Unexpected response", `${path} did not return JSON.`);
  return data;
}

/**
 * Tiny DOM builder: h("div", {class: "x", onclick: fn}, "text", childNode, [more]).
 * - string/number children become text nodes (so they are always escaped)
 * - null/undefined/false children are skipped, arrays are flattened
 * - props: "class", "dataset" (object), "style" (object), on* handlers,
 *   boolean props (hidden/disabled/checked) and anything else as an attribute.
 */
function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, val] of Object.entries(props || {})) {
    if (val === undefined || val === null || val === false) continue;
    if (key === "class") el.className = val;
    else if (key === "dataset") Object.assign(el.dataset, val);
    else if (key === "style") Object.assign(el.style, val);
    else if (key.startsWith("on") && typeof val === "function") el.addEventListener(key.slice(2), val);
    else if (val === true) el.setAttribute(key, "");
    else el.setAttribute(key, String(val));
  }
  appendChildren(el, children);
  return el;
}

function appendChildren(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

/** Replace all children of a container. */
function mount(container, ...children) {
  container.replaceChildren();
  appendChildren(container, children);
}

const $ = (id) => document.getElementById(id);
const DASH = "–";

const isNum = (x) => typeof x === "number" && Number.isFinite(x);
const fmtFixed = (x, digits = 3) => (isNum(x) ? x.toFixed(digits) : DASH);
const fmtInt = (x) => (isNum(x) ? Math.round(x).toLocaleString("en-US") : DASH);
/** Scores span very different ranges (bm25 ~10, rrf ~0.016), so use 3 significant decimals. */
const fmtScore = (x) => (isNum(x) ? (Math.abs(x) < 0.1 && x !== 0 ? x.toFixed(4) : x.toFixed(3)) : DASH);
const fmtMs = (x) =>
  isNum(x) ? (x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${x < 10 ? x.toFixed(1) : Math.round(x)} ms`) : DASH;
const fmtUsd = (x) => (isNum(x) ? `$${x < 0.01 && x > 0 ? x.toFixed(6) : x.toFixed(4)}` : DASH);
const shortHash = (s) => (s ? String(s).slice(0, 10) : DASH);
const plural = (n, word) => `${fmtInt(n)} ${word}${n === 1 ? "" : "s"}`;

/** Show a timestamp as "25 Dec 2026, 09:46" (local time). Accepts ISO strings or epoch seconds. */
function fmtDate(value) {
  if (!value) return DASH;
  const d = new Date(isNum(value) && value < 1e12 ? value * 1000 : value);
  if (Number.isNaN(d.getTime())) return String(value);
  return d.toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** Generic table: columns = [{label, get(row) → string|Node, num?}]. */
function table(columns, rows, { onRowClick, rowClass, caption } = {}) {
  const thead = h(
    "thead",
    {},
    h(
      "tr",
      {},
      columns.map((c) => h("th", { class: c.num ? "num" : "", scope: "col" }, c.label)),
    ),
  );
  const tbody = h(
    "tbody",
    {},
    rows.map((row) => {
      const cls = [onRowClick ? "is-clickable" : "", rowClass ? rowClass(row) : ""].join(" ").trim();
      const tr = h(
        "tr",
        { class: cls || null, tabindex: onRowClick ? "0" : null },
        columns.map((c) => h("td", { class: c.num ? "num" : c.class || "" }, c.get(row))),
      );
      if (onRowClick) {
        tr.addEventListener("click", () => onRowClick(row, tr));
        tr.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            onRowClick(row, tr);
          }
        });
      }
      return tr;
    }),
  );
  return h(
    "div",
    { class: "overflow-x-auto" },
    h("table", { class: "data-table" }, caption ? h("caption", { class: "sr-only" }, caption) : null, thead, tbody),
  );
}

const BADGE = {
  neutral: "badge-neutral",
  primary: "badge-primary",
  success: "badge-success",
  warning: "badge-warning",
  danger: "badge-danger",
  info: "badge-info",
};
function badge(text, kind = "neutral") {
  return h("span", { class: BADGE[kind] || BADGE.neutral }, text);
}

/** Map a status string to a badge colour. */
function statusBadge(status) {
  const s = String(status || "unknown").toLowerCase();
  const kind = ["ok", "active", "succeeded", "success", "done", "completed", "ready"].includes(s)
    ? "success"
    : ["failed", "error", "aborted"].includes(s)
      ? "danger"
      : ["running", "building", "pending", "staging"].includes(s)
        ? "warning"
        : "neutral";
  return badge(status || "unknown", kind);
}

function card(title, ...body) {
  return h(
    "section",
    { class: "card min-w-0" },
    title ? h("div", { class: "card-header" }, h("h2", { class: "card-title" }, title)) : null,
    h("div", { class: "card-body" }, body),
  );
}

function kvList(pairs) {
  return h(
    "dl",
    { class: "grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)] gap-x-4 gap-y-2 text-sm" },
    pairs.map(([k, v]) => [
      h("dt", { class: "truncate text-muted-foreground", title: k }, k),
      h("dd", { class: "min-w-0 break-words font-mono text-xs leading-5" }, v ?? DASH),
    ]),
  );
}

function jsonBlock(obj) {
  return h("pre", { class: "pre mt-2 max-h-72 overflow-auto rounded-md bg-muted p-3" }, JSON.stringify(obj, null, 2));
}

/** Friendly empty state: a title, one helpful sentence, and an optional command to run. */
function emptyState(title, hint, command) {
  return h(
    "div",
    { class: "empty" },
    h("p", { class: "empty-title" }, title),
    hint ? h("p", { class: "max-w-md" }, hint) : null,
    command ? h("code", { class: "code mt-1" }, command) : null,
  );
}

/** Grey placeholder blocks while data loads. */
function skeleton(lines = 3, label = "Loading") {
  return h(
    "div",
    { class: "space-y-3", role: "status", "aria-live": "polite" },
    h("span", { class: "sr-only" }, `${label}…`),
    Array.from({ length: lines }, (_, i) => h("div", { class: "skeleton h-10", style: { width: `${100 - i * 12}%` } })),
  );
}

// ── Error banner ────────────────────────────────────────────────────
function showError(err) {
  $("error-title").textContent = err?.title || "Something went wrong";
  $("error-text").textContent = err instanceof Error ? err.message : String(err);
  $("error-wrap").hidden = false;
  console.error(err);
}
function clearError() {
  $("error-wrap").hidden = true;
}

/**
 * Run an async action with a busy button and error reporting.
 * Returns the action's result, or undefined if it threw.
 */
async function withBusy(button, action, busyLabel) {
  const label = button?.textContent;
  if (button) {
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    if (busyLabel) button.textContent = busyLabel;
  }
  clearError();
  try {
    return await action();
  } catch (err) {
    showError(err);
    return undefined;
  } finally {
    if (button) {
      button.disabled = false;
      button.removeAttribute("aria-busy");
      if (busyLabel) button.textContent = label;
    }
  }
}

/** Mark a form field invalid (or valid again) with a message right under it. */
function setFieldError(el, message) {
  const id = `${el.id}-error`;
  document.getElementById(id)?.remove();
  if (!message) {
    el.removeAttribute("aria-invalid");
    el.removeAttribute("aria-describedby");
    return;
  }
  el.setAttribute("aria-invalid", "true");
  el.setAttribute("aria-describedby", id);
  el.insertAdjacentElement("afterend", h("p", { id, class: "field-error" }, message));
}

/** Parse an optional filters textarea. Empty → null. Must be a JSON object; errors show at the field. */
function parseFilters(el) {
  const t = el.value.trim();
  setFieldError(el, null);
  if (!t) return null;
  let v;
  try {
    v = JSON.parse(t);
  } catch (err) {
    setFieldError(el, 'Not valid JSON. Example: {"source": "web"}');
    el.focus();
    throw new ApiError("Filters are not valid JSON", `${err.message}. Example: {"source": "web"}`);
  }
  if (v === null || typeof v !== "object" || Array.isArray(v)) {
    setFieldError(el, 'Use a JSON object, for example {"source": "web"}');
    el.focus();
    throw new ApiError("Filters must be a JSON object", 'Use key/value pairs, for example {"source": "web"}.');
  }
  return v;
}

function clampInt(value, lo, hi, fallback) {
  const n = parseInt(value, 10);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : fallback;
}

// ════════════════════════════════════════════════════════════════════
// Shared: result card (used by Retrieval lab and Ask contexts)
// ════════════════════════════════════════════════════════════════════

const STAGES = ["dense", "bm25", "rrf", "rerank"];
const PREVIEW_CHARS = 220;

/** Compact per-stage score + rank grid; "–" where a stage did not run. */
function stageTable(result) {
  const scores = result.scores || {};
  const ranks = result.ranks || {};
  return h(
    "div",
    { class: "mt-3 grid grid-cols-4 gap-1 text-center", role: "group", "aria-label": "Score and rank at each stage" },
    STAGES.map((s) =>
      h(
        "div",
        { class: `rounded-md px-1 py-1 ${isNum(scores[s]) ? "bg-muted" : "bg-muted/40 text-muted-foreground"}` },
        h("div", { class: "text-[11px] font-medium uppercase tracking-wide text-muted-foreground" }, s),
        h("div", { class: "font-mono text-xs tabular-nums" }, fmtScore(scores[s])),
        h("div", { class: "text-[11px] text-muted-foreground" }, isNum(ranks[s]) ? `#${ranks[s]}` : DASH),
      ),
    ),
  );
}

/** Text preview that expands to the full text on demand. */
function expandableText(text) {
  const full = String(text ?? "");
  const pre = h("p", { class: "mt-3 whitespace-pre-wrap break-words text-sm leading-relaxed" });
  if (full.length <= PREVIEW_CHARS) {
    pre.textContent = full;
    return pre;
  }
  pre.textContent = full.slice(0, PREVIEW_CHARS) + "…";
  let expanded = false;
  const toggle = h(
    "button",
    {
      type: "button",
      class: "mt-1 text-xs font-medium text-primary hover:underline",
      "aria-expanded": "false",
      onclick: (ev) => {
        ev.stopPropagation(); // don't trigger the card's pin-on-click
        expanded = !expanded;
        pre.textContent = expanded ? full : full.slice(0, PREVIEW_CHARS) + "…";
        toggle.textContent = expanded ? "Show less" : `Show all ${fmtInt(full.length)} characters`;
        toggle.setAttribute("aria-expanded", String(expanded));
      },
    },
    `Show all ${fmtInt(full.length)} characters`,
  );
  return h("div", {}, pre, toggle);
}

/**
 * One ranked result.
 * opts.relevant: Set of relevant doc ids (marks the card green)
 * opts.extra:    extra node(s) for the header (e.g. rank movement)
 * opts.share:    0..1, the score's position within its column (drawn as a bar)
 */
function resultCard(result, opts = {}) {
  const isRelevant = opts.relevant && opts.relevant.has(String(result.doc_id));
  return h(
    "article",
    { class: `result${isRelevant ? " is-relevant" : ""}`, dataset: { chunk: String(result.chunk_id) } },
    h(
      "div",
      { class: "flex items-start gap-3" },
      h(
        "span",
        {
          class:
            "mt-0.5 inline-flex h-7 min-w-7 items-center justify-center rounded-md bg-muted px-1.5 font-mono text-xs font-semibold",
        },
        `#${result.rank ?? "?"}`,
      ),
      h(
        "div",
        { class: "min-w-0 flex-1" },
        h("div", { class: "truncate font-medium", title: result.uri || result.doc_id || "" }, result.doc_id ?? DASH),
        h("div", { class: "truncate font-mono text-xs text-muted-foreground" }, result.chunk_id ?? DASH),
      ),
      opts.extra || null,
      isRelevant ? badge("relevant", "success") : null,
    ),
    isNum(opts.share)
      ? h(
          "div",
          { class: "mt-3 flex items-center gap-2" },
          h(
            "div",
            { class: "score-bar", role: "img", "aria-label": `final score ${fmtScore(result.score)}` },
            h("span", { style: { width: `${Math.max(4, Math.round(opts.share * 100))}%` } }),
          ),
          h("span", { class: "w-14 text-right font-mono text-xs tabular-nums" }, fmtScore(result.score)),
        )
      : null,
    stageTable(result),
    expandableText(result.text),
  );
}

// ════════════════════════════════════════════════════════════════════
// 2a. Overview
// ════════════════════════════════════════════════════════════════════

function stat(label, value, hint) {
  return h(
    "div",
    { class: "card p-4" },
    h("div", { class: "text-xs font-medium uppercase tracking-wide text-muted-foreground" }, label),
    h("div", { class: "mt-1 truncate text-2xl font-semibold tabular-nums", title: String(value) }, value),
    hint ? h("div", { class: "mt-1 text-xs text-muted-foreground" }, hint) : null,
  );
}

/** Flatten nested config into ["a.b.c", value] pairs for a compact summary. */
function flattenConfig(obj, prefix = "", out = []) {
  for (const [k, v] of Object.entries(obj || {})) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length) flattenConfig(v, key, out);
    else out.push([key, typeof v === "string" ? v : JSON.stringify(v)]);
  }
  return out;
}

function toMs(value) {
  if (isNum(value)) return value < 1e12 ? value * 1000 : value;
  const t = Date.parse(value);
  return Number.isFinite(t) ? t : NaN;
}

function runDuration(run) {
  const a = toMs(run.started_at);
  const b = toMs(run.finished_at);
  return Number.isFinite(a) && Number.isFinite(b) ? `${((b - a) / 1000).toFixed(1)} s` : DASH;
}

const STAGE_COLORS = ["bg-chart-1", "bg-chart-2", "bg-chart-3", "bg-chart-4", "bg-primary", "bg-info", "bg-warning"];

/** Horizontal stacked bar of where ingest time went, with a legend. */
function stageBar(stages) {
  const total = stages.reduce((acc, [, s]) => acc + (isNum(s.seconds) ? s.seconds : 0), 0);
  if (total <= 0) return null;
  const parts = stages.filter(([, s]) => isNum(s.seconds) && s.seconds > 0);
  return h(
    "div",
    { class: "space-y-2" },
    h(
      "div",
      {
        class: "flex h-2.5 overflow-hidden rounded-full bg-muted",
        role: "img",
        "aria-label": "Share of ingest time per stage",
      },
      parts.map(([name, s], i) =>
        h("span", {
          class: STAGE_COLORS[i % STAGE_COLORS.length],
          style: { width: `${(100 * s.seconds) / total}%` },
          title: `${name}: ${s.seconds.toFixed(2)} s`,
        }),
      ),
    ),
    h(
      "div",
      { class: "flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground" },
      parts.map(([name, s], i) =>
        h(
          "span",
          { class: "inline-flex items-center gap-1.5" },
          h("span", { class: `h-2 w-2 rounded-full ${STAGE_COLORS[i % STAGE_COLORS.length]}` }),
          `${name} ${((100 * s.seconds) / total).toFixed(0)}%`,
        ),
      ),
    ),
  );
}

function renderRun(run) {
  const counts = run.counts || {};
  const stages = Object.entries(run.stages || {});
  const cost = run.cost || {};
  const errors = (run.errors || []).length;
  const warnings = run.warnings || [];
  return h(
    "article",
    { class: "card" },
    h(
      "div",
      { class: "card-header" },
      h("h3", { class: "card-title font-mono" }, run.run_id ?? DASH),
      statusBadge(run.status),
      run.activated ? badge("activated", "primary") : null,
      run.resumed ? badge("resumed", "info") : null,
      h("span", { class: "ml-auto text-xs text-muted-foreground" }, `${fmtDate(run.started_at)} · ${runDuration(run)}`),
    ),
    h(
      "div",
      { class: "card-body space-y-4" },
      h(
        "dl",
        { class: "grid grid-cols-2 gap-3 text-sm sm:grid-cols-4" },
        [
          ["Added", counts.added],
          ["Updated", counts.updated],
          ["Unchanged", counts.unchanged],
          ["Deleted", counts.deleted],
          ["Failed", counts.failed],
          ["Chunks embedded", counts.chunks_embedded],
          ["Chunks reused", counts.chunks_reused],
          ["Cost", null],
        ].map(([k, v]) =>
          h(
            "div",
            {},
            h("dt", { class: "text-xs text-muted-foreground" }, k),
            h(
              "dd",
              { class: `font-mono tabular-nums ${k === "Failed" && v > 0 ? "font-semibold text-danger" : ""}` },
              k === "Cost" ? fmtUsd(cost.usd) : fmtInt(v),
            ),
          ),
        ),
      ),
      stageBar(stages),
      errors ? h("p", { class: "text-sm text-danger" }, `${plural(errors, "document")} failed in this run.`) : null,
      warnings.length
        ? h(
            "div",
            { class: "text-sm" },
            h("p", { class: "font-medium text-warning" }, `${plural(warnings.length, "warning")} to check:`),
            h(
              "ul",
              { class: "mt-1 list-disc space-y-0.5 pl-5 text-muted-foreground" },
              warnings
                .slice(0, 8)
                .map((w) => h("li", {}, h("span", { class: "font-mono" }, w.doc_id), `: ${w.warning}`)),
            ),
          )
        : null,
      h("p", { class: "font-mono text-xs text-muted-foreground" }, `version ${run.version ?? DASH}`),
    ),
  );
}

async function loadOverview() {
  const body = $("ov-body");
  mount(body, skeleton(4, "Loading index stats"));
  const stats = await withBusy($("ov-refresh"), () => api("/api/stats"));
  if (!stats) {
    mount(body, emptyState("Couldn't load the index", "Check the message above, then press Refresh."));
    return;
  }

  const versions = [...(stats.versions || [])].sort((a, b) => toMs(b.created_at) - toMs(a.created_at));
  const runs = [...(stats.runs || [])].sort((a, b) => toMs(b.started_at) - toMs(a.started_at));
  const config = flattenConfig(stats.config);
  const active = versions.find((v) => v.version === stats.active_version);

  mount(
    body,
    h(
      "div",
      { class: "space-y-6" },
      h(
        "div",
        { class: "grid grid-cols-2 gap-4 lg:grid-cols-4" },
        stat("Documents", fmtInt(stats.n_docs), "in the active version"),
        stat(
          "Chunks",
          fmtInt(stats.n_chunks),
          stats.n_docs ? `${(stats.n_chunks / stats.n_docs).toFixed(1)} per document` : null,
        ),
        stat("Versions", fmtInt(versions.length), "kept for rollback"),
        stat("Ingest runs", fmtInt(runs.length), runs[0] ? `last ${fmtDate(runs[0].started_at)}` : "none yet"),
      ),
      stats.active_version
        ? h(
            "div",
            { class: "alert-info" },
            h(
              "p",
              {},
              "Serving version ",
              h("span", { class: "code" }, stats.active_version),
              active ? ` · ${plural(active.n_docs, "document")}, embedding size ${fmtInt(active.dim)}` : "",
            ),
          )
        : h(
            "div",
            { class: "alert-warning" },
            h(
              "p",
              {},
              "Nothing is indexed yet. Run an ingest to build the first version: ",
              h("span", { class: "code" }, "ragline ingest"),
            ),
          ),
      h(
        "div",
        { class: "grid gap-6 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]" },
        card(
          "Index versions",
          versions.length
            ? table(
                [
                  {
                    label: "Version",
                    get: (v) => h("span", { class: "font-mono text-xs" }, v.version),
                  },
                  { label: "Created", get: (v) => fmtDate(v.created_at) },
                  { label: "Status", get: (v) => statusBadge(v.status) },
                  { label: "Docs", get: (v) => fmtInt(v.n_docs), num: true },
                  { label: "Chunks", get: (v) => fmtInt(v.n_chunks), num: true },
                  {
                    label: "Fingerprint",
                    get: (v) =>
                      h("span", { class: "font-mono text-xs", title: v.fingerprint || "" }, shortHash(v.fingerprint)),
                  },
                ],
                versions,
                {
                  rowClass: (v) => (v.version === stats.active_version ? "is-selected" : ""),
                  caption: "Index versions",
                },
              )
            : emptyState("No versions yet", "Each ingest builds a new version and swaps it in atomically."),
        ),
        card(
          "Pipeline config",
          config.length ? kvList(config) : emptyState("No config reported", "The API did not send its configuration."),
        ),
      ),
      h("h2", { class: "section-title" }, "Recent ingest runs"),
      runs.length
        ? h("div", { class: "grid gap-4 lg:grid-cols-2" }, runs.slice(0, 10).map(renderRun))
        : emptyState(
            "No ingest runs yet",
            "Runs appear here with per-stage timings, counts and cost.",
            "ragline ingest -c ragline.yaml",
          ),
    ),
  );
}

// ════════════════════════════════════════════════════════════════════
// 2b. Documents
// ════════════════════════════════════════════════════════════════════

const docState = { q: "", limit: 25, offset: 0, total: 0, selected: null };

/**
 * doc_ids may contain slashes ("guides/setup.md"). The server route is
 * /api/documents/{doc_id:path}, so encode each path segment but keep the "/"
 * separators (an encoded %2F is rejected by some proxies).
 */
function docUrl(docId) {
  return "/api/documents/" + String(docId).split("/").map(encodeURIComponent).join("/");
}

async function loadDocuments() {
  const list = $("doc-list");
  mount(list, h("div", { class: "p-3" }, skeleton(5, "Loading documents")));
  const params = new URLSearchParams({ q: docState.q, limit: docState.limit, offset: docState.offset });
  const data = await withBusy(null, () => api(`/api/documents?${params}`));
  if (!data) {
    mount(
      list,
      h("div", { class: "p-3" }, emptyState("Couldn't load documents", "Check the message above and try again.")),
    );
    return;
  }
  docState.total = data.total ?? 0;
  const items = data.items || [];

  mount(
    list,
    items.length
      ? table(
          [
            {
              label: "Document",
              get: (d) =>
                h(
                  "div",
                  { class: "min-w-0" },
                  h("div", { class: "max-w-[13rem] truncate font-medium sm:max-w-[22rem]", title: d.doc_id }, d.doc_id),
                  h("div", { class: "text-xs text-muted-foreground" }, d.source ?? DASH),
                ),
            },
            { label: "Chunks", get: (d) => fmtInt(d.n_chunks), num: true },
          ],
          items,
          {
            onRowClick: (d, tr) => {
              for (const row of list.querySelectorAll("tr.is-selected")) row.classList.remove("is-selected");
              tr.classList.add("is-selected");
              loadDocDetail(d.doc_id).then(() => {
                // Single-column layout: the detail sits below the list, so bring it into view.
                if (!matchMedia(LG_BREAKPOINT).matches) $("doc-detail").scrollIntoView({ behavior: scrollBehavior() });
              });
            },
            rowClass: (d) => (d.doc_id === docState.selected ? "is-selected" : ""),
            caption: "Indexed documents",
          },
        )
      : h(
          "div",
          { class: "p-3" },
          docState.q
            ? emptyState(`No documents match "${docState.q}"`, "Try part of a file name or a source name.")
            : emptyState("No documents indexed", "Add sources to your config and run an ingest.", "ragline ingest"),
        ),
  );

  const from = docState.total ? docState.offset + 1 : 0;
  const to = Math.min(docState.offset + items.length, docState.total);
  $("doc-page").textContent = docState.total ? `${fmtInt(from)}–${fmtInt(to)} of ${fmtInt(docState.total)}` : "";
  $("doc-prev").disabled = docState.offset <= 0;
  $("doc-next").disabled = docState.offset + docState.limit >= docState.total;
  if (!docState.selected) {
    mount(
      $("doc-detail"),
      emptyState("Pick a document", "Select a row to see its metadata and every chunk it was split into."),
    );
  }
}

/** Pull a printable char range / page range out of chunk metadata (key names vary by chunker). */
function chunkLocation(meta = {}) {
  const parts = [];
  const start = meta.char_start ?? meta.start_char ?? meta.start;
  const end = meta.char_end ?? meta.end_char ?? meta.end;
  if (isNum(start) || isNum(end)) parts.push(`chars ${start ?? "?"}–${end ?? "?"}`);
  const pStart = meta.page_start ?? meta.page;
  const pEnd = meta.page_end;
  if (Array.isArray(meta.pages) && meta.pages.length) parts.push(`pages ${meta.pages.join(", ")}`);
  else if (pStart !== undefined)
    parts.push(pEnd !== undefined && pEnd !== pStart ? `pages ${pStart}–${pEnd}` : `page ${pStart}`);
  return parts.join(" · ");
}

function headingPath(meta = {}) {
  const hp = meta.heading_path ?? meta.headings;
  if (!hp) return "";
  return Array.isArray(hp) ? hp.join(" › ") : String(hp);
}

/** Metadata keys already shown in the chunk header; the rest go in a collapsible JSON block. */
const SHOWN_CHUNK_KEYS = new Set([
  "char_start",
  "char_end",
  "start_char",
  "end_char",
  "start",
  "end",
  "page",
  "pages",
  "page_start",
  "page_end",
  "heading_path",
  "headings",
]);

function renderChunk(chunk) {
  const meta = chunk.metadata || {};
  const rest = Object.fromEntries(Object.entries(meta).filter(([k]) => !SHOWN_CHUNK_KEYS.has(k)));
  const text = String(chunk.text ?? "");
  return h(
    "article",
    { class: "rounded-lg border border-border", id: `chunk-${chunk.chunk_id}` },
    h(
      "div",
      { class: "flex flex-wrap items-center gap-2 border-b border-border bg-muted/50 px-3 py-2 text-xs" },
      badge(`#${chunk.index}`, "primary"),
      chunkLocation(meta) ? h("span", { class: "font-mono text-muted-foreground" }, chunkLocation(meta)) : null,
      headingPath(meta) ? h("span", { class: "font-medium" }, headingPath(meta)) : null,
      h("span", { class: "ml-auto font-mono text-muted-foreground" }, `${fmtInt(text.length)} chars`),
    ),
    h("p", { class: "whitespace-pre-wrap break-words px-3 py-3 text-sm leading-relaxed" }, text),
    Object.keys(rest).length
      ? h(
          "details",
          { class: "px-3 pb-3 text-xs" },
          h("summary", { class: "cursor-pointer text-muted-foreground hover:text-foreground" }, "Chunk metadata"),
          jsonBlock(rest),
        )
      : null,
  );
}

async function loadDocDetail(docId) {
  docState.selected = docId;
  const pane = $("doc-detail");
  mount(pane, h("div", { class: "card card-body" }, skeleton(6, `Loading ${docId}`)));
  const data = await withBusy(null, () => api(docUrl(docId)));
  if (!data) {
    mount(
      pane,
      emptyState("Couldn't load this document", "It may have been removed by a newer ingest. Refresh the list."),
    );
    return;
  }
  const doc = data.document || {};
  const chunks = [...(data.chunks || [])].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
  const totalChars = chunks.reduce((acc, c) => acc + String(c.text ?? "").length, 0);
  mount(
    pane,
    h(
      "section",
      { class: "card" },
      h(
        "div",
        { class: "card-header" },
        h("h2", { class: "card-title break-all" }, doc.doc_id ?? docId),
        doc.source ? badge(doc.source, "neutral") : null,
      ),
      h(
        "div",
        { class: "card-body space-y-4" },
        kvList([
          ["URI", doc.uri],
          ["Content hash", doc.content_hash],
          ["Chunks", fmtInt(doc.n_chunks ?? chunks.length)],
          ["Chunk size", chunks.length ? `${fmtInt(totalChars / chunks.length)} chars on average` : DASH],
        ]),
        doc.metadata && Object.keys(doc.metadata).length
          ? h(
              "details",
              { class: "text-sm" },
              h(
                "summary",
                { class: "cursor-pointer text-muted-foreground hover:text-foreground" },
                "Document metadata",
              ),
              jsonBlock(doc.metadata),
            )
          : null,
        h("h3", { class: "pt-2 text-sm font-semibold" }, `Chunks (${chunks.length})`),
        chunks.length
          ? h("div", { class: "space-y-3" }, chunks.map(renderChunk))
          : emptyState("No chunks", "The parser found no text in this document. Scanned PDFs need the OCR extra."),
      ),
    ),
  );
}

function initDocuments() {
  $("doc-search").addEventListener("submit", (ev) => {
    ev.preventDefault();
    docState.q = $("doc-q").value.trim();
    docState.offset = 0;
    loadDocuments();
  });
  $("doc-prev").addEventListener("click", () => {
    docState.offset = Math.max(0, docState.offset - docState.limit);
    loadDocuments();
  });
  $("doc-next").addEventListener("click", () => {
    docState.offset += docState.limit;
    loadDocuments();
  });
}

// ════════════════════════════════════════════════════════════════════
// 2c. Retrieval lab
// ════════════════════════════════════════════════════════════════════

const MODES = ["dense", "bm25", "hybrid"];
const MODE_LABEL = { dense: "Dense", bm25: "BM25", hybrid: "Hybrid" };
const labState = {
  // Each column is one retrieval config sent to /api/compare.
  configs: [
    { label: "", mode: "dense", rerank: false },
    { label: "", mode: "bm25", rerank: false },
    { label: "", mode: "hybrid", rerank: true },
  ],
  pinned: null, // chunk_id that stays highlighted after a click
};

const autoLabel = (c) => `${MODE_LABEL[c.mode] || c.mode}${c.rerank ? " + rerank" : ""}`;

/** Labels must be unique so the server's runs can be told apart; add #2, #3 to duplicates. */
function effectiveLabels(configs) {
  const seen = new Map();
  return configs.map((c) => {
    const base = c.label.trim() || autoLabel(c);
    const n = (seen.get(base) || 0) + 1;
    seen.set(base, n);
    return n === 1 ? base : `${base} #${n}`;
  });
}

function renderConfigEditors() {
  const box = $("lab-configs");
  const { configs } = labState;
  mount(
    box,
    configs.map((c, i) =>
      h(
        "div",
        { class: "flex flex-wrap items-center gap-2 rounded-lg border border-border bg-muted/40 p-2" },
        h("span", { class: "w-6 text-center text-xs font-semibold text-muted-foreground" }, String(i + 1)),
        h(
          "select",
          {
            class: "select h-8 w-auto flex-1 text-xs",
            "aria-label": `Column ${i + 1} retrieval mode`,
            onchange: (ev) => {
              c.mode = ev.target.value;
              renderConfigEditors();
            },
          },
          MODES.map((m) => h("option", { value: m, selected: m === c.mode }, MODE_LABEL[m])),
        ),
        h(
          "label",
          { class: "inline-flex items-center gap-1.5 text-xs font-medium" },
          h("input", {
            type: "checkbox",
            class: "checkbox",
            checked: c.rerank,
            onchange: (ev) => {
              c.rerank = ev.target.checked;
              renderConfigEditors();
            },
          }),
          "Rerank",
        ),
        h(
          "button",
          {
            type: "button",
            class: "btn-icon h-8 w-8",
            "aria-label": `Remove column ${i + 1}`,
            title: configs.length <= 2 ? "At least two columns are needed to compare" : "Remove column",
            disabled: configs.length <= 2,
            onclick: () => {
              configs.splice(i, 1);
              renderConfigEditors();
            },
          },
          "✕",
        ),
      ),
    ),
  );
  $("lab-add-col").disabled = configs.length >= 4;
}

/** Parse "a, b ,c" into a Set of doc ids (empty set → no relevance judging). */
function parseRelevant(text) {
  return new Set(
    text
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean),
  );
}

/**
 * Doc-level metrics over the top-k list.
 * recall@k = |relevant docs that appear in the top k| / |relevant docs|
 * MRR      = 1 / rank of the first result whose doc is relevant (0 if none)
 */
function relevanceMetrics(results, relevant, k) {
  const top = results.slice(0, k);
  const found = new Set(top.map((r) => String(r.doc_id)).filter((d) => relevant.has(d)));
  const firstHit = top.findIndex((r) => relevant.has(String(r.doc_id)));
  return { recall: found.size / relevant.size, mrr: firstHit >= 0 ? 1 / (firstHit + 1) : 0 };
}

/** "▲2" / "▼3" / "new" relative to where the same chunk sits in the first column. */
function rankMove(result, baselineRanks, colIndex) {
  if (colIndex === 0) return null;
  const before = baselineRanks.get(String(result.chunk_id));
  if (before === undefined) return h("span", { class: "badge-info", title: "Not in column 1's results" }, "new");
  const delta = before - result.rank;
  if (delta === 0) return h("span", { class: "badge-neutral", title: "Same rank as in column 1" }, "=");
  return h(
    "span",
    { class: delta > 0 ? "badge-success" : "badge-danger", title: `Rank #${before} in column 1` },
    `${delta > 0 ? "▲" : "▼"} ${Math.abs(delta)}`,
  );
}

/** Add/remove a CSS class on every result card for a given chunk_id across all columns. */
function markChunk(chunkId, cls, on) {
  for (const el of $("lab-results").querySelectorAll(".result")) {
    if (el.dataset.chunk === chunkId) el.classList.toggle(cls, on);
  }
}

function renderColumn(run, colIndex, ctx) {
  const results = run.results || [];
  const t = run.timings_ms || {};
  const metrics = ctx.relevant.size ? relevanceMetrics(results, ctx.relevant, ctx.k) : null;
  const scores = results.map((r) => r.score).filter(isNum);
  const lo = Math.min(...scores);
  const hi = Math.max(...scores);
  const share = (s) => (isNum(s) && hi > lo ? (s - lo) / (hi - lo) : 1);
  const breakdown = Object.entries(t)
    .filter(([key, v]) => key !== "total" && isNum(v))
    .map(([key, v]) => `${key} ${fmtMs(v)}`)
    .join(" · ");

  const cards = results.map((r) => {
    const el = resultCard(r, {
      relevant: ctx.relevant,
      extra: rankMove(r, ctx.baselineRanks, colIndex),
      share: share(r.score),
    });
    el.tabIndex = 0;
    if (labState.pinned === String(r.chunk_id)) el.classList.add("is-pinned");
    el.addEventListener("mouseenter", () => markChunk(el.dataset.chunk, "is-hl", true));
    el.addEventListener("mouseleave", () => markChunk(el.dataset.chunk, "is-hl", false));
    el.addEventListener("focus", () => markChunk(el.dataset.chunk, "is-hl", true));
    el.addEventListener("blur", () => markChunk(el.dataset.chunk, "is-hl", false));
    const togglePin = () => {
      // Clicking pins the chunk (stays highlighted in every column); clicking again unpins.
      if (labState.pinned) markChunk(labState.pinned, "is-pinned", false);
      labState.pinned = labState.pinned === el.dataset.chunk ? null : el.dataset.chunk;
      if (labState.pinned) markChunk(labState.pinned, "is-pinned", true);
    };
    el.addEventListener("click", togglePin);
    el.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") togglePin();
    });
    return el;
  });

  return h(
    "section",
    { class: "flex w-[85vw] max-w-md shrink-0 snap-start flex-col gap-3 sm:w-80 lg:w-auto lg:min-w-0 lg:flex-1" },
    h(
      "div",
      { class: "card p-3" },
      h(
        "div",
        { class: "flex items-center gap-2" },
        h(
          "span",
          {
            class:
              "flex h-6 w-6 items-center justify-center rounded-full bg-primary text-xs font-semibold text-primary-foreground",
          },
          String(colIndex + 1),
        ),
        h("h2", { class: "truncate font-semibold" }, run.label),
      ),
      h(
        "dl",
        { class: "mt-3 grid grid-cols-3 gap-2 text-center" },
        h(
          "div",
          {},
          h("dt", { class: "text-[11px] uppercase tracking-wide text-muted-foreground" }, "Latency"),
          h("dd", { class: "font-mono text-sm" }, fmtMs(t.total)),
        ),
        h(
          "div",
          {},
          h("dt", { class: "text-[11px] uppercase tracking-wide text-muted-foreground" }, `Recall@${ctx.k}`),
          h("dd", { class: "font-mono text-sm" }, metrics ? metrics.recall.toFixed(2) : DASH),
        ),
        h(
          "div",
          {},
          h("dt", { class: "text-[11px] uppercase tracking-wide text-muted-foreground" }, "MRR"),
          h("dd", { class: "font-mono text-sm" }, metrics ? metrics.mrr.toFixed(2) : DASH),
        ),
      ),
      breakdown ? h("p", { class: "mt-2 text-center font-mono text-[11px] text-muted-foreground" }, breakdown) : null,
    ),
    cards.length ? cards : emptyState("No results", "Nothing matched. Try fewer filters or a different mode."),
  );
}

async function runCompare(ev) {
  ev.preventDefault();
  const button = ev.submitter || $("lab-form").querySelector("button[type=submit]");
  const out = $("lab-results");
  await withBusy(
    button,
    async () => {
      const query = $("lab-query").value.trim();
      const k = clampInt($("lab-k").value, 1, 100, 10);
      const filters = parseFilters($("lab-filters"));
      const relevant = parseRelevant($("lab-relevant").value);
      const labels = effectiveLabels(labState.configs);
      const configs = labState.configs.map((c, i) => ({ label: labels[i], mode: c.mode, rerank: c.rerank }));

      mount(
        out,
        h(
          "div",
          { class: "grid gap-4 lg:grid-cols-3" },
          configs.map(() => skeleton(4, "Running retrieval")),
        ),
      );
      let data;
      try {
        data = await api("/api/compare", { method: "POST", body: { query, k, filters, configs } });
      } catch (err) {
        mount(out);
        throw err;
      }
      const runs = data.runs || [];
      // Rank of each chunk in the first column, used for the ▲/▼ movement hint.
      const baselineRanks = new Map((runs[0]?.results || []).map((r) => [String(r.chunk_id), r.rank]));
      labState.pinned = null;
      mount(
        out,
        runs.length
          ? h(
              "div",
              {
                class:
                  "-mx-4 flex snap-x gap-4 overflow-x-auto px-4 pb-2 sm:-mx-6 sm:px-6 lg:mx-0 lg:overflow-visible lg:px-0",
              },
              runs.map((run, i) => renderColumn(run, i, { relevant, k, baselineRanks })),
            )
          : emptyState("No runs returned", "The server answered but sent no results."),
      );
    },
    "Comparing…",
  );
}

function initLab() {
  renderConfigEditors();
  $("lab-add-col").addEventListener("click", () => {
    if (labState.configs.length < 4) labState.configs.push({ label: "", mode: "hybrid", rerank: false });
    renderConfigEditors();
  });
  $("lab-form").addEventListener("submit", runCompare);
  mount(
    $("lab-results"),
    emptyState(
      "Compare retrieval settings",
      "Type a query above and press Compare. Each column shows one setting's top results.",
    ),
  );
}

// ════════════════════════════════════════════════════════════════════
// 2d. Ask
// ════════════════════════════════════════════════════════════════════

/** Citation markers may arrive as 1, "1" or "[1]"; normalise to "1". */
const markerKey = (m) => String(m ?? "").replace(/[[\]\s]/g, "");

/**
 * Split answer text into text nodes and clickable citation buttons.
 * Handles "[1]" and grouped "[1, 3]" markers. resolve(n) returns the
 * context element to jump to, or null if the marker points nowhere.
 */
function renderAnswerText(text, resolve) {
  const out = [];
  const re = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
  let last = 0;
  for (const m of String(text ?? "").matchAll(re)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    for (const n of m[1].split(",").map((s) => s.trim())) {
      const target = resolve(n);
      out.push(
        target
          ? h(
              "button",
              { type: "button", class: "cite", "aria-label": `Show source ${n}`, onclick: () => jumpTo(target) },
              n,
            )
          : h("span", { class: "cite is-missing", title: "This marker has no matching source" }, n),
      );
    }
    last = m.index + m[0].length;
  }
  if (last < String(text ?? "").length) out.push(text.slice(last));
  return out;
}

/** Inline Markdown: `code`, **bold**, then citation markers. Builds nodes, never HTML strings. */
function renderInline(text, resolve) {
  const out = [];
  for (const part of String(text).split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/g)) {
    if (!part) continue;
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2)
      out.push(h("code", { class: "code" }, part.slice(1, -1)));
    else if (part.startsWith("**") && part.endsWith("**") && part.length > 4)
      out.push(h("strong", {}, renderAnswerText(part.slice(2, -2), resolve)));
    else out.push(renderAnswerText(part, resolve));
  }
  return out;
}

/**
 * Minimal, safe Markdown for answers: fenced code, headings, bullet/numbered lists and
 * paragraphs. Models often answer in Markdown; this keeps it readable without an HTML parser.
 */
function renderMarkdown(text, resolve) {
  const lines = String(text ?? "")
    .replace(/\r\n/g, "\n")
    .split("\n");
  const blocks = [];
  let para = [];
  let list = null;
  const flushPara = () => {
    if (para.length) blocks.push(h("p", {}, renderInline(para.join(" "), resolve)));
    para = [];
  };
  const flushList = () => {
    if (list) blocks.push(list);
    list = null;
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = line.match(/^\s*```/);
    if (fence) {
      flushPara();
      flushList();
      const code = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]);
      blocks.push(h("pre", { class: "pre overflow-x-auto rounded-md bg-muted p-3" }, code.join("\n")));
      continue;
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    const bullet = line.match(/^\s*(?:[-*]|\d+[.)])\s+(.*)$/);
    if (heading) {
      flushPara();
      flushList();
      blocks.push(h("h3", { class: "font-semibold" }, renderInline(heading[2], resolve)));
    } else if (bullet) {
      flushPara();
      if (!list)
        list = h(/^\s*\d/.test(line) ? "ol" : "ul", {
          class: /^\s*\d/.test(line) ? "list-decimal space-y-1 pl-5" : "list-disc space-y-1 pl-5",
        });
      list.append(h("li", {}, renderInline(bullet[1], resolve)));
    } else if (!line.trim()) {
      flushPara();
      flushList();
    } else {
      flushList();
      para.push(line.trim());
    }
  }
  flushPara();
  flushList();
  return h("div", { class: "space-y-3 text-base leading-relaxed" }, blocks);
}

function jumpTo(el) {
  el.scrollIntoView({ behavior: scrollBehavior(), block: "center" });
  el.classList.remove("animate-flash");
  void el.offsetWidth; // force reflow so the animation restarts on repeated clicks
  el.classList.add("animate-flash");
  for (const other of $("ans-body").querySelectorAll(".result.is-cited")) other.classList.remove("is-cited");
  el.classList.add("is-cited");
  el.focus({ preventScroll: true });
}

function renderUsage(usage) {
  // Lists and drafts get their own alerts above; the table shows a count instead.
  const hidden = new Set(["retrieval_ms", "weak_citations", "rejected_text"]);
  const entries = Object.entries(usage || {}).filter(([k]) => !hidden.has(k));
  if (Array.isArray(usage?.weak_citations)) entries.push(["weak_citations", usage.weak_citations.length]);
  const retrieval = usage?.retrieval_ms || {};
  if (!entries.length) return emptyState("No usage reported", null);
  return h(
    "div",
    { class: "space-y-3" },
    kvList(
      entries.map(([k, v]) => [
        k.replaceAll("_", " "),
        isNum(v) ? (/usd|cost/i.test(k) ? fmtUsd(v) : Number.isInteger(v) ? fmtInt(v) : v.toFixed(4)) : String(v),
      ]),
    ),
    isNum(retrieval.total)
      ? h(
          "p",
          { class: "text-xs text-muted-foreground" },
          `Retrieval took ${fmtMs(retrieval.total)} (` +
            Object.entries(retrieval)
              .filter(([k, v]) => k !== "total" && isNum(v))
              .map(([k, v]) => `${k} ${fmtMs(v)}`)
              .join(", ") +
            ")",
        )
      : null,
  );
}

async function runAnswer(ev) {
  ev.preventDefault();
  const button = ev.submitter || $("ans-form").querySelector("button[type=submit]");
  const out = $("ans-body");
  await withBusy(
    button,
    async () => {
      const body = {
        query: $("ans-query").value.trim(),
        k: clampInt($("ans-k").value, 1, 50, 5),
        mode: $("ans-mode").value,
        rerank: $("ans-rerank").checked,
        filters: parseFilters($("ans-filters")),
      };
      mount(out, h("div", { class: "card card-body" }, skeleton(3, "Retrieving sources and writing the answer")));
      const started = performance.now();
      let data;
      try {
        data = await api("/api/answer", { method: "POST", body });
      } catch (err) {
        mount(out);
        throw err;
      }
      const elapsed = performance.now() - started;
      const contexts = data.contexts || [];
      const citations = data.citations || [];

      // Build the context cards first so citation markers can point at them.
      const ctxCards = contexts.map((r, i) => {
        const el = resultCard(r, { extra: badge(`source ${i + 1}`, "primary") });
        el.id = `ctx-${i + 1}`;
        el.tabIndex = -1;
        return el;
      });
      const cardByChunk = new Map(contexts.map((r, i) => [String(r.chunk_id), ctxCards[i]]));
      const citeByMarker = new Map(citations.map((c) => [markerKey(c.marker), c]));
      // Prefer the explicit citation (marker → chunk_id); fall back to the n-th context.
      const resolve = (n) => {
        const c = citeByMarker.get(n);
        return (c && cardByChunk.get(String(c.chunk_id))) || ctxCards[Number(n) - 1] || null;
      };

      mount(
        out,
        h(
          "div",
          { class: "space-y-6" },
          data.abstained
            ? h(
                "div",
                { class: "alert-warning" },
                h(
                  "div",
                  {},
                  h("p", { class: "font-medium" }, "No answer: the sources don't support one"),
                  h(
                    "p",
                    { class: "mt-0.5 text-muted-foreground" },
                    "Ragline abstains instead of guessing. Reason: ",
                    h("span", { class: "code" }, data.abstain_reason || "not given"),
                  ),
                  data.usage?.rejected_text
                    ? h(
                        "details",
                        { class: "mt-2 text-sm" },
                        h("summary", {}, "Show the draft that was withheld (not properly cited)"),
                        h("p", { class: "mt-1 whitespace-pre-wrap text-muted-foreground" }, data.usage.rejected_text),
                      )
                    : null,
                ),
              )
            : null,
          !data.abstained && data.usage?.weak_citations?.length
            ? h(
                "div",
                { class: "alert-warning", role: "note" },
                h(
                  "div",
                  {},
                  h("p", { class: "font-medium" }, "Check these citations before relying on the answer"),
                  h(
                    "ul",
                    { class: "mt-1 list-disc pl-5 text-sm text-muted-foreground" },
                    data.usage.weak_citations.map((w) => h("li", {}, `[${w.marker}] ${w.reason}`)),
                  ),
                ),
              )
            : null,
          data.abstained && !data.text
            ? null
            : h(
                "section",
                { class: "card", "aria-live": "polite" },
                h(
                  "div",
                  { class: "card-header" },
                  h("h2", { class: "card-title" }, "Answer"),
                  data.abstained
                    ? null
                    : badge(plural(citations.length, "citation"), citations.length ? "success" : "warning"),
                  h("span", { class: "ml-auto text-xs text-muted-foreground" }, `${fmtMs(elapsed)} round trip`),
                ),
                h(
                  "div",
                  { class: "card-body" },
                  data.text
                    ? renderMarkdown(data.text, resolve)
                    : h("p", { class: "text-muted-foreground" }, "The model returned an empty answer."),
                ),
              ),
          h(
            "div",
            { class: "grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]" },
            h(
              "div",
              { class: "space-y-3" },
              h("h2", { class: "section-title" }, `Sources (${contexts.length})`),
              ctxCards.length
                ? ctxCards
                : emptyState("No sources retrieved", "Nothing in the index matched this question."),
            ),
            card("Usage and cost", renderUsage(data.usage)),
          ),
        ),
      );
    },
    "Thinking…",
  );
}

function initAnswer() {
  $("ans-form").addEventListener("submit", runAnswer);
  mount(
    $("ans-body"),
    emptyState("Ask anything about your documents", "Answers cite their sources with numbered markers you can click."),
  );
}

// ════════════════════════════════════════════════════════════════════
// 2e. Benchmarks
// ════════════════════════════════════════════════════════════════════

const DATASET_NAMES = { scifact: "SciFact", fiqa: "FiQA", financebench: "FinanceBench" };
const MODE_BAR = { dense: "bg-chart-1", bm25: "bg-chart-2", hybrid: "bg-chart-3" };
const MODE_DOT = { dense: "bg-chart-1", bm25: "bg-chart-2", hybrid: "bg-chart-3" };
const METRICS = [
  ["ndcg@10", "nDCG@10"],
  ["recall@10", "Recall@10"],
  ["mrr@10", "MRR@10"],
];
/** Smooth scrolling unless the OS asks for reduced motion. */
const scrollBehavior = () => (matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth");

/** Tailwind `lg` breakpoint, kept in step with tailwind.config.js. */
const LG_BREAKPOINT = "(min-width: 1024px)";
const benchState = { runs: [], selected: 0, metric: "ndcg@10", tables: new Set() };

const cellLabel = (r) => `${r.chunker} · ${MODE_LABEL[r.mode] || r.mode}${r.rerank ? " + rerank" : ""}`;

/** Horizontal bar chart of every cell for one dataset, sorted by the chosen metric. */
function benchChart(rows, metric) {
  const sorted = [...rows].filter((r) => isNum(r[metric])).sort((a, b) => b[metric] - a[metric]);
  const max = Math.max(...sorted.map((r) => r[metric]), 0.0001);
  return h(
    "ol",
    { class: "space-y-1.5", "aria-label": `Configurations ranked by ${metric}` },
    sorted.map((r, i) =>
      h(
        "li",
        {
          class:
            "grid grid-cols-[minmax(0,1fr)_4.5rem] items-center gap-x-3 gap-y-0.5 text-xs sm:grid-cols-[minmax(0,15rem)_minmax(0,1fr)_5rem]",
        },
        h(
          "span",
          { class: `col-span-2 truncate sm:col-span-1 ${i === 0 ? "font-semibold" : ""}`, title: cellLabel(r) },
          cellLabel(r),
        ),
        h(
          "span",
          { class: "flex items-center gap-2" },
          h(
            "span",
            { class: "h-4 flex-1 overflow-hidden rounded bg-muted" },
            h("span", {
              class: `block h-full rounded ${MODE_BAR[r.mode] || "bg-primary"} ${r.rerank ? "" : "opacity-50"}`,
              style: { width: `${(100 * r[metric]) / max}%` },
            }),
          ),
          h(
            "span",
            { class: `w-10 text-right font-mono tabular-nums ${i === 0 ? "font-semibold" : ""}` },
            r[metric].toFixed(3),
          ),
        ),
        h("span", { class: "text-right font-mono tabular-nums text-muted-foreground" }, fmtMs(r.p50_ms)),
      ),
    ),
  );
}

function chartLegend() {
  return h(
    "div",
    { class: "flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground" },
    MODES.map((m) =>
      h(
        "span",
        { class: "inline-flex items-center gap-1.5" },
        h("span", { class: `h-2.5 w-2.5 rounded-sm ${MODE_DOT[m]}` }),
        MODE_LABEL[m],
      ),
    ),
    h(
      "span",
      { class: "inline-flex items-center gap-1.5" },
      h("span", { class: "h-2.5 w-2.5 rounded-sm bg-foreground" }),
      "with rerank",
    ),
    h(
      "span",
      { class: "inline-flex items-center gap-1.5" },
      h("span", { class: "h-2.5 w-2.5 rounded-sm bg-foreground opacity-50" }),
      "no rerank",
    ),
    h("span", { class: "ml-auto" }, "right: p50 latency"),
  );
}

function renderDataset(name, rows, meta, metric) {
  const best = [...rows].sort((a, b) => (b["ndcg@10"] ?? -1) - (a["ndcg@10"] ?? -1))[0];
  const base = rows.find((r) => r.chunker === best.chunker && r.mode === "dense" && !r.rerank);
  const gain = base && best !== base ? best["ndcg@10"] - base["ndcg@10"] : null;
  const nq = meta?.n_queries ?? best?.n_queries;
  return h(
    "section",
    { class: "card" },
    h(
      "div",
      { class: "card-header" },
      h("h2", { class: "card-title text-base" }, DATASET_NAMES[name] || name),
      nq ? badge(`${fmtInt(nq)} queries`, "neutral") : null,
      meta?.corpus_used ? badge(`${fmtInt(meta.corpus_used)} docs`, "neutral") : null,
      meta?.relevance === "page" ? badge("page-level", "info") : null,
    ),
    h(
      "div",
      { class: "card-body space-y-5" },
      h(
        "div",
        { class: "grid gap-3 sm:grid-cols-3" },
        h(
          "div",
          { class: "rounded-lg bg-primary-soft p-3 sm:col-span-2" },
          h("div", { class: "text-xs font-medium uppercase tracking-wide text-primary" }, "Best setting"),
          h("div", { class: "mt-1 font-semibold" }, cellLabel(best)),
          h(
            "div",
            { class: "mt-1 text-xs text-muted-foreground" },
            `nDCG@10 ${fmtFixed(best["ndcg@10"])} · recall@10 ${fmtFixed(best["recall@10"])} · p50 ${fmtMs(best.p50_ms)}`,
          ),
        ),
        h(
          "div",
          { class: "rounded-lg bg-muted p-3" },
          h("div", { class: "text-xs font-medium uppercase tracking-wide text-muted-foreground" }, "vs plain dense"),
          h(
            "div",
            { class: `mt-1 text-xl font-semibold tabular-nums ${gain > 0 ? "text-success" : ""}` },
            gain === null ? "baseline" : `${gain >= 0 ? "+" : ""}${gain.toFixed(3)}`,
          ),
          gain !== null && base["ndcg@10"] > 0
            ? h(
                "div",
                { class: "text-xs text-muted-foreground" },
                `${((100 * gain) / base["ndcg@10"]).toFixed(0)}% nDCG@10`,
              )
            : null,
        ),
      ),
      chartViewToggle(name),
      benchState.tables.has(name)
        ? benchTable(rows, metric)
        : h("div", { class: "space-y-3" }, chartLegend(), benchChart(rows, metric)),
    ),
  );
}

/** Same numbers as the chart, as a table: readable without colour and by screen readers. */
function benchTable(rows, metric) {
  const sorted = [...rows].filter((r) => isNum(r[metric])).sort((a, b) => b[metric] - a[metric]);
  return table(
    [
      { label: "Chunker", get: (r) => r.chunker },
      { label: "Retrieval", get: (r) => MODE_LABEL[r.mode] || r.mode },
      { label: "Rerank", get: (r) => (r.rerank ? "yes" : "no") },
      { label: "nDCG@10", get: (r) => fmtFixed(r["ndcg@10"]), num: true },
      { label: "Recall@10", get: (r) => fmtFixed(r["recall@10"]), num: true },
      { label: "MRR@10", get: (r) => fmtFixed(r["mrr@10"]), num: true },
      { label: "p50", get: (r) => fmtMs(r.p50_ms), num: true },
    ],
    sorted,
  );
}

function chartViewToggle(name) {
  const asTable = benchState.tables.has(name);
  return h(
    "div",
    { class: "flex justify-end" },
    h(
      "button",
      {
        type: "button",
        class: "btn btn-ghost btn-sm",
        "aria-pressed": String(asTable),
        "data-chart-toggle": name,
        onclick: () => {
          if (asTable) benchState.tables.delete(name);
          else benchState.tables.add(name);
          renderBench();
          // Re-rendering replaces the button; keep keyboard focus on it.
          document.querySelector(`[data-chart-toggle="${CSS.escape(name)}"]`)?.focus();
        },
      },
      asTable ? "Show chart" : "Show as table",
    ),
  );
}

function renderAnswers(run) {
  const answers = run.answers || [];
  if (!answers.length) return null;
  const judge = run.judge || answers[0]?.judge || "";
  const isHeuristic = /heuristic|fake/i.test(judge);
  return card(
    "Answer quality",
    h(
      "div",
      { class: "space-y-3" },
      h(
        "p",
        { class: "text-sm text-muted-foreground" },
        "Judged by ",
        h("span", { class: "code" }, judge || "unknown"),
        isHeuristic ? " (an offline word-overlap heuristic: a smoke test, not a quality claim)." : ".",
        ` ${plural(answers[0]?.n ?? 0, "question")} per row.`,
      ),
      table(
        [
          { label: "Dataset", get: (a) => DATASET_NAMES[a.dataset] || a.dataset },
          {
            label: "Setting",
            get: (a) => h("span", {}, cellLabel(a), h("span", { class: "block text-xs text-muted-foreground" }, a.why)),
          },
          { label: "Faithfulness", get: (a) => fmtFixed(a.faithfulness, 2), num: true },
          { label: "Citations", get: (a) => fmtFixed(a.citation_accuracy, 2), num: true },
          { label: "Correctness", get: (a) => fmtFixed(a.correctness, 2), num: true },
          { label: "p50", get: (a) => fmtMs(a.p50_ms), num: true },
        ],
        answers,
        { caption: "Answer quality" },
      ),
    ),
  );
}

function renderBench() {
  const body = $("bench-body");
  const run = benchState.runs[benchState.selected];
  if (!run) {
    mount(
      body,
      emptyState(
        "No benchmark results yet",
        "Run the benchmark grid; results land in bench/results and show up here.",
        "ragline bench bench/configs/ci.yaml",
      ),
    );
    return;
  }
  const rows = run.rows || [];
  const byDataset = new Map();
  for (const r of rows) {
    if (!byDataset.has(r.dataset)) byDataset.set(r.dataset, []);
    byDataset.get(r.dataset).push(r);
  }
  mount(
    body,
    h(
      "div",
      { class: "space-y-6" },
      h(
        "div",
        { class: "flex flex-wrap items-center gap-3" },
        h(
          "p",
          { class: "text-sm text-muted-foreground" },
          `Run "${run.name}" from ${fmtDate(run.created_at)} · ${plural(rows.length, "configuration")}`,
        ),
        h(
          "div",
          {
            class: "ml-auto inline-flex rounded-md border border-border bg-card p-0.5",
            role: "radiogroup",
            "aria-label": "Metric",
          },
          METRICS.map(([key, label]) =>
            h(
              "button",
              {
                type: "button",
                role: "radio",
                "aria-checked": String(benchState.metric === key),
                class: `rounded px-3 py-1 text-xs font-medium ${benchState.metric === key ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"}`,
                onclick: () => {
                  benchState.metric = key;
                  renderBench();
                },
              },
              label,
            ),
          ),
        ),
      ),
      byDataset.size
        ? h(
            "div",
            { class: "grid gap-6 xl:grid-cols-2" },
            [...byDataset].map(([name, rs]) => renderDataset(name, rs, run.datasets?.[name], benchState.metric)),
          )
        : emptyState("This run has no rows", "It may have been interrupted before any dataset finished."),
      renderAnswers(run),
    ),
  );
}

async function loadBench() {
  const body = $("bench-body");
  mount(body, skeleton(4, "Loading benchmark results"));
  const data = await withBusy($("bench-refresh"), () => api("/api/bench"));
  if (!data) {
    mount(body, emptyState("Couldn't load benchmarks", "Check the message above, then press Refresh."));
    return;
  }
  benchState.runs = data.runs || [];
  // Default to the most complete run (the full grid), not merely the newest (often a CI slice).
  benchState.selected = benchState.runs.reduce(
    (best, r, i, all) => ((r.rows || []).length > (all[best].rows || []).length ? i : best),
    0,
  );
  const select = $("bench-run");
  mount(
    select,
    benchState.runs.map((r, i) =>
      h("option", { value: String(i), selected: i === benchState.selected }, `${r.name} · ${fmtDate(r.created_at)}`),
    ),
  );
  select.hidden = benchState.runs.length < 2;
  renderBench();
}

// ════════════════════════════════════════════════════════════════════
// 3. Theme, tabs, health, startup
// ════════════════════════════════════════════════════════════════════

function applyThemeLabel() {
  const dark = document.documentElement.classList.contains("dark");
  $("theme-toggle").setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
}

function toggleTheme() {
  const dark = !document.documentElement.classList.contains("dark");
  document.documentElement.classList.toggle("dark", dark);
  localStorage.setItem("ragline-theme", dark ? "dark" : "light");
  applyThemeLabel();
}

// Data-backed tabs load lazily on first visit; Refresh buttons reload them.
const TAB_LOADERS = { overview: loadOverview, documents: loadDocuments, bench: loadBench };
const loadedTabs = new Set();

function showTab(name) {
  if (!document.getElementById(`tab-${name}`)) name = "overview";
  for (const btn of document.querySelectorAll(".nav-tab")) {
    const on = btn.dataset.tab === name;
    btn.setAttribute("aria-selected", String(on));
    btn.tabIndex = on ? 0 : -1;
  }
  for (const panel of document.querySelectorAll("[role=tabpanel]")) panel.hidden = panel.id !== `tab-${name}`;
  if (TAB_LOADERS[name] && !loadedTabs.has(name)) {
    loadedTabs.add(name);
    TAB_LOADERS[name]();
  }
}

async function checkHealth() {
  const el = $("health");
  try {
    const data = await api("/api/health");
    el.textContent = `API ${data.status} · v${data.version ?? "?"}`;
    el.className = data.status === "ok" ? "badge-success" : "badge-warning";
    el.title = `Connected to ${API_BASE || location.origin}`;
  } catch (err) {
    el.textContent = "API offline";
    el.className = "badge-danger";
    el.title = err.message;
  }
}

function initTabs() {
  const tabs = [...document.querySelectorAll(".nav-tab")];
  for (const btn of tabs) {
    btn.addEventListener("click", () => {
      location.hash = btn.dataset.tab;
    });
    // Arrow keys move between tabs (WAI-ARIA tabs pattern).
    btn.addEventListener("keydown", (ev) => {
      const i = tabs.indexOf(btn);
      const next =
        ev.key === "ArrowRight"
          ? tabs[(i + 1) % tabs.length]
          : ev.key === "ArrowLeft"
            ? tabs[(i - 1 + tabs.length) % tabs.length]
            : null;
      if (next) {
        next.focus();
        location.hash = next.dataset.tab;
      }
    });
  }
  // The URL hash (#lab, #answer, …) selects the tab, so reloads and links keep your place.
  window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));
}

function init() {
  $("error-close").addEventListener("click", clearError);
  $("theme-toggle").addEventListener("click", toggleTheme);
  applyThemeLabel();
  $("api-docs").href = `${API_BASE}/docs`;
  $("ov-refresh").addEventListener("click", loadOverview);
  $("bench-refresh").addEventListener("click", loadBench);
  $("bench-run").addEventListener("change", (ev) => {
    benchState.selected = Number(ev.target.value);
    renderBench();
  });
  initTabs();
  initDocuments();
  initLab();
  initAnswer();
  showTab(location.hash.slice(1) || "overview");
  checkHealth();
}

init();
