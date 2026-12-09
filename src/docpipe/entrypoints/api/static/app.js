"use strict";
// The browser UI of the document pipeline. It talks only to this API, and puts every piece of
// document or model text on the page as a text node (textContent), never as markup.

const HUES = {
  PERSON: 210, COMPANY: 265, GPE: 150, LOC: 120, FAC: 95, ADDRESS: 175, DATE: 35, TIME: 50,
  MONEY: 75, PERCENT: 60, QUANTITY: 190, CARDINAL: 20, ORDINAL: 5, NORP: 300, EVENT: 330,
  PRODUCT: 240, WORK_OF_ART: 285, LAW: 315, LANGUAGE: 165, UNKNOWN: 0,
};
const ACTIVE = new Set(["pending", "extracting", "classifying"]);
const state = { id: null, status: null, text: "", tokens: [], label: "", tokenStatus: "", view: "text", selected: null };
const $ = (id) => document.getElementById(id);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "hue") node.style.setProperty("--hue", value);
    else if (key.startsWith("data-")) node.setAttribute(key, value);
    else node[key] = value;
  }
  node.append(...children);
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error((body.error && body.error.message) || `${response.status} ${response.statusText}`);
  }
  return body;
}

const hue = (label) => (label in HUES ? HUES[label] : 0);
const seconds = (value) => (value == null ? "–" : `${value.toFixed(1)} s`);
const pill = (value) => el("span", { class: `pill ${value}`, textContent: value });

async function refreshHealth() {
  const node = $("health");
  try {
    await api("/health");
    node.textContent = "API and database ok";
    node.className = "pill ok";
  } catch (error) {
    node.textContent = "API unreachable";
    node.className = "pill down";
  }
}

async function refreshDocuments() {
  let page;
  try {
    page = await api("/documents?limit=200");
  } catch (error) {
    return;
  }
  $("doc-count").textContent = `(${page.total})`;
  const items = page.items.map((doc) => {
    const total = doc.total_tokens;
    const share = total ? (100 * doc.processed_count) / total : doc.status === "completed" ? 100 : 0;
    const fill = el("div");
    fill.style.width = `${share}%`;
    const item = el(
      "li", { class: doc.document_id === state.id ? "on" : "" },
      el("div", { class: "name", textContent: doc.document_id }),
      el("div", { class: "meta" },
        el("span", { textContent: `${doc.processed_count}/${total == null ? "?" : total} tokens · run ${doc.run_number}` }),
        pill(doc.status)),
      el("div", { class: "mini" }, fill),
    );
    item.addEventListener("click", () => select(doc.document_id));
    return item;
  });
  $("doc-list").replaceChildren(...items);
}

async function allTokens(id) {
  const tokens = [];
  for (;;) {
    const page = await api(`/documents/${encodeURIComponent(id)}/tokens?limit=500&offset=${tokens.length}`);
    tokens.push(...page.items);
    if (tokens.length >= page.total || page.items.length === 0) return tokens;
  }
}

async function select(id) {
  state.id = id;
  state.label = "";
  state.selected = null;
  $("detail").hidden = true;
  $("empty").hidden = true;
  $("doc").hidden = false;
  $("doc-title").textContent = id;
  state.text = (await api(`/documents/${encodeURIComponent(id)}/text`)).text;
  await refreshDocument();
  refreshDocuments();
}

async function refreshDocument() {
  if (!state.id) return;
  const id = state.id;
  const [status, tokens] = await Promise.all([api(`/documents/${encodeURIComponent(id)}/status`), allTokens(id)]);
  if (id !== state.id) return;
  const changed = JSON.stringify([status, tokens.map((t) => [t.id, t.status, t.classification])]) !== state.signature;
  if (!changed) return;
  state.signature = JSON.stringify([status, tokens.map((t) => [t.id, t.status, t.classification])]);
  state.status = status;
  state.tokens = tokens;
  renderStatus();
  renderChips();
  renderView();
}

function fact(name, value) {
  return el("span", {}, `${name} `, el("b", { textContent: String(value) }));
}

function renderStatus() {
  const s = state.status;
  const node = $("doc-status");
  node.textContent = s.status;
  node.className = `pill ${s.status}`;
  const total = s.total_tokens;
  $("bar-fill").style.width = `${total ? (100 * s.processed_count) / total : s.status === "completed" ? 100 : 0}%`;
  const stage = (name, value) =>
    fact(name, value ? `${value.status}, ${seconds(value.duration_seconds)}, attempt ${value.attempts}` : "not started");
  $("doc-facts").replaceChildren(
    fact("progress", `${s.processed_count}/${total == null ? "?" : total}`),
    fact("failed", s.failed_count),
    fact("run", s.run_number),
    fact("size", `${s.size_bytes} bytes`),
    stage("extraction", s.extraction),
    stage("classification", s.classification),
  );
}

function renderChips() {
  const counts = new Map();
  for (const token of state.tokens) {
    const label = token.classification || "(pending)";
    counts.set(label, (counts.get(label) || 0) + 1);
  }
  const chip = (label, text, extra) => {
    const node = el("button", { type: "button", class: `chip ${extra} ${state.label === label ? "on" : ""}`, hue: hue(label), textContent: text });
    node.addEventListener("click", () => {
      state.label = label;
      renderChips();
      renderView();
    });
    return node;
  };
  const sorted = [...counts.entries()].filter(([label]) => label !== "(pending)").sort((a, b) => b[1] - a[1]);
  $("chips").replaceChildren(
    chip("", `all ${state.tokens.length}`, "all"),
    ...sorted.map(([label, count]) => chip(label, `${label} ${count}`, "")),
  );
}

// A candidate the classifier rejected is shown only when its own filter is chosen.
const matches = (token) =>
  (state.label ? token.classification === state.label : token.classification !== "NOT_ENTITY") &&
  (!state.tokenStatus || token.status === state.tokenStatus);

function renderView() {
  const query = new URLSearchParams();
  if (state.label) query.set("classification", state.label);
  if (state.tokenStatus) query.set("status", state.tokenStatus);
  const suffix = query.toString() ? `?${query}` : "";
  $("request").textContent = `GET /documents/${state.id}/tokens${suffix}`;
  $("text-view").hidden = state.view !== "text";
  $("table-view").hidden = state.view !== "table";
  if (state.view === "text") renderText();
  else renderTable(suffix);
}

function renderText() {
  const parts = [];
  let cursor = 0;
  const ordered = [...state.tokens].sort((a, b) => a.char_start - b.char_start || b.char_end - a.char_end);
  for (const token of ordered) {
    if (token.char_start < cursor) continue; // a span inside one already drawn
    parts.push(state.text.slice(cursor, token.char_start));
    const label = token.classification || token.nlp_entity_type;
    const classes = [
      matches(token) ? "" : "dim",
      token.status === "needs_review" ? "review" : "",
      state.selected === token.id ? "sel" : "",
    ].join(" ");
    const mark = el("mark", { class: classes, hue: hue(label), "data-label": label, title: `${label} · ${token.status}` },
      state.text.slice(token.char_start, token.char_end));
    mark.addEventListener("click", () => showToken(token));
    parts.push(mark);
    cursor = token.char_end;
  }
  parts.push(state.text.slice(cursor));
  const view = $("text-view");
  const scroll = view.scrollTop;
  view.replaceChildren(...parts);
  view.scrollTop = scroll;
}

let tableRequest = 0;

async function renderTable(suffix) {
  const mine = ++tableRequest;
  const join = suffix ? "&" : "?";
  const page = await api(`/documents/${encodeURIComponent(state.id)}/tokens${suffix}${join}limit=500`);
  if (mine !== tableRequest) return; // a newer filter was chosen while this one loaded
  const rows = page.items.map((token) => {
    const label = token.classification || "–";
    const row = el("tr", {},
      el("td", { textContent: token.text }),
      el("td", {}, el("span", { class: "swatch", hue: hue(label), textContent: label })),
      el("td", { textContent: token.confidence == null ? "–" : token.confidence.toFixed(2) }),
      el("td", { textContent: token.nlp_entity_type }),
      el("td", { textContent: token.nlp_confidence }),
      el("td", { textContent: String(token.tier) }),
      el("td", {}, pill(token.status)),
      el("td", { textContent: String(token.page_number) }),
    );
    row.addEventListener("click", () => showToken(token));
    return row;
  });
  $("rows").replaceChildren(...rows);
  $("request").textContent = `GET /documents/${state.id}/tokens${suffix}  →  ${page.total} tokens`;
}

async function showToken(token) {
  state.selected = token.id;
  if (state.view === "text") renderText();
  $("detail").hidden = false;
  $("tok-text").textContent = token.text;
  const facts = [
    ["classification", token.classification || "–"],
    ["confidence", token.confidence == null ? "–" : token.confidence.toFixed(2)],
    ["status", token.status],
    ["NLP type", token.nlp_entity_type],
    ["NLP band", token.nlp_confidence],
    ["tier", token.tier],
    ["position", `chars ${token.char_start}–${token.char_end}, page ${token.page_number}, sentence ${token.sentence_number}`],
    ["classified at", token.classified_at || "–"],
  ];
  $("tok-facts").replaceChildren(...facts.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: String(v) })]));
  $("tok-reason").textContent = token.reasoning || "";
  $("trace").replaceChildren(el("p", { class: "muted", textContent: "loading…" }));
  try {
    const trace = await api(`/tokens/${token.id}/trace`);
    if (state.selected !== token.id) return;
    $("trace").replaceChildren(...(trace.calls.length ? trace.calls.map(renderCall) : [
      el("p", { class: "muted", textContent: "No LLM call: the NLP stage was certain (band high), so this token skipped the LLM." }),
    ]));
  } catch (error) {
    $("trace").replaceChildren(el("p", { class: "error", textContent: error.message }));
  }
}

function renderCall(call) {
  const block = (title, value) =>
    el("details", {}, el("summary", { textContent: title }), el("pre", { textContent: JSON.stringify(value, null, 2) }));
  return el("div", { class: "call" },
    el("div", { class: "row spread" },
      el("b", { textContent: `tier ${call.tier} · ${call.model}` }), pill(call.outcome)),
    el("div", { class: "muted", textContent:
      `${call.provider} · prompt ${call.prompt_name} v${call.prompt_version} · ${call.latency_ms} ms · ` +
      `${call.input_tokens} in / ${call.output_tokens} out` }),
    call.error ? el("p", { class: "error", textContent: call.error }) : "",
    block("request sent", call.request),
    block("response received", call.response),
  );
}

async function submit(id, text, force) {
  await api("/process", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ document_id: id, text, force }),
  });
  state.signature = null;
  await select(id);
}

function wire() {
  $("new-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const error = $("new-error");
    error.hidden = true;
    try {
      await submit($("new-id").value.trim(), $("new-text").value, $("new-force").checked);
    } catch (problem) {
      error.textContent = problem.message;
      error.hidden = false;
    }
  });
  $("new-file").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    $("new-text").value = await file.text();
    if (!$("new-id").value) $("new-id").value = file.name.replace(/\.[^.]*$/, "").replace(/[^A-Za-z0-9._-]/g, "-");
  });
  $("rerun").addEventListener("click", () => submit(state.id, state.text, true));
  $("close").addEventListener("click", () => {
    $("detail").hidden = true;
    state.selected = null;
    if (state.view === "text") renderText();
  });
  $("status-filter").addEventListener("change", (event) => {
    state.tokenStatus = event.target.value;
    renderView();
  });
  for (const view of ["text", "table"]) {
    $(`tab-${view}`).addEventListener("click", () => {
      state.view = view;
      $("tab-text").className = view === "text" ? "on" : "";
      $("tab-table").className = view === "table" ? "on" : "";
      renderView();
    });
  }
}

wire();
refreshHealth();
refreshDocuments();
setInterval(refreshHealth, 10000);
setInterval(refreshDocuments, 2000);
setInterval(() => {
  if (state.status && ACTIVE.has(state.status.status)) refreshDocument().catch(() => {});
}, 1500);
