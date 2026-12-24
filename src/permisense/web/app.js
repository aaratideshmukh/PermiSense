"use strict";
const $ = (id) => document.getElementById(id);

// Build an element. Text is always added as text, never as HTML, because parts of it come from uploaded apps.
function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "width") n.style.width = v; else n.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) n.append(k instanceof Node ? k : String(k));
  return n;
}
const pct = (p) => (p === null || p === undefined ? "–" : `${Math.round(p * 100)}%`);
const NAMES = { malware: "malware", benign: "benign", unknown: "can't tell" };
const name = (label) => NAMES[label] || label;
const badge = (label, text = name(label)) => el("span", { class: `badge ${label}` }, text);

async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
  return body;
}

async function refreshStatus() {
  const h = await api("/api/health");
  const claude = { off: "Claude is off", failed: "Claude is not working", "not checked": `Claude: ${h.model} (not checked yet)` };
  $("status").textContent = `${h.library_size.toLocaleString("en")} known apps · ${claude[h.llm_status] || `Claude: ${h.model}`}`;
  $("hint").textContent = h.llm_note ? `${h.llm_note}. The model's verdict does not need Claude.` : "";
  $("apk").disabled = !h.apk_upload;
  $("apkHint").textContent = h.apk_upload ? "" : 'To read APKs, install the extra once: pip install -e ".[apk]"';
}

// Choosing one kind of app clears the other two, so it is always clear what will be analysed.
const inputs = [$("sample"), $("features"), $("apk")];
function only(chosen) {
  for (const other of inputs) if (other !== chosen) other.value = "";
}
for (const node of inputs) node.addEventListener(node === $("features") ? "input" : "change", () => { if (node.value) only(node); });

let samples = [];
function pick(label) {
  const pool = samples.filter((s) => s.label === label);
  if (!pool.length) return;
  $("sample").value = pool[Math.floor(Math.random() * pool.length)].id;
  only($("sample"));
}
$("randMal").onclick = () => pick("malware");
$("randBen").onclick = () => pick("benign");

function send(mode) {
  const file = $("apk").files[0];
  const typed = $("features").value.split(/[\s,]+/).filter(Boolean);
  if (file) {
    const form = new FormData();
    form.append("file", file);
    form.append("mode", mode);
    return api("/api/analyze/apk", { method: "POST", body: form });
  }
  if (!typed.length && !$("sample").value) throw new Error("Choose a test app, type features or upload an APK.");
  const body = typed.length ? { features: typed, mode } : { sample_id: $("sample").value, mode };
  return api("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

const showError = (e) => $("out").replaceChildren(el("div", { class: "panel" }, el("p", { class: "error" }, e.message)));

$("go").onclick = async () => {
  $("go").disabled = true;
  $("go").textContent = "Analysing…";
  try {
    render(await send($("mode").value));
    loadRecent();
    refreshStatus();
  } catch (e) {
    showError(e);
  } finally {
    $("go").disabled = false;
    $("go").textContent = "Analyse";
  }
};

function verdictPanel(r) {
  // Reports saved by version 1.0 have no list of reasons.
  const reasons = r.review_reasons || (r.needs_review
    ? [r.models_disagree ? "Claude and the model disagree." : "The score is too close to call."] : []);
  const by = r.decided_by === "claude" ? "Claude" : "the tested model";
  return el("div", { class: "panel" },
    el("div", { class: "verdict" },
      el("span", { class: `big ${r.verdict}` }, name(r.verdict)),
      r.malware_probability === null ? null : el("div", {},
        el("div", { class: "muted" }, `Malware score ${pct(r.malware_probability)} · decided by ${by}`),
        el("div", { class: "bar" }, el("div", { class: r.verdict, width: pct(r.malware_probability) }))),
      reasons.length ? el("span", { class: "badge review" }, "A person should check this") : null,
      r.true_label ? badge(r.true_label, `True answer: ${name(r.true_label)}`) : null),
    reasons.length ? el("div", { class: "reasons" }, el("b", {}, "Why a person should check"),
      el("ul", {}, reasons.map((x) => el("li", {}, x)))) : null,
    (r.notes || []).map((x) => el("p", { class: "muted" }, x)),
    el("p", { class: "muted" }, r.sample_id || r.package || r.sha256 || "typed features",
      r.analysis_id ? ` · analysis #${r.analysis_id}` : ""));
}

function claudePanel(r) {
  const panel = el("div", { class: "panel" }, el("h2", {}, r.decided_by === "claude" ? "Claude's verdict" : "Claude's second opinion"));
  const v = r.llm && r.llm.ok ? r.llm.verdict : null;
  if (!v) {
    panel.append(el("p", { class: "muted" }, (r.llm && r.llm.error) || "Claude was not asked."));
    return panel;
  }
  const madeUp = r.llm.unsupported || [];
  const clue = (x) => (typeof x === "string" ? el("li", {}, x)
    : el("li", {}, el("span", { class: "feat" }, x.feature), `: ${x.why}`,
      madeUp.includes(x.feature) ? el("b", {}, " (wrong: this app does not have it)")
        : x.points_to === "benign" ? " (speaks for a normal app)" : ""));
  const list = (title, items) => (items.length ? [el("b", {}, title), el("ul", {}, items)] : []);
  panel.append(
    el("p", {}, badge(v.verdict), ` ${pct(v.malware_probability)} chance of malware, in Claude's own estimate`),
    el("p", {}, v.summary),
    ...list("What points where", v.key_indicators.map(clue)),
    ...list("Innocent explanations", v.benign_explanations.map((x) => el("li", {}, x))),
    el("p", {}, el("b", {}, "Next step: "), v.recommended_action),
    el("p", { class: "muted" }, `Threat type: ${v.threat_type} · risk: ${v.risk_level} · ${r.llm.model} · ${r.llm.mode}`));
  return panel;
}

function neighborsPanel(r) {
  return el("div", { class: "panel" }, el("h2", {}, "Most similar known apps"),
    r.neighbors.length ? el("table", {},
      el("tr", {}, el("th", {}, "App"), el("th", {}, "Known to be"), el("th", { class: "num" }, "Similarity")),
      r.neighbors.map((n) => el("tr", {}, el("td", { class: "feat" }, n.id), el("td", {}, badge(n.label_name)),
        el("td", { class: "num" }, pct(n.similarity)))))
      : el("p", { class: "muted" }, "No known app has anything in common with this one."));
}

function featuresPanel(r) {
  const lean = (f) => (f.in_malware === undefined ? 0 : f.in_malware - f.in_normal_apps);
  const rows = [...r.features].sort((a, b) => lean(b) - lean(a));   // the most malware-like features first
  return el("div", { class: "panel" }, el("h2", {}, `Features found (${rows.length})`),
    rows.length ? el("table", {},
      el("tr", {}, el("th", {}, "Feature"), el("th", { class: "num" }, "In normal apps"), el("th", { class: "num" }, "In malware")),
      rows.map((f) => el("tr", {},
        el("td", {}, el("span", { class: "feat" }, f.name), f.system_only ? el("span", { class: "tag" }, "system-level") : null,
          el("div", { class: "muted" }, f.note || f.category), f.found_as ? el("div", { class: "muted" }, `Here: ${f.found_as}`) : null),
        el("td", { class: "num" }, pct(f.in_normal_apps)), el("td", { class: "num" }, pct(f.in_malware)))))
      : el("p", { class: "muted" }, "None of the 215 features the model knows were found."));
}

function render(r) {
  $("out").replaceChildren(verdictPanel(r),
    el("div", { class: "grid2" }, el("div", {}, claudePanel(r), neighborsPanel(r)), el("div", {}, featuresPanel(r))));
}

async function loadRecent() {
  const items = await api("/api/analyses?limit=8").catch(() => []);
  $("recent").replaceChildren(...(items.length ? items.map((a) => {
    const what = a.sample_id || (a.sha256 ? `APK ${a.sha256.slice(0, 12)}` : "typed features");
    const open = el("button", { class: "link" }, `#${a.id} ${name(a.verdict)}${a.malware_probability === null ? "" : ` (${pct(a.malware_probability)})`} · ${what}`);
    open.onclick = () => api(`/api/analyses/${a.id}`).then(render).catch(showError);
    return el("li", {}, open);
  }) : [el("li", { class: "muted" }, "None yet.")]));
}

(async function start() {
  try {
    await refreshStatus();
    samples = await api("/api/samples?split=test&limit=200&seed=7");
    $("sample").replaceChildren(el("option", { value: "" }, "(none)"),
      ...samples.map((s) => el("option", { value: s.id }, `${s.id} (${name(s.label)}, ${s.n_features} features)`)));
    await loadRecent();
  } catch (e) {
    $("status").textContent = `The server does not answer: ${e.message}`;
  }
})();
