// NexGen web app: library, upload, chat with live agent steps, and a reader that shows the cited paragraphs.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const state = { papers: [], paper: null, full: null, busy: false, health: null };
const SUGGESTIONS = ["What is the main contribution?", "Which datasets do they use?", "What baselines do they compare against?",
  "Which evaluation metrics are reported?", "Do they release their code?"];

// ---------------------------------------------------------------- API
async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  const pw = localStorage.getItem("nexgen-password");
  if (pw) headers["X-App-Password"] = pw;
  const r = await fetch(path, { ...opts, headers });
  if (r.status === 401) { await askPassword(); return api(path, opts); }
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch {}
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return r;
}

function askPassword() {
  return new Promise((resolve) => {
    const d = $("password-dialog");
    $("password-form").onsubmit = () => { localStorage.setItem("nexgen-password", $("password-input").value); d.close(); resolve(); };
    d.showModal();
  });
}

// ---------------------------------------------------------------- health
async function pollHealth() {
  try {
    const h = await (await fetch("/api/health")).json();
    state.health = h;
    const dot = $("status-dot"), text = $("status-text");
    dot.className = "status-dot " + (h.status === "ok" ? "ok" : h.status === "loading" ? "loading" : "error");
    text.textContent = h.status === "ok" ? `Ready · ${h.papers} papers` : h.status === "loading" ? "Loading the models…" : "Server error: " + (h.error[0] || "");
    if (h.status === "ok" && h.papers) $("paper-count").textContent = ` (${h.papers} papers)`;
    if (h.status === "loading") return setTimeout(pollHealth, 3000);
    if (h.status === "ok" && !state.papers.length) {
      await loadLibrary();
      const last = localStorage.getItem("nexgen-last");
      if (last && !state.paper) selectPaper(last);
    }
  } catch {
    $("status-text").textContent = "Cannot reach the server";
    setTimeout(pollHealth, 5000);
  }
}

// ---------------------------------------------------------------- library
let searchTimer;
async function loadLibrary(q = "") {
  try {
    state.papers = await (await api(`/api/papers?limit=${q ? 40 : 200}&q=${encodeURIComponent(q)}`)).json();
    renderLibrary(q);
  } catch (e) { toast(e.message, 4000); }
}

function renderLibrary(q) {
  const lib = $("library");
  const up = state.papers.filter((p) => p.source === "uploaded");
  const rest = state.papers.filter((p) => p.source !== "uploaded");
  const item = (p) => `<button class="paper-item ${state.paper?.paper_id === p.paper_id ? "active" : ""}" data-id="${esc(p.paper_id)}">
      <div class="t">${esc(p.title)}</div>
      <div class="m">${p.source === "uploaded" ? '<span class="badge">PDF</span>' : ""}${esc(p.source)} · ${p.paragraphs} paragraphs</div></button>`;
  lib.innerHTML = (up.length ? `<div class="lib-group">Your uploads</div>${up.map(item).join("")}` : "") +
    `<div class="lib-group">${q ? "Best matches" : "QASPER papers"}</div>` +
    (rest.length ? rest.map(item).join("") : '<div class="muted small" style="padding:8px">No paper matches.</div>');
  lib.querySelectorAll(".paper-item").forEach((b) => b.onclick = () => selectPaper(b.dataset.id));
}

$("search").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadLibrary(e.target.value.trim()), 250);
});

// ---------------------------------------------------------------- choosing a paper
async function selectPaper(id) {
  const slow = setTimeout(() => toast('<span class="spinner"></span>Opening the paper…', 0), 300);
  try {
    const full = await (await api(`/api/papers/${encodeURIComponent(id)}`)).json();
    clearTimeout(slow); $("toast").classList.remove("show");
    state.paper = full; state.full = full;
    localStorage.setItem("nexgen-last", id);
    $("paper-head").innerHTML = `<div class="t">${esc(full.title)}</div><div class="m">${esc(full.source)} · ${full.paragraphs.length} paragraphs</div>`;
    $("toggle-reader").disabled = false;
    $("question").disabled = false; $("question").placeholder = "Ask anything about this paper…";
    $("send").disabled = false;
    $("welcome").style.display = "none";
    renderLibrary($("search").value.trim());
    renderReader();
    renderHistory();
    $("app").classList.remove("side-open");
    $("question").focus();
  } catch (e) { clearTimeout(slow); toast(e.message, 4000); }
}

// ---------------------------------------------------------------- reader
function renderReader(cited = []) {
  const p = state.full;
  if (!p) return;
  $("reader-source").textContent = p.source;
  $("reader-title").textContent = p.title;
  $("reader-tools").innerHTML = p.has_pdf ? `<a href="/api/papers/${encodeURIComponent(p.paper_id)}/pdf" target="_blank" rel="noopener">Open the original PDF ↗</a>` :
    `<span class="muted">Parsed text of the paper · cited paragraphs are highlighted</span>`;
  let html = p.abstract ? `<h3>Abstract</h3><p class="para">${esc(p.abstract)}</p>` : "";
  let section = null;
  for (const para of p.paragraphs) {
    if (para.section !== section) { section = para.section; html += `<h3>${esc(section)}</h3>`; }
    const n = cited.indexOf(para.para_id);
    html += `<p class="para ${n >= 0 ? "cited" : ""}" id="para-${esc(para.para_id)}">${n >= 0 ? `<span class="n">[${n + 1}]</span>` : ""}${esc(para.text)}</p>`;
  }
  $("reader-body").innerHTML = html;
}

function openReader(paraId, cited) {
  if (cited) renderReader(cited);
  $("app").classList.add("reading");
  if (!paraId) return;
  const el = document.getElementById("para-" + paraId);
  if (!el) return;
  setTimeout(() => {
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.add("flash");
    setTimeout(() => el.classList.remove("flash"), 900);
  }, 260);
}

$("toggle-reader").onclick = () => $("app").classList.toggle("reading");
$("close-reader").onclick = () => $("app").classList.remove("reading");

// ---------------------------------------------------------------- chat history (kept in this browser)
const historyKey = () => "nexgen-chat-" + state.paper.paper_id;
const loadHistory = () => JSON.parse(localStorage.getItem(historyKey()) || "[]");
const saveHistory = (h) => localStorage.setItem(historyKey(), JSON.stringify(h.slice(-30)));

function renderHistory() {
  const box = $("messages");
  box.innerHTML = "";
  const h = loadHistory();
  for (const turn of h) {
    box.appendChild(questionEl(turn.q));
    box.appendChild(answerEl(turn.r));
  }
  renderSuggestions(h.length === 0);
  scrollChat();
}

function renderSuggestions(show) {
  $("suggestions").innerHTML = show ? SUGGESTIONS.map((s) => `<button type="button" class="suggestion">${esc(s)}</button>`).join("") : "";
  $("suggestions").querySelectorAll(".suggestion").forEach((b) => b.onclick = () => { $("question").value = b.textContent; ask(); });
}

const scrollChat = () => { const c = $("chat"); c.scrollTop = c.scrollHeight; };

function questionEl(q) {
  const d = document.createElement("div");
  d.className = "msg-q"; d.textContent = q;
  return d;
}

// The agent's trace lines, in plain words.
function stepText(s) {
  const m = (re) => s.match(re);
  let x;
  if ((x = m(/^retrieve: (.*)$/))) return `Searched the paper for “${x[1]}”`;
  if ((x = m(/^rerank: top score ([-\d.]+), (\d+) paragraphs \((\d+) new\)/))) return `Ranked the best paragraphs (${x[3]} new, ${x[2]} in view)`;
  if ((x = m(/^read: answer (.*)$/))) return "Found the answer in the paragraphs";
  if (s.startsWith("read: not found")) return "Not there yet, so it rewrote the search";
  if (s.startsWith("read paper: answer")) return "Read the whole paper and found the answer";
  if ((x = m(/^read paper: not found in (\d+) paragraphs/))) return `Read the whole paper (${x[1]} paragraphs): it does not say`;
  if ((x = m(/^judge: LLM says (\w+)/))) return x[1] === "True" ? "Judged the paragraphs sufficient" : "Judged the paragraphs insufficient";
  if (s === "rewrite") return "Rewrote the search query";
  if (s.startsWith("verify: supported=True")) return "Checked the answer against the cited text: supported";
  if (s.startsWith("verify: supported=False")) return "Checked the answer against the cited text: not confirmed";
  if (s === "abstain" || s.includes("declined")) return "The paper does not answer the question";
  if (s.startsWith("classify")) return "Read the question";
  if (s.startsWith("rescue")) return "Took a second look at the paragraphs";
  return s;
}

function highlight(text, answer) {
  let safe = esc(text);
  const parts = [...new Set(String(answer).split(/,| and /).map((a) => a.trim()).filter((a) => a.length > 2 && !/^(yes|no)$/i.test(a)))];
  for (const part of parts) {
    const re = new RegExp(esc(part).replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");
    safe = safe.replace(re, (m) => `<mark>${m}</mark>`);
  }
  return safe;
}

function answerEl(r, live = false) {
  const d = document.createElement("div");
  d.className = "msg-a";
  if (live) {
    d.innerHTML = `<div class="thinking"><span class="spinner"></span><span class="now">Reading the paper…</span></div>
      <details class="steps" open><summary>Steps</summary><ol></ol></details>`;
    return d;
  }
  if (r.error) { d.innerHTML = `<div class="error-box">${esc(r.error)}</div>`; return d; }
  const ids = r.evidence.map((e) => e.para_id);
  const cites = ids.map((id, i) => `<button class="cite" data-id="${esc(id)}" title="Show paragraph ${i + 1}">${i + 1}</button>`).join("");
  const status = r.abstained ? `<span class="pill none">○ Not stated in this paper</span>`
    : r.supported === true ? `<span class="pill ok">✓ Supported by the cited text</span>`
    : r.supported === false ? `<span class="pill warn">! Checker could not confirm it; read the evidence</span>` : "";
  const meta = `<span class="pill meta">${r.seconds ?? "–"} s${r.retries ? ` · ${r.retries} new search${r.retries > 1 ? "es" : ""}` : ""}</span>`;
  d.innerHTML = `<div class="answer ${r.abstained ? "abstained" : ""}">${r.abstained ? "The paper does not answer this. I searched it and then read it in full." : esc(r.answer)} ${cites}</div>
    <div class="pills">${status}${meta}</div>
    ${r.evidence.length ? `<div class="evidence">${r.evidence.map((e, i) => `<button class="ev" data-id="${esc(e.para_id)}">
       <div class="h"><span class="cite">${i + 1}</span>${esc(e.section || "")}</div>${highlight(e.text.length > 420 ? e.text.slice(0, 420) + "…" : e.text, r.answer)}</button>`).join("")}</div>` : ""}
    <details class="steps"><summary>How it got here · ${r.trace.length} steps</summary><ol>${r.trace.map((s, i) =>
      `<li class="${i === r.trace.length - 1 ? "last" : ""}" title="${esc(s)}">${esc(stepText(s))}</li>`).join("")}</ol></details>`;
  d.querySelectorAll("[data-id]").forEach((b) => b.onclick = () => openReader(b.dataset.id, ids));
  return d;
}

// ---------------------------------------------------------------- asking
async function ask() {
  const q = $("question").value.trim();
  if (!q || state.busy || !state.paper) return;
  state.busy = true; $("send").disabled = true;
  $("question").value = ""; autosize();
  renderSuggestions(false);
  const box = $("messages");
  box.appendChild(questionEl(q));
  const live = answerEl(null, true);
  box.appendChild(live);
  scrollChat();
  let result = null;
  try {
    const r = await api("/api/ask/stream", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paper_id: state.paper.paper_id, question: q }) });
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = (chunk.match(/^event: (.*)$/m) || [])[1], data = JSON.parse((chunk.match(/^data: (.*)$/m) || [])[1] || "null");
        if (ev === "step") {
          live.querySelector(".now").textContent = stepText(data) + "…";
          live.querySelector("ol").insertAdjacentHTML("beforeend", `<li>${esc(stepText(data))}</li>`);
          scrollChat();
        } else if (ev === "answer") result = data;
        else if (ev === "error") throw new Error(data);
      }
    }
    if (!result) throw new Error("The answer did not arrive. Try again.");
  } catch (e) {
    result = { error: e.message };
  }
  live.replaceWith(answerEl(result));
  if (!result.error) {
    const h = loadHistory(); h.push({ q, r: result }); saveHistory(h);
    if (result.evidence.length) renderReader(result.evidence.map((e) => e.para_id));
  }
  scrollChat();
  state.busy = false; $("send").disabled = false; $("question").focus();
}

$("composer").onsubmit = (e) => { e.preventDefault(); ask(); };
$("question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); } });
function autosize() { const t = $("question"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, 180) + "px"; }
$("question").addEventListener("input", autosize);

// ---------------------------------------------------------------- upload
async function upload(file) {
  if (!file) return;
  if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") return toast("Please choose a PDF file.", 3500);
  toast(`<span class="spinner"></span>Reading “${esc(file.name)}” and indexing its paragraphs…`, 0);
  try {
    const fd = new FormData(); fd.append("file", file);
    const p = await (await api("/api/upload", { method: "POST", body: fd })).json();
    toast(`Added “${esc(p.title)}” · ${p.paragraphs} paragraphs`, 3500);
    $("search").value = "";
    await loadLibrary();
    selectPaper(p.paper_id);
  } catch (e) { toast("Upload failed: " + esc(e.message), 5000); }
}

$("upload-btn").onclick = $("dz-browse").onclick = () => $("file-input").click();
$("file-input").onchange = (e) => { upload(e.target.files[0]); e.target.value = ""; };
let dragDepth = 0;
window.addEventListener("dragenter", (e) => { if ([...e.dataTransfer.types].includes("Files")) { dragDepth++; $("drop-overlay").classList.add("show"); } });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("drop-overlay").classList.remove("show"); } });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => { e.preventDefault(); dragDepth = 0; $("drop-overlay").classList.remove("show"); upload(e.dataTransfer.files[0]); });

// ---------------------------------------------------------------- small things
let toastTimer;
function toast(html, ms) {
  const t = $("toast"); t.innerHTML = html; t.classList.add("show");
  clearTimeout(toastTimer);
  if (ms) toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}
$("open-sidebar").onclick = () => $("app").classList.add("side-open");
$("close-sidebar").onclick = () => $("app").classList.remove("side-open");

pollHealth();
