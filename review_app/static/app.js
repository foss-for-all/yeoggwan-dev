"use strict";

const SPEEDS = [0.75, 1, 1.25, 1.5, 1.75, 2];
const $ = (sel) => document.querySelector(sel);

const store = {
  get(key, fallback) {
    try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); }
    catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* ignore */ }
  },
};

const state = {
  speakers: [],
  speaker: null,
  clips: [],
  cards: new Map(), // clip_id -> card element
  active: null,     // clip_id
  rate: store.get("rate", 1),
  tab: "review",
  glossary: null,
};

function toast(msg, isError = false) {
  const el = $("#toast");
  el.textContent = msg;
  el.className = "show" + (isError ? " error" : "");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.className = ""; }, isError ? 4000 : 1500);
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

const enc = encodeURIComponent;

/* ---------- speed ---------- */

function renderSpeeds() {
  const box = $("#speeds");
  box.replaceChildren(...SPEEDS.map((s) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `${s}×`;
    b.className = s === state.rate ? "on" : "";
    b.addEventListener("click", () => setRate(s));
    return b;
  }));
}

function setRate(rate) {
  state.rate = rate;
  store.set("rate", rate);
  renderSpeeds();
  for (const card of state.cards.values()) applyRate(card.querySelector("audio"));
}

function applyRate(audio) {
  audio.defaultPlaybackRate = state.rate;
  audio.playbackRate = state.rate;
  audio.preservesPitch = true;
}

function stepRate(dir) {
  const i = SPEEDS.indexOf(state.rate);
  const next = SPEEDS[Math.min(SPEEDS.length - 1, Math.max(0, (i < 0 ? 1 : i) + dir))];
  setRate(next);
  toast(`재생 속도 ${next}×`);
}

/* ---------- speakers ---------- */

async function loadSpeakers() {
  state.speakers = await api("/api/speakers");
  renderSpeakerOptions();
}

function renderSpeakerOptions() {
  const sel = $("#speaker");
  const current = sel.value || state.speaker;
  sel.replaceChildren(...state.speakers.map((s) => {
    const o = document.createElement("option");
    o.value = s.name;
    const mark = s.reviewed + s.excluded >= s.total && s.total ? "✓ " : "";
    o.textContent = `${mark}${s.name} (${s.language}) ${s.reviewed}/${s.total}`;
    return o;
  }));
  if (current) sel.value = current;
}

async function selectSpeaker(name) {
  if (!confirmDiscard()) { $("#speaker").value = state.speaker; return; }
  state.speaker = name;
  store.set("speaker", name);
  history.replaceState(null, "", `#${enc(name)}`);
  $("#list").replaceChildren(Object.assign(document.createElement("p"), { className: "empty", textContent: "불러오는 중…" }));
  const info = state.speakers.find((s) => s.name === name);
  $(".rule-hint").classList.toggle("en", info?.language === "en");
  state.clips = await api(`/api/speakers/${enc(name)}/clips`);
  renderList();
  updateStats();
  const first = state.clips.find((c) => !c.reviewed && !c.exclude) || state.clips[0];
  if (first && state.cards.has(first.clip_id)) activate(first.clip_id, { scroll: true });
}

/* ---------- list ---------- */

function matchesFilter(clip) {
  switch ($("#filter").value) {
    case "todo": return !clip.reviewed && !clip.exclude;
    case "done": return clip.reviewed && !clip.exclude;
    case "excluded": return clip.exclude;
    case "issues": return clip.issues.length > 0;
    default: return true;
  }
}

function renderList() {
  const list = $("#list");
  state.cards.clear();
  const visible = state.clips.filter(matchesFilter);
  if (!visible.length) {
    list.replaceChildren(Object.assign(document.createElement("p"), { className: "empty", textContent: "표시할 클립이 없습니다." }));
    return;
  }
  list.replaceChildren(...visible.map(buildCard));
  if (state.active && !state.cards.has(state.active)) state.active = null;
}

function buildCard(clip) {
  const card = $("#card-tpl").content.firstElementChild.cloneNode(true);
  card.dataset.id = clip.clip_id;
  const audio = card.querySelector("audio");
  audio.src = `/audio/${enc(state.speaker)}/${enc(clip.clip_id)}.wav`;
  applyRate(audio);
  audio.addEventListener("play", () => {
    applyRate(audio);
    for (const other of document.querySelectorAll("audio")) if (other !== audio) other.pause();
    activate(clip.clip_id);
  });

  const ta = card.querySelector("textarea");
  ta.addEventListener("input", () => { autosize(ta); updateDirty(card); });
  ta.addEventListener("focus", () => activate(clip.clip_id));
  card.addEventListener("pointerdown", () => activate(clip.clip_id));

  card.querySelector(".save").addEventListener("click", () => save(clip.clip_id, { next: true }));
  card.querySelector(".exclude").addEventListener("click", () => toggleExclude(clip.clip_id));
  card.querySelector(".revert").addEventListener("click", () => {
    ta.value = currentClip(clip.clip_id).auto_text;
    autosize(ta); updateDirty(card); ta.focus();
  });
  card.querySelector(".apply").addEventListener("click", () => {
    const c = currentClip(clip.clip_id);
    // The suggestion is based on the saved text, so it would drop unsaved edits.
    if (isDirty(card) && !confirm("직접 수정한 내용이 있습니다. 자동 수정 제안으로 덮어쓸까요?")) return;
    if (c.suggestion) { ta.value = c.suggestion; autosize(ta); updateDirty(card); ta.focus(); }
  });

  state.cards.set(clip.clip_id, card);
  fillCard(card, clip, true);
  return card;
}

function fillCard(card, clip, resetText) {
  const ta = card.querySelector("textarea");
  card.querySelector(".id").textContent = clip.clip_id;
  card.querySelector(".dur").textContent = clip.duration != null ? `${Number(clip.duration).toFixed(1)}초` : "";
  const badge = card.querySelector(".badge");
  badge.className = "badge" + (clip.exclude ? " excluded" : clip.reviewed ? " done" : "");
  badge.textContent = clip.exclude ? "제외" : clip.reviewed ? "검토 완료" : "";
  card.classList.toggle("is-excluded", clip.exclude);
  card.querySelector(".exclude").classList.toggle("on", clip.exclude);
  card.querySelector(".exclude").textContent = clip.exclude ? "제외 해제" : "제외";

  if (resetText) ta.value = clip.text;
  autosize(ta);

  const orig = card.querySelector(".orig");
  orig.hidden = clip.auto_text === clip.text;
  card.querySelector(".otext").textContent = clip.auto_text;

  const sug = card.querySelector(".suggest");
  sug.hidden = !clip.suggestion && !clip.issues.length;
  card.querySelector(".stext").textContent = clip.suggestion || "(자동 수정 없음)";
  card.querySelector(".apply").hidden = !clip.suggestion;
  card.querySelector(".issues").replaceChildren(...clip.issues.map((i) =>
    Object.assign(document.createElement("span"), { textContent: i })));
  updateDirty(card);
}

function autosize(ta) {
  ta.style.height = "auto";
  ta.style.height = `${ta.scrollHeight + 2}px`;
}

function currentClip(id) {
  return state.clips.find((c) => c.clip_id === id);
}

function isDirty(card) {
  const clip = currentClip(card.dataset.id);
  return clip && card.querySelector("textarea").value.trim() !== clip.text.trim();
}

function updateDirty(card) {
  card.querySelector(".dirty").hidden = !isDirty(card);
}

function dirtyCards() {
  return [...state.cards.values()].filter(isDirty);
}

function confirmDiscard() {
  const n = dirtyCards().length;
  return n === 0 || confirm(`저장하지 않은 수정이 ${n}개 있습니다. 버리고 이동할까요?`);
}

function updateStats() {
  const total = state.clips.length;
  const reviewed = state.clips.filter((c) => c.reviewed && !c.exclude).length;
  const excluded = state.clips.filter((c) => c.exclude).length;
  const todo = total - reviewed - excluded;
  $("#stats").textContent = `검토 ${reviewed} · 제외 ${excluded} · 남음 ${todo} / 전체 ${total}`;
  $("#bar").style.width = total ? `${((reviewed + excluded) / total) * 100}%` : "0";
  const s = state.speakers.find((x) => x.name === state.speaker);
  if (s) {
    s.reviewed = state.clips.filter((c) => c.reviewed).length;
    s.excluded = excluded;
    renderSpeakerOptions();
  }
}

/* ---------- navigation ---------- */

function activate(id, { scroll = false, focus = false } = {}) {
  if (state.active && state.cards.has(state.active)) state.cards.get(state.active).classList.remove("active");
  state.active = id;
  const card = state.cards.get(id);
  if (!card) return;
  card.classList.add("active");
  if (scroll) card.scrollIntoView({ block: "center", behavior: "smooth" });
  if (focus) {
    const ta = card.querySelector("textarea");
    ta.focus({ preventScroll: true });
    ta.setSelectionRange(ta.value.length, ta.value.length);
  }
}

function neighbor(dir) {
  const ids = [...state.cards.keys()];
  const i = ids.indexOf(state.active);
  return ids[i + dir];
}

function move(dir, { play = false } = {}) {
  const id = neighbor(dir);
  if (!id) { toast(dir > 0 ? "마지막 클립입니다." : "첫 클립입니다."); return; }
  for (const a of document.querySelectorAll("audio")) a.pause();
  activate(id, { scroll: true, focus: true });
  if (play) playActive(true);
}

function playActive(fromStart = false) {
  const card = state.cards.get(state.active);
  if (!card) return;
  const audio = card.querySelector("audio");
  if (fromStart) audio.currentTime = 0;
  if (audio.paused || fromStart) audio.play().catch(() => {});
  else audio.pause();
}

/* ---------- saving ---------- */

async function put(id, payload) {
  const updated = await api(`/api/speakers/${enc(state.speaker)}/clips/${enc(id)}`, {
    method: "PUT",
    body: JSON.stringify(payload),
  });
  const i = state.clips.findIndex((c) => c.clip_id === id);
  state.clips[i] = updated;
  const card = state.cards.get(id);
  if (card) fillCard(card, updated, true);
  updateStats();
  return updated;
}

async function save(id, { next = false } = {}) {
  const card = state.cards.get(id);
  if (!card) return;
  try {
    await put(id, { text: card.querySelector("textarea").value, reviewed: true });
    toast(`${id} 저장됨`);
    if (next) move(1, { play: $("#autoplay").checked });
  } catch (e) {
    toast(`저장 실패: ${e.message}`, true);
  }
}

async function toggleExclude(id) {
  const card = state.cards.get(id);
  const clip = currentClip(id);
  if (!card || !clip) return;
  try {
    const updated = await put(id, {
      text: card.querySelector("textarea").value,
      exclude: !clip.exclude,
      reviewed: true,
    });
    toast(updated.exclude ? `${id} 학습에서 제외` : `${id} 제외 해제`);
  } catch (e) {
    toast(`저장 실패: ${e.message}`, true);
  }
}

/* ---------- tabs: guidelines, glossary ---------- */

const TABS = ["review", "guide", "glossary"];
const loaded = {};

function showTab(tab) {
  if (!TABS.includes(tab)) tab = "review";
  state.tab = tab;
  store.set("tab", tab);
  for (const b of document.querySelectorAll(".tabs button")) {
    b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  }
  for (const t of TABS) {
    for (const el of document.querySelectorAll(`.tab-${t}`)) el.hidden = t !== tab;
  }
  if (tab !== "review") for (const a of document.querySelectorAll("audio")) a.pause();
  const load = { guide: loadGuide, glossary: loadGlossary }[tab];
  if (load && !loaded[tab]) {
    loaded[tab] = true;
    load().catch((e) => { loaded[tab] = false; toast(`불러오기 실패: ${e.message}`, true); });
  }
}

// Minimal Markdown for docs/transcription_guidelines.md: headings, lists, **bold**, `code`.
function inline(text) {
  const frag = document.createDocumentFragment();
  for (const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
    if (!part) continue;
    if (part.startsWith("**")) frag.append(Object.assign(document.createElement("strong"), { textContent: part.slice(2, -2) }));
    else if (part.startsWith("`")) frag.append(Object.assign(document.createElement("code"), { textContent: part.slice(1, -1) }));
    else frag.append(part);
  }
  return frag;
}

function renderMarkdown(md) {
  const root = document.createDocumentFragment();
  let ol = null;
  let li = null;
  let ul = null;
  for (const raw of md.split("\n")) {
    const line = raw.trimEnd();
    let m;
    if (!line.trim()) continue;
    if ((m = line.match(/^(#{1,3})\s+(.*)$/))) {
      const h = document.createElement(`h${m[1].length}`);
      h.append(inline(m[2]));
      root.append(h);
      ol = li = ul = null;
    } else if ((m = line.match(/^\d+\.\s+(.*)$/))) {
      if (!ol) { ol = document.createElement("ol"); root.append(ol); }
      li = document.createElement("li");
      li.append(inline(m[1]));
      ol.append(li);
      ul = null;
    } else if ((m = line.match(/^\s*-\s+(.*)$/)) && li) {
      if (!ul) { ul = document.createElement("ul"); li.append(ul); }
      const item = document.createElement("li");
      item.append(inline(m[1]));
      ul.append(item);
    } else if (li) {
      li.append(document.createElement("br"), inline(line.trim()));
    } else {
      const para = document.createElement("p");
      para.append(inline(line));
      root.append(para);
    }
  }
  return root;
}

async function loadGuide() {
  const { markdown } = await api("/api/guidelines");
  $("#guide").replaceChildren(markdown ? renderMarkdown(markdown)
    : Object.assign(document.createElement("p"), { className: "empty", textContent: "전사 규칙 문서를 찾지 못했습니다." }));
}

async function loadGlossary() {
  state.glossary = await api("/api/glossary");
  renderGlossary();
}

function renderGlossary() {
  const q = $("#gloss-q").value.trim().toLowerCase();
  const rows = (state.glossary || []).filter((g) => !q
    || [g.preferred, g.note, ...g.variants, ...(g.exceptions || [])].some((v) => v.toLowerCase().includes(q)));
  $("#gloss-body").replaceChildren(...rows.map((g) => {
    const tr = document.createElement("tr");
    for (const text of [g.preferred, g.variants.join(", "), (g.exceptions || []).join(", "), g.note]) {
      tr.append(Object.assign(document.createElement("td"), { textContent: text }));
    }
    return tr;
  }));
  const total = (state.glossary || []).length;
  $("#gloss-count").textContent = q ? `${rows.length} / ${total}개` : `${total}개`;
}

/* ---------- keyboard ---------- */

document.addEventListener("keydown", (e) => {
  if (e.isComposing || state.tab !== "review") return;
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    if (state.active) save(state.active, { next: true });
    return;
  }
  if (!e.altKey || e.ctrlKey || e.metaKey) return;
  const actions = {
    KeyP: () => playActive(false),
    KeyR: () => playActive(true),
    KeyX: () => state.active && toggleExclude(state.active),
    ArrowDown: () => move(1),
    ArrowUp: () => move(-1),
    Comma: () => stepRate(-1),
    Period: () => stepRate(1),
  };
  const fn = actions[e.code];
  if (fn) { e.preventDefault(); fn(); }
});

window.addEventListener("beforeunload", (e) => {
  if (dirtyCards().length) { e.preventDefault(); e.returnValue = ""; }
});

/* ---------- init ---------- */

$("#speaker").addEventListener("change", (e) => selectSpeaker(e.target.value).catch((err) => toast(err.message, true)));
$("#filter").addEventListener("change", (e) => {
  if (!confirmDiscard()) { e.target.value = store.get("filter", "all"); return; }
  store.set("filter", e.target.value);
  renderList();
});
$("#autoplay").checked = store.get("autoplay", true);
for (const b of document.querySelectorAll(".tabs button")) b.addEventListener("click", () => showTab(b.dataset.tab));
$("#gloss-q").addEventListener("input", renderGlossary);
$("#autoplay").addEventListener("change", (e) => store.set("autoplay", e.target.checked));

(async () => {
  showTab(store.get("tab", "review"));
  renderSpeeds();
  $("#filter").value = store.get("filter", "all");
  try {
    await loadSpeakers();
    const fromHash = decodeURIComponent(location.hash.slice(1));
    const names = state.speakers.map((s) => s.name);
    const initial = [fromHash, store.get("speaker", null)].find((n) => n && names.includes(n)) || names[0];
    if (initial) {
      $("#speaker").value = initial;
      await selectSpeaker(initial);
    }
  } catch (e) {
    toast(`불러오기 실패: ${e.message}`, true);
  }
})();
