/* Audiobook studio - review workspace. Vanilla JS, no build step.

   Sections: 1 helpers · 2 labels (all user-facing wording) · 3 state · 4 library · 5 book view
   · 6 jobs · 7 pages tab · 8 Quran review · 9 audiobook tab · 10 dialogs · 11 start-up.
   Every request goes through api() to /api/v1 (the same API documented at /docs). */
"use strict";

/* ================================ 1. helpers ================================ */
const API = "/api/v1";
const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const enc = encodeURIComponent;
const esc = (v) =>
  String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const AR_DIGITS = "٠١٢٣٤٥٦٧٨٩";
const arNum = (n) => String(n).replace(/\d/g, (d) => AR_DIGITS[d]);
const pct = (a, b) => (b ? Math.round((100 * a) / b) : 0);
const fmtDur = (sec) => {
  if (sec == null) return "";
  const s = Math.round(sec), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return (h ? `${h}:${String(m).padStart(2, "0")}` : `${m}`) + `:${String(r).padStart(2, "0")}`;
};
const fmtDate = (iso) => {
  try { return new Date(iso).toLocaleDateString("ar-EG", { year: "numeric", month: "long", day: "numeric" }); }
  catch { return iso || ""; }
};

class ApiError extends Error {
  constructor(message, status, code) { super(message); this.status = status; this.code = code; }
}
async function api(path, opts = {}) {
  const r = await fetch(API + path, opts);
  let data = null;
  if ((r.headers.get("content-type") || "").includes("json")) { try { data = await r.json(); } catch { /* empty */ } }
  if (!r.ok) throw new ApiError(data?.error?.message || `خطأ من الخادم (${r.status})`, r.status, data?.error?.code);
  return data;
}
const send = (path, body, method = "POST") =>
  api(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) });

const ICONS = {
  book: '<path d="M4 19.5V5a2 2 0 0 1 2-2h13v16H6.5A2.5 2.5 0 0 0 4 21.5 2.5 2.5 0 0 0 6.5 24"/><path d="M8 7h7"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
  moon: '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  upload: '<path d="M12 16V4M6 10l6-6 6 6"/><path d="M4 20h16"/>',
  download: '<path d="M12 4v12M6 10l6 6 6-6"/><path d="M4 20h16"/>',
  scan: '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M7 12h10"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
  file: '<path d="M14 3H6a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
  star: '<path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/>',
  headphones: '<path d="M3 18v-6a9 9 0 0 1 18 0v6"/><path d="M21 19a2 2 0 0 1-2 2h-1v-6h3zM3 19a2 2 0 0 0 2 2h1v-6H3z"/>',
  "chevron-right": '<path d="M9 6l6 6-6 6"/>',
  "chevron-left": '<path d="M15 6l-6 6 6 6"/>',
  refresh: '<path d="M20 11a8 8 0 0 0-14.9-4M4 4v4h4M4 13a8 8 0 0 0 14.9 4M20 20v-4h-4"/>',
  edit: '<path d="M4 20h4L19 9l-4-4L4 16z"/><path d="M14 6l4 4"/>',
  check: '<path d="M5 12l5 5 9-10"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  alert: '<path d="M12 3l10 18H2z"/><path d="M12 10v4M12 17.5v.5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>',
  play: '<path d="M7 4l13 8-13 8z"/>',
  pause: '<path d="M7 4h4v16H7zM14 4h4v16h-4z"/>',
  mic: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
  quote: '<path d="M7 7h4v4H8a3 3 0 0 0-1 2.2V17H3v-4a6 6 0 0 1 4-6zM17 7h4v4h-3a3 3 0 0 0-1 2.2V17h-4v-4a6 6 0 0 1 4-6z"/>',
  bell: '<path d="M6 16V11a6 6 0 0 1 12 0v5l2 2H4zM10 21h4"/>',
  image: '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="M21 17l-5-5-9 8"/>',
  hourglass: '<path d="M6 3h12M6 21h12M7 3c0 5 10 5 10 9s-10 4-10 9M17 3c0 5-10 5-10 9"/>',
};
const icon = (name, cls = "icon") =>
  `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ""}</svg>`;
const hydrateIcons = (root = document) => $$("[data-icon]", root).forEach((el) => { el.innerHTML = icon(el.dataset.icon); });

function toast(message, tone = "", ms = 4200) {
  const el = document.createElement("div");
  el.className = `toast ${tone}`;
  el.innerHTML = icon(tone === "error" ? "alert" : tone === "ok" ? "check" : "info") + `<div>${esc(message)}</div>`;
  $("#toasts").append(el);
  setTimeout(() => el.remove(), ms);
}
const fail = (e) => toast(e.message || String(e), "error", 7000);

/* ================================ 2. labels ================================ */
// All wording shown to the user lives here. [label, tone]
const L = {
  book: {
    uploaded: ["تم الرفع", ""], ocr_running: ["جارٍ استخراج النص", "info"], ocr_completed: ["النص جاهز", "accent"],
    ocr_failed: ["فشل استخراج النص", "danger"], audio_running: ["جارٍ توليد الصوت", "info"],
    audio_completed: ["الصوت مكتمل", "ok"], audio_partial: ["الصوت مكتمل جزئيًا", "warn"], audio_failed: ["فشل توليد الصوت", "danger"],
  },
  job: {
    queued: "في الانتظار", running: "قيد التنفيذ", succeeded: "اكتملت", partially_succeeded: "اكتملت جزئيًا",
    failed: "فشلت", cancelled: "أُوقفت", interrupted: "توقفت بسبب إعادة التشغيل",
  },
  kind: { ocr: "استخراج النص", audiobook: "توليد الكتاب الصوتي", regenerate_segment: "إعادة توليد مقطع" },
  stage: {
    render: "تحويل الصفحة إلى صورة", preprocess: "تحسين الصورة", layout: "تحليل تخطيط الصفحة", ocr: "قراءة النص",
    postprocess: "تنظيف النص", quran_verification: "التحقق من الآيات", segments: "تقسيم المقاطع",
    narration: "قراءة النص صوتيًا", recitation: "تجهيز التلاوة", assembly: "تجميع الصفحة", merge: "دمج الكتاب",
  },
  ocr: { pending: ["لم تُعالج", ""], done: ["تمت المعالجة", "accent"], failed: ["فشلت المعالجة", "danger"] },
  quran: { none: ["لا آيات", ""], pending_review: ["آيات بانتظار المراجعة", "gold"], reviewed: ["الآيات مراجَعة", "ok"] },
  audio: {
    pending: ["لم يُولَّد", ""], complete: ["مكتمل", "ok"], incomplete: ["غير مكتمل", "warn"],
    stale: ["يحتاج إعادة توليد", "warn"], failed: ["فشل", "danger"],
  },
  review: {
    pending_human_review: ["بانتظار المراجعة", "gold"], approved: ["معتمدة", "ok"], rejected: ["مرفوضة", ""],
    leave_uncertain: ["تُركت غير مؤكدة", "warn"], skipped: ["متخطاة", ""],
  },
  cls: {
    CONFIRMED_QURAN: ["مطابقة حرفيًا للمصحف", "ok"], UNCERTAIN: ["مطابقة غير مؤكدة", "warn"],
    NOT_QURAN_FOR_AUDIO_ROUTING: ["ليست للتلاوة", ""],
  },
  seg: {
    page_announce: ["إعلان الصفحة", "bell"], narration: ["قراءة النص", "mic"], quran: ["تلاوة قرآنية", "star"],
    footnote_intro: ["بداية حاشية", "quote"], footnote_outro: ["نهاية حاشية", "quote"], notice: ["تنبيه", "info"],
    held_for_review: ["محجوز للمراجعة", "hourglass"],
  },
  segStatus: {
    pending: ["لم يُولَّد", ""], rendered: ["جاهز", "ok"], audio_ready: ["جاهز", "ok"],
    rendered_suspect: ["مشكوك فيه", "warn"], needs_review: ["بانتظار اعتماد الآية", "gold"],
    failed_tts: ["فشل التوليد", "danger"], failed_download: ["فشل تنزيل التلاوة", "danger"],
    audio_missing: ["التلاوة غير متاحة", "danger"], skipped_empty: ["بلا نص مقروء", ""],
  },
  textSource: { raw_ocr: "نص OCR", human_corrected: "مصحَّح يدويًا" },
  component: {
    database: "قاعدة البيانات", storage: "التخزين", quran_text: "نص المصحف (Tanzil)", job_worker: "منفّذ المهام",
    ocr_provider: "محرك استخراج النص (OCR)", tts_provider: "محرك قراءة النص (TTS)", recitation_provider: "مصدر التلاوة",
  },
};
const lab = (group, key) => {
  const v = L[group]?.[key];
  return Array.isArray(v) ? v : [v ?? key ?? "", ""];
};
const pill = (group, key, extra = "") => {
  const [text, tone] = lab(group, key);
  return `<span class="pill ${tone ? `tone-${tone}` : ""} ${extra}">${esc(text)}</span>`;
};
const regionLabel = (r) =>
  r === "body" ? "المتن" : r === "footnote continuation" ? "تتمة حاشية" : r?.startsWith("footnote") ? `حاشية ${r.split(" ")[1] || ""}` : r;
const TERMINAL = ["succeeded", "partially_succeeded", "failed", "cancelled", "interrupted"];

/* ================================ 3. state ================================ */
const state = {
  books: [],
  bookId: null,
  book: null,
  pages: new Map(), // page_number -> PageSummary
  page: 1,
  pageData: null,
  pageMissing: false,
  editing: false,
  showRaw: false,
  variant: "original",
  zoom: 1,
  tab: "pages",
  quranFilter: "pending",
  passages: null,
  job: null,
  pollTimer: null,
  models: null,
  voices: [],
  voiceId: localStorage.getItem("studio-voice") || null,
  openSegments: new Set(),
};
const reviewer = () => (localStorage.getItem("arabic-ocr-reviewer") || "").trim();

/* ================================ 4. library ================================ */
async function loadBooks() {
  const data = await api("/books?limit=200");
  state.books = data.items;
  renderBooks();
  return data.items;
}

function renderBooks() {
  const q = $("#bookSearch").value.trim();
  const items = state.books.filter((b) => !q || b.title.includes(q) || b.filename.includes(q));
  if (!state.books.length) {
    $("#bookList").innerHTML = `<div class="library-empty">لا توجد كتب بعد.<br>ابدأ برفع أول كتاب.</div>`;
    return;
  }
  if (!items.length) {
    $("#bookList").innerHTML = `<div class="library-empty">لا نتائج لـ «${esc(q)}»</div>`;
    return;
  }
  $("#bookList").innerHTML = items
    .map((b) => {
      const pending = b.progress.quran_pending_review;
      return `<button type="button" class="book-item ${b.book_id === state.bookId ? "active" : ""}" data-book="${esc(b.book_id)}">
        <span class="book-title">${esc(b.title)}</span>
        <span class="book-sub">${pill("book", b.status)}<span>${arNum(b.page_count)} صفحة</span>
          ${pending ? `<span class="count" title="آيات بانتظار المراجعة">${arNum(pending)}</span>` : ""}</span>
        <span class="progress" title="استخراج النص ${pct(b.progress.pages_ocr_done, b.page_count)}%"><span style="width:${pct(b.progress.pages_ocr_done, b.page_count)}%"></span></span>
      </button>`;
    })
    .join("");
}

/* ================================ 5. book view ================================ */
async function selectBook(bookId, { page } = {}) {
  if (!bookId) {
    state.bookId = null;
    $("#bookView").hidden = true;
    $("#emptyState").hidden = false;
    renderBooks();
    return;
  }
  const changed = bookId !== state.bookId;
  state.bookId = bookId;
  localStorage.setItem("studio-book", bookId);
  if (changed) {
    state.passages = null;
    state.editing = false;
    state.openSegments.clear();
    $("#jobBar").hidden = !state.job || state.job.book_id !== bookId;
  }
  $("#emptyState").hidden = true;
  $("#bookView").hidden = false;
  renderBooks();
  await refreshBook();
  if (changed) {
    const remembered = Number(localStorage.getItem(`studio-page-${bookId}`));
    const firstDone = [...state.pages.values()].find((p) => p.ocr_status === "done")?.page_number;
    state.page = page || remembered || firstDone || 1;
  }
  if (state.book.active_job_id) watchJob(state.book.active_job_id);
  await showTab(state.tab);
}

async function refreshBook() {
  const [book, pages] = await Promise.all([
    api(`/books/${enc(state.bookId)}`),
    api(`/books/${enc(state.bookId)}/pages?limit=5000`),
  ]);
  state.book = book;
  state.pages = new Map(pages.items.map((p) => [p.page_number, p]));
  const i = state.books.findIndex((b) => b.book_id === book.book_id);
  if (i >= 0) state.books[i] = book;
  renderBooks();
  renderBookHeader();
  renderStrip();
}

function renderBookHeader() {
  const b = state.book, p = b.progress;
  $("#bookTitle").textContent = b.title;
  const offset = b.printed_page_offset ?? b.inferred_page_offset;
  $("#bookMeta").innerHTML = `${pill("book", b.status)}<span>${esc(b.filename)}</span><span>${arNum(b.page_count)} صفحة</span>
    <span>أُضيف ${esc(fmtDate(b.created_at))}</span>${offset != null && offset !== 0 ? `<span>فرق الترقيم ${arNum(offset)}</span>` : ""}`;
  $("#downloadText").href = `${API}/books/${enc(b.book_id)}/text?format=txt`;
  const stat = (cls, label, value, total, barPct) => `<div class="stat ${cls}"><div class="label">${label}</div>
    <div class="value">${value}${total != null ? ` <small>من ${arNum(total)}</small>` : ""}</div>
    ${barPct != null ? `<div class="progress"><span style="width:${barPct}%"></span></div>` : ""}</div>`;
  $("#stats").innerHTML =
    stat("", "صفحات استُخرج نصها", arNum(p.pages_ocr_done), b.page_count, pct(p.pages_ocr_done, b.page_count)) +
    stat(p.quran_pending_review ? "gold" : "", "آيات بانتظار مراجعتك", arNum(p.quran_pending_review), null, null) +
    stat("ok", "صفحات صوتها مكتمل", arNum(p.pages_audio_complete), p.pages_ocr_done || null, p.pages_ocr_done ? pct(p.pages_audio_complete, p.pages_ocr_done) : null) +
    stat(p.pages_ocr_failed ? "bad" : "", "صفحات بها خطأ", arNum(p.pages_ocr_failed), null, null);
  const qc = $("#quranCount");
  qc.hidden = !p.quran_pending_review;
  qc.textContent = arNum(p.quran_pending_review);
}

async function showTab(tab) {
  state.tab = tab;
  $$(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === tab)));
  ["pages", "quran", "audio"].forEach((t) => { $(`#tab-${t}`).hidden = t !== tab; });
  if (tab === "pages") await loadPage(state.page);
  if (tab === "quran") await loadPassages();
  if (tab === "audio") await loadAudio();
}

/* ================================ 6. jobs ================================ */
function watchJob(jobId) {
  clearInterval(state.pollTimer);
  const tick = async () => {
    try {
      const j = await api(`/jobs/${enc(jobId)}`);
      state.job = j;
      renderJob(j);
      if (TERMINAL.includes(j.status)) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        state.job = null;
        $("#jobBar").hidden = true;
        const name = lab("kind", j.kind)[0];
        if (j.status === "succeeded") toast(`${name}: اكتملت بنجاح`, "ok");
        else if (j.status === "failed") toast(`${name}: فشلت. ${j.error || ""}`, "error", 9000);
        else toast(`${name}: ${lab("job", j.status)[0]}`);
        if (j.book_id === state.bookId) {
          state.passages = null;
          await refreshBook();
          await showTab(state.tab);
        } else await loadBooks();
      }
    } catch (e) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      fail(e);
    }
  };
  tick();
  state.pollTimer = setInterval(tick, 1500);
}

function renderJob(j) {
  if (j.book_id !== state.bookId) return;
  $("#jobBar").hidden = false;
  $("#jobTitle").textContent = `${lab("kind", j.kind)[0]} · ${lab("job", j.status)[0]}`;
  $("#jobSub").textContent = j.stage
    ? `${lab("stage", j.stage)[0]}${j.current_page ? ` · الصفحة ${arNum(j.current_page)}` : ""}`
    : "في انتظار البدء…";
  const done = j.pages_done + j.pages_failed;
  $("#jobProgress").style.width = `${Math.max(3, pct(done, j.pages_total))}%`;
  $("#jobNumbers").textContent = `${arNum(done)} / ${arNum(j.pages_total)} صفحة${j.pages_failed ? ` · ${arNum(j.pages_failed)} بها خطأ` : ""}`;
  $("#cancelJob").disabled = !["queued", "running"].includes(j.status);
}

async function startJob(path, body) {
  const job = await send(path, body);
  toast(`بدأت: ${lab("kind", job.kind)[0]}`);
  watchJob(job.job_id);
  return job;
}

/* ================================ 7. pages tab ================================ */
function chipState(p) {
  if (!p) return "none";
  if (p.ocr_status === "failed" || p.audio_status === "failed") return "failed";
  if (p.quran_status === "pending_review") return "quran";
  if (p.audio_status === "complete") return "audio";
  if (p.ocr_status === "done") return "done";
  return "none";
}

function renderStrip() {
  const n = state.book?.page_count || 0;
  let html = "";
  for (let i = 1; i <= n; i++) {
    const p = state.pages.get(i), s = chipState(p);
    const title = p
      ? `صفحة ${i}: ${lab("ocr", p.ocr_status)[0]} · ${lab("quran", p.quran_status)[0]} · الصوت ${lab("audio", p.audio_status)[0]}`
      : `صفحة ${i}: لم تُعالج`;
    html += `<button type="button" class="chip s-${s} ${i === state.page ? "current" : ""}" data-page="${i}" title="${esc(title)}">${i}</button>`;
  }
  $("#pageStrip").innerHTML = html;
  $("#pageOf").textContent = `من ${arNum(n)}`;
  $("#pageInput").max = n;
}

async function loadPage(n) {
  if (!state.book) return;
  const total = state.book.page_count;
  n = Math.max(1, Math.min(Number(n) || 1, total));
  if (n !== state.page) state.editing = false;
  state.page = n;
  localStorage.setItem(`studio-page-${state.bookId}`, n);
  $("#pageInput").value = n;
  $$("#pageStrip .chip.current").forEach((c) => c.classList.remove("current"));
  const chip = $(`#pageStrip .chip[data-page="${n}"]`);
  chip?.classList.add("current");
  chip?.scrollIntoView({ block: "nearest", inline: "nearest" });
  $("#textCard").innerHTML = `<div class="card-body"><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton" style="width:60%"></div></div>`;
  loadImage();
  try {
    state.pageData = await api(`/books/${enc(state.bookId)}/pages/${n}`);
    state.pageMissing = false;
  } catch (e) {
    if (e.status !== 409 && e.status !== 404) fail(e);
    state.pageData = null;
    state.pageMissing = true;
  }
  if (state.page !== n) return; // the user moved on meanwhile
  renderText();
  renderPagePassages();
}

function loadImage() {
  $$("#variantSwitch button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.variant === state.variant)));
  const src = `${API}/books/${enc(state.bookId)}/pages/${state.page}/image?variant=${state.variant}`;
  const stage = $("#imageStage");
  stage.style.setProperty("--zoom", state.zoom);
  stage.innerHTML = `<img alt="صورة الصفحة ${state.page}" src="${src}">`;
  stage.querySelector("img").onerror = () => {
    stage.innerHTML = `<div class="placeholder">${icon("image")}<div>لا توجد صورة لهذه الصفحة بعد.<br><span class="small">تظهر الصورة بعد استخراج نص الصفحة.</span></div></div>`;
  };
}

function highlightPassages(text, passages) {
  let html = esc(text);
  for (const p of passages || []) {
    const needle = esc(p.book_text);
    if (needle && html.includes(needle)) html = html.replace(needle, `<mark title="${esc(lab("review", p.review_status)[0])}">${needle}</mark>`);
  }
  // Ornate brackets ﴿ ﴾ are missing from the body font's subset: draw them with Amiri.
  return html.replace(/[\uFD3E\uFD3F]/g, (m) => `<span class="orn">${m}</span>`);
}

function renderText() {
  const card = $("#textCard");
  if (state.pageMissing) {
    const p = state.pages.get(state.page);
    const failed = p?.ocr_status === "failed";
    card.innerHTML = `<div class="placeholder">${icon(failed ? "alert" : "scan")}
      <div><b>${failed ? "تعذّر استخراج نص هذه الصفحة" : "لم يُستخرج نص هذه الصفحة بعد"}</b>
      ${failed && p.error ? `<div class="small muted" style="margin-top:4px">${esc(p.error)}</div>` : ""}</div>
      <button class="btn btn-primary" data-act="ocr-page" type="button" ${state.job ? "disabled" : ""}>${icon("scan")}استخراج نص الصفحة ${arNum(state.page)}</button></div>`;
    return;
  }
  const p = state.pageData;
  const head = `<div class="card-head"><h3>نص الصفحة</h3><div class="row">
      ${pill("ocr", p.ocr_status)}
      <span class="pill plain ${p.text_source === "human_corrected" ? "tone-accent" : ""}">${esc(L.textSource[p.text_source] || p.text_source)}</span>
      ${p.verified_ground_truth ? `<span class="pill tone-ok">مرجع موثَّق</span>` : ""}
      ${p.printed_page_number ? `<span class="pill plain" title="رقم الصفحة المطبوع">ص ${arNum(p.printed_page_number)}</span>` : ""}
      ${!state.editing ? `<button class="btn btn-ghost btn-sm" data-act="edit-text" type="button">${icon("edit")}تصحيح النص</button>` : ""}
    </div></div>`;
  if (state.editing) {
    card.innerHTML = `${head}<div class="card-body editor stack">
      <div class="callout tone-info">${icon("info")}<div>صحّح النص كما هو مطبوع في الصورة. نص OCR الأصلي يبقى محفوظًا، وتُعاد مطابقة الآيات بعد الحفظ.</div></div>
      <label class="field">المتن<textarea id="editBody">${esc(p.body_text)}</textarea></label>
      <label class="field">الحواشي<textarea id="editFoot" class="foot">${esc(p.footnotes_text)}</textarea></label>
      <label class="check"><input type="checkbox" id="editVerified" ${p.verified_ground_truth ? "checked" : ""}>
        <div><b>راجعت الصفحة كاملة وهي مطابقة للمطبوع</b><span>تُستخدم الصفحة حينها مرجعًا لقياس دقة استخراج النص.</span></div></label>
      <div class="row"><button class="btn btn-primary" data-act="save-text" type="button">${icon("check")}حفظ التصحيح</button>
        <button class="btn btn-ghost" data-act="cancel-edit" type="button">إلغاء</button></div></div>`;
    $("#editBody").focus();
    return;
  }
  const body = state.showRaw ? esc(p.raw_ocr_body) : highlightPassages(p.body_text, p.quran_passages);
  const foot = state.showRaw ? p.raw_ocr_footnotes : p.footnotes_text;
  const flags = p.flags || [];
  card.innerHTML = `${head}<div class="card-body">
    ${p.stale_against_ocr ? `<div class="callout tone-warn" style="margin-bottom:10px">${icon("alert")}<div>أُعيد استخراج النص بعد تصحيحك. التصحيح محفوظ؛ قارنه بنص OCR الجديد.</div></div>` : ""}
    ${p.error ? `<div class="callout tone-danger" style="margin-bottom:10px">${icon("alert")}<div>${esc(p.error)}</div></div>` : ""}
    <div class="book-text" lang="ar">${body || '<span class="muted">لا يوجد نص.</span>'}</div>
    ${foot ? `<div class="footnotes-text"><div class="section-label">الحواشي</div>${esc(foot)}</div>` : ""}
    <div class="row" style="margin-top:12px">
      ${p.corrected_by ? `<span class="muted small">صحّحه ${esc(p.corrected_by)} · ${esc(fmtDate(p.corrected_at))}</span>
        <button class="btn btn-ghost btn-sm" data-act="toggle-raw" type="button">${state.showRaw ? "عرض النص المصحَّح" : "عرض نص OCR الأصلي"}</button>` : ""}
      <span class="spacer"></span>
      ${p.provenance?.model_id ? `<span class="muted small" title="المحرك الذي استخرج النص">${esc(p.provenance.ocr_provider)} · ${esc(p.provenance.model_id)}${p.provenance.is_fake ? " (تجريبي)" : ""}</span>` : ""}
      <button class="btn btn-ghost btn-sm" data-act="ocr-page" type="button" ${state.job ? "disabled" : ""} title="إعادة استخراج نص هذه الصفحة">${icon("refresh")}</button>
    </div>
    ${flags.length ? `<details class="flags" style="margin-top:8px"><summary>ملاحظات آلية (${arNum(flags.length)})</summary><ul>${flags.map((f) => `<li>${esc(f)}</li>`).join("")}</ul></details>` : ""}
  </div>`;
}

function renderPagePassages() {
  const list = state.pageData?.quran_passages || [];
  $("#pagePassagesCard").hidden = !list.length;
  $("#pagePassages").innerHTML = list.map((p) => passageCard(p, { showPage: false })).join("");
}

async function saveText() {
  const name = await ensureReviewer();
  if (!name) return;
  const body = $("#editBody").value;
  if (!body.trim()) return toast("لا يمكن حفظ متن فارغ.", "error");
  try {
    state.pageData = await send(
      `/books/${enc(state.bookId)}/pages/${state.page}/text`,
      { body_text: body, footnotes_text: $("#editFoot").value, verified_ground_truth: $("#editVerified").checked, reviewer: name },
      "PUT",
    );
    state.editing = false;
    state.showRaw = false;
    state.passages = null;
    toast("تم حفظ التصحيح. صوت هذه الصفحة يحتاج إعادة توليد.", "ok");
    await refreshBook();
    renderText();
    renderPagePassages();
  } catch (e) { fail(e); }
}

/* ================================ 8. Quran review ================================ */
function refsOf(p) {
  const refs = [];
  if (p.ayahs?.length) refs.push({ ayahs: p.ayahs, word_from: p.word_from, word_to: p.word_to, score: p.confidence, main: true });
  for (const a of p.alternatives || []) if (!refs.some((r) => r.ayahs.join() === a.ayahs.join())) refs.push(a);
  return refs;
}

function passageCard(p, { showPage }) {
  const refs = refsOf(p);
  const state_ = p.review_status === "approved" ? "approved" : p.review_status === "rejected" ? "rejected" : "";
  const name = `ref-${p.passage_id}`;
  const refRows = refs.length
    ? refs.map((r, j) => `<label class="ref"><input type="radio" name="${esc(name)}" value="${j}" ${j === 0 ? "checked" : ""}>
        <span class="ayah">${esc(r.ayahs.join("، "))}</span>
        <span class="meta">${r.main ? (p.sura_name ? `سورة ${esc(p.sura_name)}` : "الموضع المقترح") : "بديل"}${r.word_from != null && r.word_to != null && (r.word_from !== 1 || p.quote_type === "partial_ayah") ? ` · الكلمات ${arNum(r.word_from)}–${arNum(r.word_to)}` : ""}</span>
        <span class="spacer"></span><span class="meter" title="درجة التطابق ${pct(r.score || 0, 1)}%"><span style="width:${pct(r.score || 0, 1)}%"></span></span></label>`).join("")
    : `<div class="muted small">لم يُعثر على موضع مطابق في المصحف. يمكنك رفضها كآية أو تركها غير مؤكدة.</div>`;
  const decided = p.decision
    ? `<div class="decided">${icon("check")} القرار الحالي: <b>${esc(lab("review", p.review_status)[0])}</b>${p.decision.includes(":") ? ` (${esc(p.decision)})` : ""}. يمكنك تغييره.</div>`
    : "";
  return `<article class="passage ${state_}" data-passage="${esc(p.passage_id)}" data-page="${p.page_number}">
    <div class="passage-head">
      ${showPage ? `<button class="btn btn-ghost btn-sm" data-act="goto-page" data-page="${p.page_number}" type="button">صفحة ${arNum(p.page_number)}</button>` : ""}
      <span class="pill plain">${esc(regionLabel(p.region))}</span>
      ${pill("cls", p.classification)} ${pill("review", p.review_status)}
    </div>
    <blockquote class="quran-text" lang="ar">${esc(p.book_text)}</blockquote>
    ${p.tanzil_quote_text ? `<div class="tanzil">نص المصحف للموضع المقترح: <q lang="ar">${esc(p.tanzil_quote_text)}</q></div>` : ""}
    ${p.decision_ignored_reason ? `<div class="callout tone-warn" style="margin-top:8px">${icon("alert")}<div>تغيّر نص المقطع بعد القرار السابق، فلم يعد ساريًا. راجعه مرة أخرى.</div></div>` : ""}
    <fieldset class="refs"><legend>اختر موضع الآية المطابق للنص</legend>${refRows}</fieldset>
    ${p.reasons?.length ? `<details class="more"><summary>لماذا هذا التصنيف؟</summary><ul class="small">${p.reasons.map((x) => `<li dir="ltr" style="text-align:left">${esc(x)}</li>`).join("")}</ul></details>` : ""}
    <div class="passage-actions">
      <button class="btn btn-ok btn-sm" data-act="decide" data-decision="approve" type="button" ${refs.length ? "" : "disabled"}>${icon("check")}اعتماد كآية</button>
      <button class="btn btn-ghost btn-sm" data-act="decide" data-decision="reject" type="button">${icon("x")}ليست آية</button>
      <button class="btn btn-ghost btn-sm" data-act="decide" data-decision="leave_uncertain" type="button">غير متأكد</button>
      <input type="text" class="note" placeholder="ملاحظة (اختياري)" aria-label="ملاحظة">
    </div>
    ${decided}
  </article>`;
}

/** The decision string the API expects: "S:A", "S:A-B" or "S:A@w1-w2" for approve; otherwise the action. */
function decisionFor(p, card, action) {
  if (action !== "approve") return action;
  const refs = refsOf(p);
  const chosen = refs[Number(card.querySelector("input[type=radio]:checked")?.value || 0)];
  if (!chosen?.ayahs?.length) throw new Error("اختر موضع آية صالحًا للاعتماد.");
  const parts = chosen.ayahs.map((x) => x.split(":").map(Number));
  const contiguous = parts.every((x, j) => x.length === 2 && x[0] === parts[0][0] && (!j || x[1] === parts[j - 1][1] + 1));
  if (!contiguous) throw new Error("الموضع المختار غير متصل، فلا يمكن اعتماده كمدى آيات واحد.");
  let d = chosen.ayahs.length === 1 ? chosen.ayahs[0] : `${parts[0][0]}:${parts[0][1]}-${parts.at(-1)[1]}`;
  if (chosen.ayahs.length === 1 && chosen.word_from != null && chosen.word_to != null) d += `@${chosen.word_from}-${chosen.word_to}`;
  return d;
}

function findPassage(id) {
  return (state.pageData?.quran_passages || []).find((x) => x.passage_id === id) || (state.passages || []).find((x) => x.passage_id === id);
}

async function decide(card, action) {
  const p = findPassage(card.dataset.passage);
  if (!p) return;
  let decision;
  try { decision = decisionFor(p, card, action); } catch (e) { return toast(e.message, "error"); }
  const name = await ensureReviewer();
  if (!name) return;
  const note = card.querySelector(".note")?.value.trim() || null;
  $$("button", card).forEach((b) => { b.disabled = true; });
  try {
    const updated = await send(`/books/${enc(state.bookId)}/quran-passages/${enc(p.passage_id)}/decision`, { decision, reviewer: name, note });
    toast(action === "approve" ? "اعتُمدت الآية وستُقرأ بصوت القارئ." : action === "reject" ? "سُجّل أنها ليست آية؛ ستُقرأ كنص عادي." : "تُركت غير مؤكدة.", "ok");
    if (state.passages) {
      const i = state.passages.findIndex((x) => x.passage_id === p.passage_id);
      if (i >= 0) state.passages[i] = updated;
    }
    await refreshBook();
    if (state.tab === "pages") await loadPage(state.page);
    else renderPassages();
  } catch (e) {
    $$("button", card).forEach((b) => { b.disabled = false; });
    fail(e);
  }
}

async function loadPassages() {
  if (!state.passages) {
    $("#quranList").innerHTML = `<div class="skeleton"></div><div class="skeleton"></div>`;
    try { state.passages = (await api(`/books/${enc(state.bookId)}/quran-passages`)).items; }
    catch (e) { state.passages = []; fail(e); }
  }
  renderPassages();
}

function renderPassages() {
  const all = state.passages || [];
  const isPending = (p) => ["pending_human_review", "leave_uncertain"].includes(p.review_status);
  const filters = {
    pending: isPending, approved: (p) => p.review_status === "approved",
    rejected: (p) => p.review_status === "rejected", all: () => true,
  };
  $$("#quranFilter button").forEach((b) => {
    const n = all.filter(filters[b.dataset.filter]).length;
    b.setAttribute("aria-pressed", String(b.dataset.filter === state.quranFilter));
    b.innerHTML = `${esc(b.textContent.replace(/\s*\(.*\)$/, ""))} (${arNum(n)})`;
  });
  const items = all.filter(filters[state.quranFilter]);
  if (!items.length) {
    const msg = !all.length
      ? "لم يُعثر على نص بين قوسي الآيات ﴿ ﴾ في الصفحات المعالجة."
      : state.quranFilter === "pending" ? "أحسنت! لا توجد آيات بانتظار المراجعة." : "لا توجد آيات في هذا التصنيف.";
    $("#quranList").innerHTML = `<div class="card"><div class="placeholder">${icon(state.quranFilter === "pending" && all.length ? "check" : "star")}<div>${msg}</div></div></div>`;
    return;
  }
  const byPage = new Map();
  for (const p of items) { if (!byPage.has(p.page_number)) byPage.set(p.page_number, []); byPage.get(p.page_number).push(p); }
  $("#quranList").innerHTML = [...byPage.entries()]
    .map(([page, list]) => `<div class="group-title"><span>صفحة ${arNum(page)}</span>
      <button class="btn btn-ghost btn-sm" data-act="goto-page" data-page="${page}" type="button">فتح الصفحة مع صورتها</button></div>
      <div class="passages">${list.map((p) => passageCard(p, { showPage: false })).join("")}</div>`)
    .join("");
}

/* ================================ 9. audiobook tab ================================ */
async function loadModels() {
  try { state.models = await api("/models"); } catch { state.models = null; }
  state.voices = [];
  if (state.models?.tts?.healthy) {
    try { state.voices = (await api("/models/tts-voices")).items || []; } catch { /* no voices */ }
  }
  if (!state.voices.some((v) => v.id === state.voiceId)) state.voiceId = state.voices[0]?.id || null;
}

async function loadAudio() {
  if (!state.models) await loadModels();
  renderAudioSetup();
  $("#bookPlayer").innerHTML = `<div class="card-body"><div class="skeleton"></div></div>`;
  try {
    const data = await api(`/books/${enc(state.bookId)}/audiobook`);
    renderBookPlayer(data);
    renderAudioPages(data);
  } catch (e) { fail(e); }
}

function renderAudioSetup() {
  const tts = state.models?.tts, rec = state.models?.recitation;
  const ready = !!tts?.healthy;
  const pending = state.book.progress.quran_pending_review;
  const running = !!state.job;
  const voices = state.voices.length
    ? `<div><div class="section-label">صوت الراوي</div><div class="voices">${state.voices.map((v) => `<label class="voice">
        <input type="radio" name="voice" value="${esc(v.id)}" ${v.id === state.voiceId ? "checked" : ""}>
        <span class="name">${esc(v.name)}</span>
        <button type="button" class="play-btn" data-act="preview-voice" data-voice="${esc(v.id)}" aria-label="استمع لعيّنة ${esc(v.name)}">${icon("play")}</button></label>`).join("")}</div>
        <div class="muted small" style="margin-top:6px">يبقى نفس الصوت في كل الكتاب. الآيات تُقرأ دائمًا بصوت القارئ.</div></div>`
    : "";
  $("#audioSetup").innerHTML = `
    <div class="callout ${ready ? "tone-ok" : "tone-danger"}">${icon(ready ? "check" : "alert")}<div>
      <b>${ready ? "محرك القراءة جاهز" : "محرك القراءة غير جاهز"}</b><br>
      <span class="small">${esc(tts?.name || tts?.provider || "غير معروف")}${tts?.model_id ? ` · ${esc(tts.model_id)}` : ""}</span>
      ${tts?.detail ? `<div class="small" style="opacity:.85">${esc(tts.detail)}</div>` : ""}
      ${!ready && tts?.provider === "voxcpm_kaggle" ? `<div class="small">شغّل نوت بوك كاجل، وحدّث VOXCPM_KAGGLE_URL و VOXCPM_KAGGLE_TOKEN في .env، ثم أعد تشغيل السيرفر.</div>` : ""}
    </div></div>
    <div class="callout tone-gold">${icon("star")}<div><b>التلاوة</b><br><span class="small">${esc(rec?.name || rec?.provider || "")}: تسجيلات أصلية، منفصلة تمامًا عن القراءة الآلية.</span></div></div>
    ${voices}
    <div>
      <label class="check"><input type="checkbox" id="optForce"><div><b>إعادة توليد كل المقاطع</b><span>بدونها تُولَّد المقاطع الجديدة والمشكوك فيها فقط (أسرع).</span></div></label>
      <label class="check"><input type="checkbox" id="optIncomplete"><div><b>ضم الصفحات غير المكتملة للملف النهائي</b><span>قد يحتوي الملف حينها على مقاطع صامتة أو مشكوك فيها.</span></div></label>
    </div>
    ${pending ? `<div class="callout tone-warn">${icon("alert")}<div>توجد ${arNum(pending)} آية بانتظار مراجعتك. الصفحات التي فيها هذه الآيات لن تدخل الكتاب النهائي حتى تُراجَع.
      <button class="btn btn-ghost btn-sm" data-act="tab" data-tab="quran" type="button" style="margin-top:6px">مراجعة الآيات الآن</button></div></div>` : ""}
    <button class="btn btn-primary btn-lg" data-act="generate" type="button" ${ready && !running ? "" : "disabled"}>${icon("headphones")}${running ? "توجد مهمة قيد التنفيذ…" : "توليد الكتاب الصوتي"}</button>
    <div class="muted small">يُولَّد الصوت للصفحات التي استُخرج نصها فقط.</div>`;
}

function renderBookPlayer(d) {
  const skipped = d.skipped_pages || [];
  $("#bookPlayer").innerHTML = d.book_audio_url
    ? `<div class="card-head"><h3>${icon("headphones")} الكتاب الصوتي الكامل</h3>
        <a class="btn btn-primary btn-sm" href="${esc(d.book_audio_url)}" download>${icon("download")}تنزيل</a></div>
      <div class="card-body stack">
        <audio controls preload="metadata" src="${esc(d.book_audio_url)}"></audio>
        <div class="row small"><span class="pill tone-ok">${arNum(d.merged_pages.length)} صفحة مدمجة</span>
          ${skipped.length ? `<span class="pill tone-warn">${arNum(skipped.length)} صفحة لم تُدمج</span>` : ""}
          ${d.tts_provider?.is_fake ? `<span class="pill tone-danger">صوت تجريبي (ليس قراءة حقيقية)</span>` : ""}</div>
        ${skipped.length ? `<details class="more"><summary>لماذا لم تُدمج بعض الصفحات؟</summary><ul class="small">${skipped.map((s) => `<li>صفحة ${arNum(s.page_number)}: ${esc(skipReason(s.reason))}</li>`).join("")}</ul></details>` : ""}
        ${d.attributions?.length ? `<details class="more"><summary>مصادر التلاوة</summary><ul class="small">${d.attributions.map((a) => `<li dir="ltr" style="text-align:left">${esc(a)}</li>`).join("")}</ul></details>` : ""}
      </div>`
    : `<div class="placeholder">${icon("headphones")}<div><b>لم يُنشأ الكتاب الصوتي بعد</b><br><span class="small">اختر الصوت ثم اضغط «توليد الكتاب الصوتي». تُضم الصفحات المكتملة فقط.</span></div></div>`;
}

function skipReason(r) {
  if (r === "not rendered") return "لم يُولَّد صوتها بعد";
  if (!r.startsWith("incomplete")) return r;
  const parts = r.replace(/^incomplete:\s*/, "").split(",").map((x) => x.trim()).filter(Boolean);
  return "غير مكتملة: " + parts.map((x) => { const [k, v] = x.split("="); return `${lab("segStatus", k)[0]} (${arNum(v)})`; }).join("، ");
}

function renderAudioPages(d) {
  if (!d.pages.length) {
    $("#audioPages").innerHTML = `<div class="placeholder"><div class="small">لا توجد صفحات مولَّدة بعد.</div></div>`;
    return;
  }
  $("#audioPages").innerHTML = d.pages
    .map((p) => {
      const blocking = Object.entries(p.blocking || {});
      return `<div class="page-row" data-audio-page="${p.page_number}">
        <div class="page-row-head">
          <button class="btn btn-ghost btn-sm num" data-act="goto-page" data-page="${p.page_number}" type="button">صفحة ${arNum(p.page_number)}</button>
          <div class="row">${pill("audio", p.audio_status)}<span class="muted small">${fmtDur(p.duration_sec)}</span></div>
          <audio controls preload="none" src="${esc(p.audio_url)}"></audio>
          <button class="btn btn-ghost btn-sm" data-act="segments" data-page="${p.page_number}" type="button">المقاطع</button>
        </div>
        ${blocking.length ? `<div class="blocking">يمنع الاكتمال: ${blocking.map(([k, v]) => `${esc(lab("segStatus", k)[0])} (${arNum(v)})`).join("، ")}</div>` : ""}
        <div class="segments" hidden></div>
      </div>`;
    })
    .join("");
  for (const n of state.openSegments) toggleSegments(n, true);
}

async function toggleSegments(pageNo, forceOpen = false) {
  const row = $(`[data-audio-page="${pageNo}"]`);
  if (!row) return;
  const box = $(".segments", row);
  if (!box.hidden && !forceOpen) {
    box.hidden = true;
    state.openSegments.delete(Number(pageNo));
    return;
  }
  state.openSegments.add(Number(pageNo));
  box.hidden = false;
  box.innerHTML = `<div class="skeleton"></div>`;
  try {
    const { items } = await api(`/books/${enc(state.bookId)}/pages/${pageNo}/segments`);
    box.innerHTML = items.map(segmentRow).join("") || `<div class="muted small">لا مقاطع.</div>`;
  } catch (e) { box.innerHTML = `<div class="muted small">${esc(e.message)}</div>`; }
}

function segmentRow(s) {
  const [kind, kindIcon] = lab("seg", s.type);
  const suspect = s.status === "rendered_suspect";
  const failed = ["failed_tts", "failed_download", "audio_missing"].includes(s.status);
  const text = s.type === "quran" ? s.text_original : s.text_original || s.tts_text;
  const checks = (s.tts_checks || []).filter((c) => c.problems?.length || c.engine?.trimmed_sec);
  const checkHtml = checks.map((c) => `<div class="check-box">
      ${c.problems?.length ? `<div><b>${icon("alert")} تنبيه الفحص (جزء ${arNum(c.chunk + 1)}، ${arNum(c.attempts)} محاولة):</b> ${esc(c.problems.map(problemLabel).join("، "))}</div>` : ""}
      ${c.engine?.transcript ? `<div class="muted">ما سمعه المدقق:</div><div class="heard" lang="ar">${esc(c.engine.transcript)}</div>` : ""}
      ${c.engine?.cer != null ? `<span class="muted">نسبة الاختلاف عن النص: ${arNum(Math.round(c.engine.cer * 100))}%</span>` : ""}
      ${c.engine?.trimmed_sec ? ` <span class="muted">· قُصّ ${arNum(c.engine.trimmed_sec)} ث من كلام زائد</span>` : ""}
    </div>`).join("");
  const canRegen = s.type !== "quran" && s.type !== "held_for_review";
  const q = s.quran;
  return `<div class="segment ${s.type === "quran" ? "quran" : ""} ${suspect ? "suspect" : ""} ${failed ? "failed" : ""}">
    <div class="kind" title="${esc(kind)}">${icon(kindIcon || "mic")}</div>
    <div>
      <div class="row small"><b>${esc(kind)}</b>${pill("segStatus", s.status)}
        ${s.duration_sec ? `<span class="muted">${fmtDur(s.duration_sec)}</span>` : ""}
        ${q?.ayahs?.length ? `<span class="pill plain tone-gold" dir="ltr">${esc(q.ayahs.join(", "))}</span>` : ""}</div>
      ${text ? `<div class="txt" lang="ar" data-act="expand" title="اضغط لعرض النص كاملًا">${esc(text)}</div>` : ""}
      ${s.status === "needs_review" ? `<div class="muted small">تُقرأ بعد اعتمادها من تبويب «مراجعة الآيات».</div>` : ""}
      ${s.error && !suspect && s.status !== "needs_review" ? `<div class="blocking">${esc(s.error)}</div>` : ""}
      ${checkHtml}
    </div>
    <div>${canRegen ? `<button class="btn ${suspect || failed ? "btn-primary" : "btn-ghost"} btn-sm" data-act="regen" data-segment="${esc(s.segment_id)}" type="button" title="توليد هذا المقطع من جديد" ${state.job ? "disabled" : ""}>${icon("refresh")}${suspect || failed ? "إعادة التوليد" : ""}</button>` : ""}</div>
  </div>`;
}

function problemLabel(p) {
  if (p.startsWith("too_long")) return "الصوت أطول من النص (غالبًا كلام زائد)";
  if (p.startsWith("too_short")) return "الصوت أقصر من النص (غالبًا انقطع)";
  if (p.startsWith("engine_check_failed")) return "ما سُمع لا يطابق النص";
  if (p.startsWith("high_cer")) return "نسبة الاختلاف مرتفعة";
  return p;
}

let previewing = null;
function previewVoice(btn) {
  const audio = $("#previewAudio");
  const id = btn.dataset.voice;
  $$(".play-btn").forEach((b) => { b.innerHTML = icon("play"); });
  if (previewing === id && !audio.paused) { audio.pause(); previewing = null; return; }
  previewing = id;
  audio.src = `${API}/models/tts-voices/${enc(id)}/sample`;
  audio.onended = () => { btn.innerHTML = icon("play"); previewing = null; };
  audio.play().then(() => { btn.innerHTML = icon("pause"); }).catch(() => toast("تعذّر تشغيل العيّنة.", "error"));
}

async function generateAudio() {
  const ok = await confirmBox("توليد الكتاب الصوتي؟", "قد يستغرق ذلك وقتًا طويلًا حسب عدد الصفحات. يمكنك متابعة التقدّم من الشريط بالأعلى، وإيقافه في أي وقت.", "ابدأ التوليد");
  if (!ok) return;
  try {
    await startJob(`/books/${enc(state.bookId)}/audiobook`, {
      pages: null, force: $("#optForce").checked, include_incomplete_pages_in_book: $("#optIncomplete").checked, voice_id: state.voiceId,
    });
    renderAudioSetup();
  } catch (e) { fail(e); }
}

/* ================================ 10. dialogs ================================ */
function confirmBox(title, text, okText = "تأكيد", danger = false) {
  const d = $("#confirmDialog");
  $("#confirmTitle").textContent = title;
  $("#confirmText").textContent = text;
  const ok = $("#confirmOk");
  ok.textContent = okText;
  ok.className = `btn ${danger ? "btn-danger" : "btn-primary"}`;
  d.returnValue = "";
  d.showModal();
  return new Promise((resolve) => d.addEventListener("close", () => resolve(d.returnValue === "ok"), { once: true }));
}

function askReviewer() {
  const d = $("#reviewerDialog");
  $("#reviewerInput").value = reviewer();
  d.returnValue = "";
  d.showModal();
  return new Promise((resolve) =>
    d.addEventListener("close", () => {
      const name = $("#reviewerInput").value.trim();
      if (d.returnValue === "ok" && name) {
        localStorage.setItem("arabic-ocr-reviewer", name);
        renderReviewer();
        resolve(name);
      } else resolve(reviewer() || null);
    }, { once: true }));
}
const ensureReviewer = async () => reviewer() || (await askReviewer());
const renderReviewer = () => { $("#reviewerLabel").textContent = reviewer() || "سجّل اسمك"; };

let chosenFile = null;
function chooseFile(f) {
  if (!f) return;
  if (!/\.pdf$/i.test(f.name) && f.type !== "application/pdf") return toast("اختر ملف PDF.", "error");
  chosenFile = f;
  $("#fileChosen").hidden = false;
  $("#fileChosen").innerHTML = `${icon("file")}<span>${esc(f.name)} · ${(f.size / 1048576).toFixed(1)} م.ب</span>`;
  if (!$("#titleInput").value) $("#titleInput").value = f.name.replace(/\.pdf$/i, "");
  $("#uploadSubmit").disabled = false;
}
function openUpload() {
  chosenFile = null;
  $("#uploadForm").reset();
  $("#fileChosen").hidden = true;
  $("#uploadProgress").hidden = true;
  $("#uploadSubmit").disabled = true;
  $("#uploadDialog").showModal();
}
function submitUpload() {
  if (!chosenFile) return;
  const fd = new FormData();
  fd.append("file", chosenFile);
  if ($("#titleInput").value.trim()) fd.append("title", $("#titleInput").value.trim());
  fd.append("start_ocr", String($("#startOcrInput").checked));
  if ($("#pagesInput").value.trim()) fd.append("pages", $("#pagesInput").value.trim());
  if ($("#offsetInput").value.trim()) fd.append("printed_page_offset", $("#offsetInput").value.trim());
  const xhr = new XMLHttpRequest();
  const bar = $("#uploadProgress .progress span");
  $("#uploadProgress").hidden = false;
  $("#uploadSubmit").disabled = true;
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) bar.style.width = `${pct(e.loaded, e.total)}%`; };
  xhr.onload = async () => {
    let data = null;
    try { data = JSON.parse(xhr.responseText); } catch { /* not json */ }
    if (xhr.status >= 400) {
      $("#uploadProgress").hidden = true;
      $("#uploadSubmit").disabled = false;
      return toast(data?.error?.message || `تعذّر رفع الملف (${xhr.status})`, "error", 8000);
    }
    $("#uploadDialog").close();
    toast("تم رفع الكتاب.", "ok");
    await loadBooks();
    state.tab = "pages";
    await selectBook(data.book.book_id);
    if (data.job) watchJob(data.job.job_id);
  };
  xhr.onerror = () => { $("#uploadSubmit").disabled = false; toast("انقطع الاتصال أثناء الرفع.", "error"); };
  xhr.open("POST", `${API}/books`);
  xhr.send(fd);
}

async function checkSystem() {
  const pillEl = $("#systemStatus");
  try {
    const r = await fetch(`${API}/ready`);
    const data = await r.json();
    pillEl.className = `pill status-pill ${data.ready ? "tone-ok" : "tone-warn"}`;
    pillEl.textContent = data.ready ? "النظام جاهز" : "النظام يحتاج انتباهك";
    $("#statusList").innerHTML = data.components.map((c) => `<div class="component"><div><b>${esc(L.component[c.name] || c.name)}</b><small>${esc(c.detail)}</small></div>
      <span class="pill ${c.ready ? "tone-ok" : "tone-danger"}">${c.ready ? "جاهز" : "غير جاهز"}</span></div>`).join("");
  } catch {
    pillEl.className = "pill status-pill tone-danger";
    pillEl.textContent = "الخادم لا يستجيب";
    $("#statusList").innerHTML = `<div class="muted">تعذّر الاتصال بالخادم.</div>`;
  }
}

function setTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem("studio-theme", t);
  $("#themeBtn").innerHTML = icon(t === "dark" ? "sun" : "moon");
}

/* ================================ 11. events + start-up ================================ */
document.addEventListener("click", async (ev) => {
  const el = ev.target.closest("[data-act], [data-book], [data-page].chip, .tab, [data-variant], [data-filter]");
  if (!el) return;
  try {
    if (el.dataset.book) return await selectBook(el.dataset.book);
    if (el.classList.contains("chip")) return await loadPage(el.dataset.page);
    if (el.classList.contains("tab")) return await showTab(el.dataset.tab);
    if (el.dataset.variant) { state.variant = el.dataset.variant; return loadImage(); }
    if (el.dataset.filter) { state.quranFilter = el.dataset.filter; return renderPassages(); }
    switch (el.dataset.act) {
      case "goto-page": state.page = Number(el.dataset.page); return await showTab("pages");
      case "tab": return await showTab(el.dataset.tab);
      case "edit-text": if (!(await ensureReviewer())) return; state.editing = true; return renderText();
      case "cancel-edit": state.editing = false; return renderText();
      case "save-text": return await saveText();
      case "toggle-raw": state.showRaw = !state.showRaw; return renderText();
      case "ocr-page": return await startJob(`/books/${enc(state.bookId)}/ocr`, { pages: String(state.page), force: !state.pageMissing });
      case "decide": return await decide(el.closest(".passage"), el.dataset.decision);
      case "preview-voice": ev.preventDefault(); return previewVoice(el);
      case "generate": return await generateAudio();
      case "segments": return await toggleSegments(el.dataset.page);
      case "expand": return el.classList.toggle("open");
      case "regen": return await startJob(`/books/${enc(state.bookId)}/segments/${enc(el.dataset.segment)}/regenerate`, {});
      default:
    }
  } catch (e) { fail(e); }
});

document.addEventListener("change", (ev) => {
  if (ev.target.name === "voice") { state.voiceId = ev.target.value; localStorage.setItem("studio-voice", state.voiceId); }
});

document.addEventListener("keydown", (ev) => {
  if (state.tab !== "pages" || !state.book || $("dialog[open]")) return;
  if (ev.target.closest("input, textarea, select, [contenteditable]")) return;
  if (ev.key === "ArrowLeft") { ev.preventDefault(); loadPage(state.page + 1); } // RTL: left = next
  if (ev.key === "ArrowRight") { ev.preventDefault(); loadPage(state.page - 1); }
});

function wire() {
  hydrateIcons();
  setTheme(document.documentElement.dataset.theme || "light");
  renderReviewer();
  $("#themeBtn").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  $("#reviewerBtn").onclick = () => askReviewer();
  $("#systemStatus").onclick = async () => { await checkSystem(); $("#statusDialog").showModal(); };
  $("#bookSearch").oninput = renderBooks;
  $("#openUpload").onclick = openUpload;
  $("#emptyUpload").onclick = openUpload;
  $("#prevPage").onclick = () => loadPage(state.page - 1);
  $("#nextPage").onclick = () => loadPage(state.page + 1);
  $("#pageInput").onchange = (e) => loadPage(e.target.value);
  $("#zoomIn").onclick = () => { state.zoom = Math.min(3, state.zoom + 0.25); $("#imageStage").style.setProperty("--zoom", state.zoom); };
  $("#zoomOut").onclick = () => { state.zoom = Math.max(0.5, state.zoom - 0.25); $("#imageStage").style.setProperty("--zoom", state.zoom); };
  $("#refreshAudio").onclick = () => loadAudio();
  $("#cancelJob").onclick = async () => {
    if (!state.job) return;
    try { await api(`/jobs/${enc(state.job.job_id)}/cancel`, { method: "POST" }); toast("سيتوقف العمل بعد الصفحة الحالية."); } catch (e) { fail(e); }
  };
  $("#deleteBook").onclick = async () => {
    const ok = await confirmBox("حذف الكتاب؟", `سيُحذف «${state.book.title}» بكل صفحاته ونصوصه وتسجيلاته وقرارات المراجعة. لا يمكن التراجع.`, "حذف نهائي", true);
    if (!ok) return;
    try {
      await api(`/books/${enc(state.bookId)}`, { method: "DELETE" });
      toast("تم حذف الكتاب.", "ok");
      localStorage.removeItem("studio-book");
      const books = await loadBooks();
      await selectBook(books[0]?.book_id || null);
    } catch (e) { fail(e); }
  };
  $("#ocrMore").onclick = () => { $("#ocrPages").value = ""; $("#ocrForce").checked = false; $("#ocrDialog").showModal(); };
  $("#ocrSubmit").onclick = async () => {
    $("#ocrDialog").close();
    try { await startJob(`/books/${enc(state.bookId)}/ocr`, { pages: $("#ocrPages").value.trim() || null, force: $("#ocrForce").checked }); } catch (e) { fail(e); }
  };
  // upload dialog
  const dz = $("#dropzone");
  $("#fileInput").onchange = (e) => chooseFile(e.target.files[0]);
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("over"); };
  dz.ondragleave = () => dz.classList.remove("over");
  dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove("over"); chooseFile(e.dataTransfer.files[0]); };
  $("#uploadSubmit").onclick = submitUpload;
}

async function start() {
  wire();
  checkSystem();
  setInterval(checkSystem, 60000);
  loadModels();
  try {
    const books = await loadBooks();
    const last = localStorage.getItem("studio-book");
    await selectBook(books.some((b) => b.book_id === last) ? last : books[0]?.book_id || null);
  } catch (e) {
    $("#bookList").innerHTML = `<div class="library-empty">تعذّر الاتصال بالخادم.<br><span class="small">${esc(e.message)}</span></div>`;
  }
}
start();
