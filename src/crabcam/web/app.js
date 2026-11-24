// CrabCam browser UI. Plain JavaScript, no framework, no build step, no CDN.
// Pages: Live (kiosk), People, Attendance, Review. Talks to server.py over
// REST (/api/...), MJPEG (/video) and a WebSocket (/events).
"use strict";

// ------------------------------------------------------------------ helpers

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

// Build an element: el("div", {class: "x", onclick: fn}, child, "text", ...)
// Text always goes in as text (never HTML), so names can't inject markup.
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "class") node.className = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  return { ok: res.ok, status: res.status, body };
}

function toast(text, kind = "info", sub = "", ms = 5000) {
  const t = el("div", { class: `toast ${kind}` }, text, sub ? el("div", { class: "sub" }, sub) : null);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), ms);
}

const fmt = (x, d = 2) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
const timeOf = (iso) => (iso ? iso.slice(11, 16) : "");

// A small promise-based dialog: buttons = [{label, value, primary}]
function ask(text, buttons) {
  const dlg = $("#dialog");
  $("#dialog-text").textContent = text;
  const box = $("#dialog-buttons");
  box.replaceChildren(...buttons.map((b) =>
    el("button", { class: `btn ${b.primary ? "primary" : ""}`, value: b.value }, b.label)));
  dlg.showModal();
  return new Promise((resolve) => dlg.addEventListener("close", () => resolve(dlg.returnValue), { once: true }));
}

// ------------------------------------------------------------------ state

const state = { status: null, people: [], debug: false };

// ------------------------------------------------------------------ routing

const pages = { live: loadLive, people: loadPeople, attendance: loadAttendance, review: loadReview };

function route() {
  const page = (location.hash || "#live").slice(1);
  const name = pages[page] ? page : "live";
  for (const p of Object.keys(pages)) $(`#page-${p}`).classList.toggle("hidden", p !== name);
  $$("nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === name));
  pages[name]();
}
window.addEventListener("hashchange", route);

// ------------------------------------------------------------------ status + events

function renderStatus(s) {
  state.status = s;
  const bad = !!s.camera_error;
  const src = s.source_kind === "video" ? "video file" : `camera ${s.source}`;
  $("#status").replaceChildren(
    el("span", { class: `dot ${bad ? "bad" : ""}` }),
    `${src} · ${s.capture_fps} fps in / ${s.processed_fps} processed · `,
    `${s.roster_size} enrolled · ${s.present} present · rule ${s.rule}`,
    s.profile && s.profile !== "baseline" ? ` · profile ${s.profile}` : "");
  const msg = $("#camera-msg");
  msg.classList.toggle("hidden", !bad);
  msg.textContent = bad ? `No video: ${s.camera_error}. Enrollment still works.` : "";
  $("#dbg-rule").textContent = s.rule;
  $("#dbg-tabs").textContent = s.t_abs;
  $("#dbg-lead").textContent = s.lead;
}

async function refreshStatus() {
  const r = await api("/api/status");
  if (r.ok) renderStatus(r.body);
}

function connectEvents() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/events`);
  ws.onmessage = (m) => onEvent(JSON.parse(m.data));
  ws.onclose = () => setTimeout(connectEvents, 1500);  // reconnect after a server restart
}

function onEvent(e) {
  switch (e.type) {
    case "status": renderStatus(e); break;
    case "tracks": renderDebug(e); break;
    case "checkin":
      if (e.new_row) toast(`✓ ${e.name} checked in`, "checkin", `score ${fmt(e.score)}`);
      else toast(`${e.name} is already checked in`, "info", "", 2500);
      refreshPresent();
      refreshStatus();
      break;
    case "late_checkin":
      // A second look (decide-at-end or background rescan) named someone after they left.
      if (e.new_row) toast(`✓ ${e.name} checked in (late)`, "checkin",
                           `second look, ${fmt(e.delay_s, 1)} s after they passed`);
      else toast(`${e.name} seen again (second look)`, "info", "", 2500);
      refreshPresent();
      refreshStatus();
      break;
    case "disputed":
      toast(`Check ${e.name}`, "warn", `A later look matched ${e.candidate || "someone else"}. Flagged for review.`);
      refreshReviewCount();
      break;
    case "conflict":
      toast(`Two faces matched ${e.name}`, "warn", "Only one box gets the name. Sent to Review.");
      refreshReviewCount();
      break;
    case "track_end":
      if (e.status !== "confirmed") refreshReviewCount();
      break;
    case "enrolled":
      refreshStatus();
      break;
  }
}

// Read-only debug overlay: best score, runner-up, lead and state per track.
function renderDebug(msg) {
  if (!state.debug) return;
  const t = msg.timings_ms || {};
  $("#dbg-perf").textContent =
    `${msg.fps} fps · detect ${fmt(t.detect, 0)} ms · embed ${fmt(t.embed, 0)} ms (${t.embedded || 0})`;
  $("#dbg-rows").replaceChildren(...msg.tracks.map((tr) => el("tr", {},
    el("td", {}, tr.track_id),
    el("td", { class: `st-${tr.status}` }, tr.status),
    el("td", {}, tr.name || "–"),
    el("td", {}, fmt(tr.best)),
    el("td", {}, fmt(tr.runner_up)),
    el("td", {}, fmt(tr.lead)),
    el("td", {}, tr.votes),
    el("td", {}, tr.quality_ok ? fmt(tr.quality_score) : (tr.quality_reasons.join(", ") || "–")),
    el("td", {}, tr.resets))));
}

function setDebug(on) {
  state.debug = on;
  $("#debug").classList.toggle("hidden", !on);
  $("#debug-toggle").checked = on;
}

// ------------------------------------------------------------------ uploader

// One component for both "Add a person" (enroll) and "Who is this?" (identify).
function setupUploader(root) {
  const mode = root.dataset.mode;
  root.append($("#uploader-template").content.cloneNode(true));
  const drop = $(".drop", root), input = $("input[type=file]", root);
  const hint = $(".drop-hint", root), pick = $(".pick", root);
  const img = $(".pick-img img", root), boxLayer = $(".pick-img", root);
  const note = $(".pick-note", root), warnings = $(".warnings", root);
  const form = $(".enroll-form", root), nameInput = $(".name", root);
  const goBtn = $(".go", root), result = $(".identify-result", root);
  let file = null, analysis = null, selected = 0;

  function reset() {
    file = null; analysis = null;
    input.value = ""; nameInput.value = "";
    hint.classList.remove("hidden"); pick.classList.add("hidden");
    form.classList.add("hidden"); result.classList.add("hidden");
    drop.classList.remove("has-image");
    $$(".face-box", boxLayer).forEach((b) => b.remove());
  }

  function drawBoxes(faces, scale) {
    $$(".face-box", boxLayer).forEach((b) => b.remove());
    if (faces.length < 2 && mode === "enroll") return;  // nothing to choose
    // Position boxes in % so they follow the preview's displayed size.
    const W = analysis.width * scale, H = analysis.height * scale;
    faces.forEach((f, i) => {
      const [x0, y0, x1, y1] = f.bbox.map((v) => v * scale);
      const box = el("div", {
        class: `face-box ${i === selected ? "selected" : ""}`,
        style: `left:${100 * x0 / W}%;top:${100 * y0 / H}%;width:${100 * (x1 - x0) / W}%;height:${100 * (y1 - y0) / H}%`,
        title: `Face ${i + 1}`,
        onclick: (ev) => { ev.stopPropagation(); if (mode === "enroll") { selected = i; showFace(); } },
      });
      boxLayer.append(box);
    });
  }

  function showFace() {
    drawBoxes(analysis.faces, analysis.preview_scale);
    const n = analysis.faces.length;
    note.textContent = n > 1 ? `${n} faces found. Click the right one (the largest is picked by default).` : "";
    warnings.replaceChildren(...analysis.faces[selected].warnings.map((w) => el("li", {}, w)));
  }

  async function onFile(f) {
    if (!f) return;
    file = f;
    const fd = new FormData();
    fd.append("file", f);
    drop.classList.add("has-image");
    hint.classList.add("hidden");
    pick.classList.remove("hidden");
    note.textContent = "Looking for faces…";
    warnings.replaceChildren();
    img.removeAttribute("src");
    const r = await api(mode === "enroll" ? "/api/analyze" : "/api/identify", { method: "POST", body: fd });
    if (!r.ok) {
      const msg = r.body?.message || r.body?.detail || `Upload failed (${r.status})`;
      toast(msg, "error", "", 7000);
      reset();
      return;
    }
    analysis = r.body;
    selected = analysis.default_index;
    img.src = analysis.preview;
    if (mode === "enroll") {
      showFace();
      form.classList.remove("hidden");
      nameInput.focus();
    } else {
      drawBoxes(analysis.faces, analysis.preview_scale);
      showIdentify(analysis);
    }
  }

  function showIdentify(a) {
    note.textContent = `Roster: ${a.roster_size} people.`;
    result.classList.remove("hidden");
    result.replaceChildren(...a.results.map((m) => {
      const who = m.match
        ? el("div", { class: "who" }, `${m.match}`)
        : el("div", { class: "who none" }, a.roster_size === 0 ? "Nobody enrolled yet" : "Not recognized");
      const why = m.match
        ? `score ${fmt(m.best)}${m.runner_up !== null ? `, next ${fmt(m.runner_up)}` : ""}`
        : m.reason === "near_tie" ? `too close to call: ${m.top.map((t) => `${t.name} ${fmt(t.score)}`).join(" vs ")}`
        : m.best !== null ? `best ${m.top[0]?.name} at ${fmt(m.best)} (needs ${state.status?.t_abs})` : "";
      return el("div", { class: "match" }, el("img", { src: m.crop, alt: "face" }),
        el("div", {}, who, el("div", { class: "muted" }, why),
          m.warnings.length ? el("div", { class: "muted" }, m.warnings.join(" ")) : null));
    }), el("div", { class: "row end" }, el("button", { class: "btn ghost small", onclick: reset }, "Clear")));
  }

  async function submit(extra = {}) {
    const name = nameInput.value.trim();
    if (!name && !extra.add_to_person) { nameInput.focus(); toast("Type the person's name first.", "warn"); return; }
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", name);
    fd.append("face_index", String(selected));
    for (const [k, v] of Object.entries(extra)) fd.append(k, String(v));
    goBtn.disabled = true;
    const r = await api("/api/people", { method: "POST", body: fd });
    goBtn.disabled = false;
    if (r.status === 409) {
      const d = r.body.duplicate;
      const choice = await ask(r.body.message, [
        { label: "Cancel", value: "cancel" },
        { label: "New person anyway", value: "new" },
        { label: `Add photo to ${d.name}`, value: "add", primary: true },
      ]);
      if (choice === "add") return submit({ add_to_person: d.person_id });
      if (choice === "new") return submit({ allow_duplicate: true });
      return;
    }
    if (!r.ok) { toast(r.body?.message || `Enrollment failed (${r.status})`, "error"); return; }
    toast(`${r.body.name} enrolled`, "info",
      `${r.body.num_people} people on the roster. Step in front of the camera to check in.`);
    for (const w of r.body.warnings) toast(w, "warn", "", 7000);
    reset();
    refreshStatus();
    if (!$("#page-people").classList.contains("hidden")) loadPeople();
  }

  drop.addEventListener("click", () => { if (!file) input.click(); });
  input.addEventListener("click", (e) => e.stopPropagation());  // don't bubble back into drop
  input.addEventListener("change", () => onFile(input.files[0]));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault(); drop.classList.remove("over");
    onFile(e.dataTransfer.files[0]);
  });
  goBtn.addEventListener("click", (e) => { e.preventDefault(); submit(); });
  nameInput.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); submit(); } });
  $(".reset", root).addEventListener("click", reset);
}

// ------------------------------------------------------------------ live page

async function refreshPresent() {
  const r = await api("/api/attendance");
  if (!r.ok) return;
  const rows = r.body.rows.slice().reverse();  // newest first
  $("#present-count").textContent = rows.length;
  $("#present-list").replaceChildren(...(rows.length ? rows.map((row) => el("li", {},
    el("img", { src: row.thumbnail_url || "", alt: "" }),
    el("span", {}, row.name, row.flagged ? el("span", { class: "flag" }, " ⚑") : null),
    el("span", { class: "time" }, `${timeOf(row.first_seen)}${row.method === "manual" ? " (manual)" : row.method === "second_look" ? " (second look)" : ""}`)))
    : [el("li", { class: "muted" }, "Nobody yet.")]));
}

function loadLive() { refreshPresent(); refreshStatus(); }

// ------------------------------------------------------------------ people page

async function fetchPeople() {
  const r = await api("/api/people");
  state.people = r.ok ? r.body : [];
  return state.people;
}

async function loadPeople() {
  if (!state.status) await refreshStatus();   // the switches decide which buttons show
  const people = await fetchPeople();
  $("#people-count").textContent = people.length;
  const grid = $("#people-grid");
  if (!people.length) {
    grid.replaceChildren(el("p", { class: "muted" }, "No one enrolled yet. Add the first person with a photo."));
    return;
  }
  grid.replaceChildren(...people.map((p) => {
    const photoInput = el("input", { type: "file", accept: "image/*,.heic,.heif", hidden: true,
      onchange: async () => {
        const fd = new FormData();
        fd.append("file", photoInput.files[0]);
        const r = await api(`/api/people/${p.id}/photos`, { method: "POST", body: fd });
        if (r.ok) { toast(`Added a photo to ${p.name}`); loadPeople(); }
        else toast(r.body?.message || "Couldn't add the photo", "error");
      } });
    // Switch angled_enrollment: an extra photo with the head turned (~45 degrees) helps walk-bys.
    const angledOn = !!state.status?.switches?.angled_enrollment;
    const angledInput = el("input", { type: "file", accept: "image/*,.heic,.heif", hidden: true,
      onchange: async () => {
        const fd = new FormData();
        fd.append("file", angledInput.files[0]);
        fd.append("angled", "true");
        const r = await api(`/api/people/${p.id}/photos`, { method: "POST", body: fd });
        if (r.ok) { toast(`Added a turned-head photo to ${p.name}`); loadPeople(); }
        else toast(r.body?.message || "Couldn't add the photo", "error");
      } });
    return el("div", { class: "person" },
      el("img", { src: p.photo_url || "", alt: p.name }),
      el("div", { class: "name" }, p.name),
      el("div", { class: "meta" }, `${p.n_templates} photo${p.n_templates === 1 ? "" : "s"} · `,
        p.present ? el("span", { class: "present" }, "present today") : "not seen today"),
      el("div", { class: "btns" },
        p.present ? null : el("button", { class: "btn small", onclick: async () => {
          await api(`/api/attendance/${p.id}`, { method: "POST" }); toast(`${p.name} marked present`); loadPeople();
        } }, "Mark present"),
        el("button", { class: "btn small", onclick: () => photoInput.click() }, "Add photo"),
        angledOn ? el("button", { class: "btn small", title: "A photo with the head turned about 45 degrees",
          onclick: () => angledInput.click() }, "Add turned-head photo") : null,
        el("button", { class: "btn small", onclick: async () => {
          const name = prompt("New name", p.name);
          if (!name) return;
          await api(`/api/people/${p.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name }) });
          loadPeople();
        } }, "Rename"),
        el("button", { class: "btn small danger", onclick: async () => {
          const ok = await ask(`Delete ${p.name}? This removes their photos and attendance records.`,
            [{ label: "Cancel", value: "no" }, { label: "Delete", value: "yes", primary: true }]);
          if (ok !== "yes") return;
          await api(`/api/people/${p.id}`, { method: "DELETE" });
          toast(`${p.name} deleted`); loadPeople(); refreshStatus();
        } }, "Delete")),
      photoInput, angledInput);
  }));
}

async function enrollFromCamera(extra = {}) {
  const name = $("#cam-name").value.trim();
  if (!name && !extra.add_to_person) { $("#cam-name").focus(); toast("Type the person's name first.", "warn"); return; }
  $("#cam-btn").disabled = true;
  const r = await api("/api/people/from-camera", { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, ...extra }) });
  $("#cam-btn").disabled = false;
  if (r.status === 409) {
    const d = r.body.duplicate;
    const choice = await ask(r.body.message, [
      { label: "Cancel", value: "cancel" },
      { label: "New person anyway", value: "new" },
      { label: `Add photo to ${d.name}`, value: "add", primary: true },
    ]);
    if (choice === "add") return enrollFromCamera({ add_to_person: d.person_id });
    if (choice === "new") return enrollFromCamera({ allow_duplicate: true });
    return;
  }
  if (!r.ok) { toast(r.body?.message || `Snapshot failed (${r.status})`, "error"); return; }
  toast(`${r.body.name} enrolled from the camera`, "info");
  for (const w of r.body.warnings) toast(w, "warn", "", 7000);
  $("#cam-name").value = "";
  loadPeople(); refreshStatus();
}

// ------------------------------------------------------------------ attendance page

async function loadAttendance(meetingId) {
  const q = meetingId ? `?meeting_id=${meetingId}` : "";
  const [r, people] = await Promise.all([api(`/api/attendance${q}`), fetchPeople()]);
  if (!r.ok) return;
  const { meeting_id, meetings, rows } = r.body;
  const sel = $("#meeting-select");
  sel.replaceChildren(...meetings.map((m) =>
    el("option", { value: m.id, selected: m.id === meeting_id }, `${m.date} (${m.n_present} present)`)));
  sel.onchange = () => loadAttendance(Number(sel.value));
  $("#csv-link").href = `/api/attendance.csv?meeting_id=${meeting_id}`;

  const present = new Set(rows.map((x) => x.person_id));
  $("#mark-person").replaceChildren(...people.filter((p) => !present.has(p.id))
    .map((p) => el("option", { value: p.id }, p.name)));
  $("#mark-btn").onclick = async () => {
    const pid = $("#mark-person").value;
    if (!pid) return;
    await api(`/api/attendance/${pid}`, { method: "POST" });
    loadAttendance(meeting_id);
  };

  $("#attendance-empty").classList.toggle("hidden", rows.length > 0);
  $("#attendance-rows").replaceChildren(...rows.map((row) => {
    const reassign = el("select", { class: "small" },
      el("option", { value: "" }, "Wrong person? Move to…"),
      ...people.filter((p) => p.id !== row.person_id).map((p) => el("option", { value: p.id }, p.name)));
    reassign.onchange = async () => {
      if (!reassign.value) return;
      await api(`/api/attendance/${row.person_id}/reassign?meeting_id=${meeting_id}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ to_person_id: Number(reassign.value) }) });
      loadAttendance(meeting_id);
    };
    return el("tr", {},
      el("td", {}, row.thumbnail_url ? el("img", { src: row.thumbnail_url, alt: "" }) : null),
      el("td", {}, row.name, row.flagged ? el("div", { class: "flag" }, "⚑ a later look disagreed") : null),
      el("td", {}, timeOf(row.first_seen)),
      el("td", {}, timeOf(row.last_seen)),
      el("td", {}, fmt(row.best_score)),
      el("td", {}, row.method),
      el("td", {}, el("div", { class: "row" }, reassign,
        el("button", { class: "btn small danger", onclick: async () => {
          await api(`/api/attendance/${row.person_id}?meeting_id=${meeting_id}`, { method: "DELETE" });
          loadAttendance(meeting_id);
        } }, "Remove"))));
  }));
}

// ------------------------------------------------------------------ review page

async function refreshReviewCount() {
  const r = await api("/api/sightings");
  if (!r.ok) return [];
  const todo = r.body.filter((s) => s.kind !== "confirmed");
  const badge = $("#review-count");
  badge.textContent = todo.length;
  badge.classList.toggle("hidden", todo.length === 0);
  return todo;
}

async function loadReview() {
  if (!state.status) await refreshStatus();
  const [todo, people] = await Promise.all([refreshReviewCount(), fetchPeople()]);
  $("#review-empty").classList.toggle("hidden", todo.length > 0);
  $("#review-dismiss-all").classList.toggle("hidden", todo.length === 0);
  $("#review-dismiss-all").onclick = async () => {
    const ok = await ask(`Dismiss all ${todo.length} faces? Nothing is added to the gallery.`,
      [{ label: "Cancel", value: "no" }, { label: "Dismiss all", value: "yes", primary: true }]);
    if (ok !== "yes") return;
    await Promise.all(todo.map((s) => api(`/api/sightings/${s.id}/dismiss`, { method: "POST" })));
    loadReview();
  };
  $("#review-list").replaceChildren(...todo.map((s) => {
    // No person is pre-selected: adding a crop to the wrong person would
    // attach a stranger's face to their name for every future meeting.
    const walkBy = !!state.status?.switches?.angled_enrollment;
    const addBtn = el("button", { class: "btn small", disabled: true },
      walkBy ? "Add this walk-by crop to them" : "Add this crop to them");
    const who = el("select", { onchange: () => { addBtn.disabled = !who.value; } },
      el("option", { value: "" }, "Choose person…"),
      ...people.map((p) => el("option", { value: p.id }, p.name)));
    const newName = el("input", { type: "text", placeholder: "New person's name" });
    const label = { unknown: "Unknown face", disputed: `Re-check disagreed: looked like ${s.name || "?"}`,
      conflict: `Second face matching ${s.name || "?"}` }[s.kind] || s.kind;
    const post = async (path, body) => {
      const r = await api(`/api/sightings/${s.id}/${path}`, { method: "POST",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
      if (!r.ok) toast(r.body?.message || r.body?.detail || "Failed", "error");
      loadReview(); refreshStatus();
      return r.ok;
    };
    addBtn.onclick = async () => {
      const name = who.selectedOptions[0]?.textContent;
      if (await post("add-to-person", { person_id: Number(who.value) })) toast(`Added this crop to ${name}`);
    };
    return el("div", { class: "sighting" },
      el("img", { src: s.crop_url || "", alt: "face" }),
      el("div", { class: "body" },
        el("div", { class: `kind ${s.kind}` }, label),
        el("div", { class: "muted" }, `${s.ts.replace("T", " ")} · best score ${fmt(s.score)}`),
        people.length ? el("div", { class: "row" }, who, addBtn) : null,
        el("div", { class: "row" }, newName,
          el("button", { class: "btn small", onclick: () => {
            if (!newName.value.trim()) return newName.focus();
            post("enroll", { name: newName.value.trim() });
          } }, "Enroll")),
        el("div", { class: "row" }, el("button", { class: "btn small ghost", onclick: () => post("dismiss") }, "Dismiss"))));
  }));
}

// ------------------------------------------------------------------ start

$$(".uploader").forEach(setupUploader);
$("#debug-toggle").addEventListener("change", (e) => setDebug(e.target.checked));
$("#cam-btn").addEventListener("click", () => enrollFromCamera());
$("#cam-name").addEventListener("keydown", (e) => { if (e.key === "Enter") enrollFromCamera(); });
document.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() === "d" && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) {
    setDebug(!state.debug);
  }
});
connectEvents();
route();
refreshReviewCount();
setInterval(refreshStatus, 3000);
