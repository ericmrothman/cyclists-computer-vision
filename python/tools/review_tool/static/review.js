// Per-crossing review tool frontend (docs/SPEC.md §2.7.3, 2026-07-25
// redesign; button-group/hotkey usability overhaul 2026-07-26) — plain
// vanilla JS, no build step, matching tools/profile_editor's own
// approach.
//
// Keeps one in-memory list of rows (either just
// `review_status=="pending"`, or every row if "Show all" is checked) and
// a `currentIndex` into it. Confirming a row removes it from the list (in
// pending mode — a reviewed row is by definition no longer pending) and
// immediately advances to whatever now sits at the same index, so a
// reviewer never has to click "next" after every single decision — the
// auto-advance §2.7.3 calls for.
//
// Every row's direction/phone_flag/bike_type controls are pre-populated
// from the algorithm's own guess (already sitting in that events.csv
// row) and are directly EDITABLE — a reviewer fixing a wrong guess
// corrects it right there rather than rejecting the whole row. Confirm
// always saves whatever the controls currently show, whether or not
// anything was touched.
//
// 2026-07-26 usability pass: the old <select>/<checkbox> controls were
// replaced with clickable BUTTON GROUPS (one button per option) so
// setting direction/phone_flag/bike_type is always exactly one click,
// not "open dropdown, scan, click." Every option also carries a single-
// key hotkey (shown as a badge on the button and listed in the
// "Keyboard shortcuts" legend), so a reviewer who's memorized the layout
// never has to touch the mouse at all — see KEY LAYOUT below.
//
// 2026-07-29 active phone-evidence marking (§2.4.1, §2.7.3): setting
// phone_flag to "phone" is no longer a single click. The reviewer also
// scrubs to the frame where the phone use is CLEAREST and marks it (m),
// and that clip timestamp is saved into `phone_evidence_times` — an anchor
// the phone-classifier dataset builder samples its positive training
// frames around. This replaced an earlier passive design that just read
// whatever `currentTime` the looping clip happened to be showing at
// Confirm: that timestamp was essentially arbitrary, which is worthless
// as a training anchor. Confirm refuses a "phone" row with nothing
// marked, so no positive can reach the CSV without one.
//
// 2026-07-30 glanceability pass, two parts. Every bike_type option gained a
// COLOUR — a dot on its button always, the fill when selected — and the two
// Citi Bike blues are sampled from the reviewed crops rather than picked (see
// review.css, which owns the whole palette; there is no colour table in this
// file). And the current selections are mirrored onto the clip itself as a
// LIVE READOUT (renderLiveOverlay below).
//
// Both address the same thing: because every option has a hotkey, a practised
// reviewer sets these fields without looking at them, so the controls spend
// their time being READ rather than pressed — and reading them meant looking
// away from the rider and back on every single row. The readout answers that
// without moving the controls, which stay where they've always been. It also
// surfaces `bike_type_pred`/`phone_flag_pred` on rows where the reviewer has
// overridden the model, which is the one case where what the model thought is
// no longer visible anywhere on screen.
//
// MULTIPLE moments can be marked per crossing (shift+M clears them all
// and starts over). Worth doing when the phone use LOOKS different at
// each — raised to the ear, down at the bars, re-raised at a new angle —
// because that's pose diversity a classifier can learn from. Marking the
// same instant twice is not: marks landing within one sampling window of
// each other are collapsed, here and again server-side, since their
// training windows would overlap anyway.

// ---- KEY LAYOUT --------------------------------------------------------
// direction:   q = blank/counting-only, w = correct, e = wrong
// phone_flag:  z = no phone,            x = phone
// bike_type:   1 = (unset), 2..7 = each config.BIKE_TYPE_CLASSES entry,
//              in the order /api/meta returns them
// global:      Enter or c = confirm, u = undo last confirm,
//              ← / → = prev / next row
// clip:        space = play/pause, , / . = step one frame back/forward,
//              m = mark phone moment, shift+M = clear all marks
// -------------------------------------------------------------------------

// Seek step for the , / . keys. 1/30s is one frame at 30fps and a
// sub-frame nudge at anything higher — small enough to land on a specific
// frame, big enough that holding the key actually moves.
const FRAME_STEP_SEC = 1 / 30;

// Decimal places the marked timestamps are sent at — must match app.py's
// _EVIDENCE_TIME_DECIMALS so what the reviewer sees on screen is exactly
// what lands in the CSV. Displayed at 2dp, which is plenty to tell marks
// apart by eye without the label turning into a wall of digits.
const EVIDENCE_TIME_DECIMALS = 3;
const EVIDENCE_TIME_DISPLAY_DECIMALS = 2;

// Separator used inside the phone_evidence_times CSV cell — matches
// app.py's _EVIDENCE_TIME_SEP. Only needed for READING a row back (saves
// send a real JSON array).
const EVIDENCE_TIME_SEP = ";";

const DIRECTION_OPTIONS = [
  { value: "", label: "blank", key: "q", tone: "neutral" },
  { value: "correct", label: "correct", key: "w", tone: "good" },
  { value: "wrong", label: "wrong", key: "e", tone: "bad" },
];

const PHONE_OPTIONS = [
  { value: false, label: "no phone", key: "z", tone: "good" },
  { value: true, label: "phone", key: "x", tone: "bad" },
];

// Digits reserved for the bike_type group — built dynamically once
// /api/meta resolves (state.bikeTypeOptions below), since the class list
// itself lives in config.py, not here.
const BIKE_TYPE_KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9"];

const state = {
  rows: [],
  currentIndex: 0,
  showAll: false,
  bikeTypeOptions: [],
  // Phone-evidence marking limits, from /api/meta (config.py owns them —
  // see loadMeta). Defaults match config.py's own so the UI still behaves
  // sanely if a keystroke lands before that fetch resolves.
  phoneEvidenceMaxMarks: 5,
  phoneEvidenceWindowSec: 1.0,
  // The crossing/judgment window (§2.4's at-the-crossing policy) + where
  // the crossing nominally sits in a clip, from /api/meta — drives the
  // clip timeline's highlighted window and the out-of-window mark
  // warning. Defaults match config.py's own, same as above.
  phoneJudgeWindowBeforeSec: 1.0,
  phoneJudgeWindowAfterSec: 1.0,
  clipSecondsBefore: 3.0,
  // The reviewer's in-progress (not-yet-saved) edits for the CURRENT row
  // — separate from the row data itself so button clicks can update the
  // UI instantly without a round trip.
  editValues: { direction: "", phoneFlag: false, bikeType: "" },
  // Active phone-evidence marking (docs/SPEC.md §2.4.1, §2.7.3): the
  // clip timestamps the reviewer explicitly marked as the clearest
  // phone-use frames for the CURRENT row, via "Mark phone moment" (key
  // m), ascending. Reset on every row render -- seeded from that row's
  // existing phone_evidence_times if it has any, else empty -- and
  // emptied when phone_flag is switched back to False or on shift+M.
  // Confirm refuses to save a phone_flag=True row while this is empty, so
  // a positive can never end up with no training anchor.
  markedPhoneTimes: [],
  // Single-key hotkey -> handler, rebuilt once bike_type options are
  // known (see loadMeta). Defaults to {} so early keystrokes (before
  // /api/meta resolves) are simply no-ops rather than errors.
  keymap: {},
  // event_id of the row most recently confirmed, for the one-shot
  // "Undo last confirm" action. Cleared once used or once the reviewer
  // moves on to confirming something else.
  lastConfirmedEventId: null,
  // Whether the live readout is drawn over the clip (key h). Persisted, like
  // the reviewer name — it's a standing preference about your own screen, not
  // something to re-set every launch. Real value read in init().
  overlayVisible: true,
  // Which field the accuracy strip is scoring. Persisted for the same reason.
  // bike_type by default: it's the one with a trained model today, so it's the
  // one with anything to show.
  accuracyField: "bike_type",
};

const el = {
  reviewerName: document.getElementById("reviewer-name"),
  showAllToggle: document.getElementById("show-all-toggle"),
  pendingCount: document.getElementById("pending-count"),
  emptyState: document.getElementById("empty-state"),
  reviewCard: document.getElementById("review-card"),
  clipPlayer: document.getElementById("clip-player"),
  clipError: document.getElementById("clip-error"),
  clipTimeline: document.getElementById("clip-timeline"),
  timelineWindow: document.getElementById("timeline-window"),
  timelinePlayhead: document.getElementById("timeline-playhead"),
  cropStill: document.getElementById("crop-still"),
  videoFrame: document.getElementById("video-frame"),
  liveOverlay: document.getElementById("live-overlay"),
  accuracyStrip: document.getElementById("accuracy-strip"),
  accuracyHeadline: document.getElementById("accuracy-headline"),
  accuracyTabs: document.getElementById("accuracy-tabs"),
  accuracyPanels: document.getElementById("accuracy-panels"),
  accuracyMatrix: document.getElementById("accuracy-matrix"),
  accuracyPerClass: document.getElementById("accuracy-per-class"),
  accuracyDisagreements: document.getElementById("accuracy-disagreements"),
  accuracyCoverage: document.getElementById("accuracy-coverage"),
  queuePosition: document.getElementById("queue-position"),
  errorBanner: document.getElementById("error-banner"),
  keyLegendList: document.getElementById("key-legend-list"),
  fields: {
    eventId: document.getElementById("f-event-id"),
    videoSource: document.getElementById("f-video-source"),
    bikeId: document.getElementById("f-bike-id"),
    claimedByLine: document.getElementById("f-claimed-by-line"),
    crossedTime: document.getElementById("f-crossed-time"),
    phoneModel: document.getElementById("f-phone-model"),
    status: document.getElementById("f-status"),
    reviewedBy: document.getElementById("f-reviewed-by"),
    reviewedAt: document.getElementById("f-reviewed-at"),
  },
  groups: {
    direction: document.getElementById("group-direction"),
    phoneFlag: document.getElementById("group-phone-flag"),
    markPhone: document.getElementById("group-mark-phone"),
    bikeType: document.getElementById("group-bike-type"),
  },
  buttons: {
    confirm: document.getElementById("btn-confirm"),
    undo: document.getElementById("btn-undo"),
    prev: document.getElementById("btn-prev"),
    next: document.getElementById("btn-next"),
    markPhoneMoment: document.getElementById("btn-mark-phone-moment"),
  },
  markedPhoneTimeLabel: document.getElementById("marked-phone-time-label"),
};

// Reviewer name persisted across sessions/page reloads in localStorage —
// avoids re-typing it every single launch of the tool.
el.reviewerName.value = localStorage.getItem("reviewTool.reviewerName") || "";
el.reviewerName.addEventListener("input", () => {
  localStorage.setItem("reviewTool.reviewerName", el.reviewerName.value);
});

function showError(message) {
  el.errorBanner.textContent = message;
  el.errorBanner.style.display = message ? "block" : "none";
}

// ---- Button-group rendering --------------------------------------------

function buildButtonGroup(container, options, onSelect) {
  container.innerHTML = "";
  options.forEach((opt) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "opt-btn";
    btn.dataset.tone = opt.tone || "neutral";
    // `bikeType` is set only on the bike_type options (see loadMeta). It
    // hands the class name to CSS, which owns the colour — review.css maps
    // each one to a --bike-color used both by the dot below and by the
    // button's fill when selected. Any class without a rule there still
    // renders; it just falls back to a grey dot and its data-tone fill.
    const swatch = opt.bikeType === undefined
      ? ""
      : '<span class="opt-swatch"></span>';
    if (opt.bikeType !== undefined) btn.dataset.bikeType = opt.bikeType;
    btn.innerHTML =
      `<span class="key-badge">${opt.key.toUpperCase()}</span>` +
      swatch +
      `<span class="opt-label">${opt.label}</span>`;
    btn.addEventListener("click", () => onSelect(opt.value));
    container.appendChild(btn);
  });
}

function setSelected(container, options, currentValue) {
  const buttons = container.querySelectorAll(".opt-btn");
  options.forEach((opt, i) => {
    if (buttons[i]) {
      buttons[i].classList.toggle("selected", opt.value === currentValue);
    }
  });
}

function refreshHighlights() {
  setSelected(el.groups.direction, DIRECTION_OPTIONS, state.editValues.direction);
  setSelected(el.groups.phoneFlag, PHONE_OPTIONS, state.editValues.phoneFlag);
  setSelected(el.groups.bikeType, state.bikeTypeOptions, state.editValues.bikeType);
  renderLiveOverlay();
  renderMarkedPhoneTimes();
}

// ---- Live readout over the clip ----------------------------------------
//
// Mirrors the current selections onto the video itself. Purely a readout —
// the controls stay in the info pane; this takes no clicks and is not
// focusable (see .live-overlay's pointer-events: none). It's here because the
// option hotkeys mean a practised reviewer sets fields without looking, and
// then the only thing they want from the panel is confirmation of what's
// selected — which is one glance away from the rider now instead of across
// the card.
//
// Chips carry the same data-tone / data-bike-type attributes the buttons do,
// so the colours resolve from the exact same CSS rules. There is deliberately
// no colour table in this file.

function chip(className, text, attrs, withSwatch) {
  const node = document.createElement("div");
  node.className = className;
  Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, v));
  if (withSwatch) {
    const dot = document.createElement("span");
    dot.className = "opt-swatch";
    node.appendChild(dot);
  }
  node.appendChild(document.createTextNode(text));
  return node;
}

function optionFor(options, value) {
  return options.find((o) => o.value === value) || null;
}

function renderLiveOverlay() {
  const box = el.liveOverlay;
  box.innerHTML = "";
  const row = currentRow();
  if (!row) return;

  const direction = optionFor(DIRECTION_OPTIONS, state.editValues.direction);
  const phone = optionFor(PHONE_OPTIONS, state.editValues.phoneFlag);
  const bike = optionFor(state.bikeTypeOptions, state.editValues.bikeType);

  // Direction "blank" is the counting-only case rather than a missing answer,
  // so it's labelled as such here — "blank" reads like nothing was set.
  if (direction) {
    const label = direction.value === "" ? "no direction" : direction.label;
    box.appendChild(chip("live-chip", label, { "data-tone": direction.tone }));
  }
  if (phone) {
    box.appendChild(chip("live-chip", phone.label, { "data-tone": phone.tone }));
  }
  if (bike) {
    const attrs = bike.bikeType === undefined
      ? { "data-tone": bike.tone }
      : { "data-bike-type": bike.bikeType };
    box.appendChild(chip("live-chip", bike.label, attrs, bike.bikeType !== undefined));
  }

  // What the MODEL said, shown only where the reviewer has since changed it.
  // bike_type_pred / phone_flag_pred are written once by the pipeline and are
  // never overwritten by a save (docs/SPEC.md §3, §5.3), which is exactly what
  // makes this possible — the prefill survives being corrected. On an
  // untouched row current == pred, so nothing renders; the line appearing is
  // therefore precisely the statement "you are overriding the model here."
  // A blank pred (a row processed before that column existed, or before any
  // model of that kind was trained) renders nothing rather than an empty chip.
  const bikePred = (row.bike_type_pred || "").trim();
  if (bikePred && bikePred !== state.editValues.bikeType) {
    box.appendChild(chip("live-model", `model: ${bikePred}`,
      { "data-bike-type": bikePred }, true));
  }

  const phonePredRaw = (row.phone_flag_pred || "").trim();
  if (phonePredRaw) {
    const phonePred = isTruthyBoolString(phonePredRaw);
    if (phonePred !== state.editValues.phoneFlag) {
      const predOption = optionFor(PHONE_OPTIONS, phonePred);
      // The probability rides along on the override chip: overriding a
      // 0.97 and overriding a 0.51 are different acts, and the reviewer
      // deciding which is happening shouldn't have to look away.
      const prob = formatPhoneProb(row.phone_flag_prob);
      const suffix = prob ? ` (${prob})` : "";
      box.appendChild(chip(
        "live-model", `model: ${predOption ? predOption.label : phonePredRaw}${suffix}`,
      ));
    }
  }
}

function formatPhoneModelField(row) {
  /* The "model phone" context field: `phone 0.97 — phone_classifier_v1`.
     Keyed off phone_flag_source, not phone_flag_pred: a populated source
     is the contract for "a model genuinely judged this crossing" (§6.1 —
     events.py's apply_phone_prediction), while flag alone can't be told
     apart from its False default. */
  const source = (row.phone_flag_source || "").trim();
  if (!source) return "—";
  const pred = isTruthyBoolString(row.phone_flag_pred);
  const option = optionFor(PHONE_OPTIONS, pred);
  const label = option ? option.label : String(row.phone_flag_pred);
  const prob = formatPhoneProb(row.phone_flag_prob);
  const version = source.replace(/^model:/, "");
  return `${label}${prob ? ` ${prob}` : ""} — ${version}`;
}

function formatPhoneProb(raw) {
  /* "0.9731" -> "0.97"; blank/junk -> "" (render nothing rather than a
     fake number). Two decimals: the threshold table is read at that
     granularity, more digits is noise. */
  const prob = Number((raw || "").trim());
  return Number.isFinite(prob) && String(raw).trim() !== "" ? prob.toFixed(2) : "";
}

// ---- Live model-vs-reviewer accuracy (docs/SPEC.md §5.3) ----------------
//
// Reads /api/accuracy, which is a thin wrapper over vision/reviewed_accuracy.py
// — the same module training/evaluate_reviewed_slice.py calls. Everything
// numeric is computed there; this file only lays it out. No metric is
// recalculated here, deliberately: two implementations of "precision" that
// disagree is exactly the failure this project has avoided elsewhere by
// importing shared definitions rather than redeclaring them.
//
// Refreshed after every Confirm and Undo, which is what makes it live — the
// slice it scores grows by one row each time you decide something.

// Long snake_case class names don't fit a matrix axis. Shortened for the
// headers only; the full name stays in each cell's tooltip, and the colour
// dot ties the row back to its button.
const CLASS_ABBREV = {
  electric_citibike: "e-citi",
  regular_citibike: "citi",
  other_ebike: "e-other",
  other_road_bike: "road",
  scooter: "scoot",
  unsure: "unsure",
  true: "phone",
  false: "no phone",
};

function abbreviate(label) {
  return CLASS_ABBREV[label] || label;
}

function pct(value) {
  return `${(100 * value).toFixed(1)}%`;
}

// A label is only a bike type when it's one of the bike-type classes — the
// phone matrix uses "true"/"false", which must not pick up a bike colour.
function bikeTypeAttrs(label) {
  return state.bikeTypeOptions.some((o) => o.bikeType === label)
    ? { "data-bike-type": label }
    : {};
}

function renderConfusionMatrix(metrics) {
  const labels = metrics.labels || [];
  const cm = metrics.confusion_matrix || [];
  const grid = document.createElement("div");
  grid.className = "cm-grid";
  grid.style.gridTemplateColumns = `auto repeat(${labels.length}, auto)`;

  const corner = document.createElement("div");
  corner.className = "cm-corner";
  // Spelled out because a confusion matrix read the wrong way round inverts
  // every conclusion drawn from it, and which axis is which is not guessable.
  corner.textContent = "true \\ pred";
  corner.title = "Rows: what the reviewer said. Columns: what the model predicted.";
  grid.appendChild(corner);

  labels.forEach((label) => {
    const head = chip("cm-head col", abbreviate(label), bikeTypeAttrs(label));
    head.title = `predicted ${label}`;
    grid.appendChild(head);
  });

  labels.forEach((rowLabel, i) => {
    const head = chip("cm-head row", abbreviate(rowLabel), bikeTypeAttrs(rowLabel), true);
    head.title = `reviewer said ${rowLabel}`;
    grid.appendChild(head);

    labels.forEach((colLabel, j) => {
      const count = (cm[i] || [])[j] || 0;
      const classes = ["cm-cell"];
      if (count) classes.push("has-count");
      if (i === j) classes.push("diagonal");
      else if (count) classes.push("miss");
      const cell = document.createElement("div");
      cell.className = classes.join(" ");
      cell.textContent = count;
      cell.title = count
        ? `${count} reviewed as ${rowLabel}, predicted ${colLabel}`
        : `none reviewed as ${rowLabel} and predicted ${colLabel}`;
      grid.appendChild(cell);
    });
  });

  return grid;
}

function renderPerClassTable(metrics) {
  const table = document.createElement("table");
  table.className = "accuracy-table";
  table.innerHTML =
    "<thead><tr><th>class</th><th>prec</th><th>rec</th><th>F1</th><th>n</th></tr></thead>";
  const body = document.createElement("tbody");

  (metrics.labels || []).forEach((label) => {
    const stats = (metrics.per_class || {})[label] || {};
    const tr = document.createElement("tr");
    // A class the model never gets right is the most actionable line in the
    // panel — flagged only when it has examples, since an all-zero row with no
    // support means "not seen yet", not "failing".
    if (stats.support > 0 && stats.f1 === 0) tr.className = "zero-score";

    const name = document.createElement("td");
    const attrs = bikeTypeAttrs(label);
    Object.entries(attrs).forEach(([k, v]) => name.setAttribute(k, v));
    if (Object.keys(attrs).length) {
      const dot = document.createElement("span");
      dot.className = "opt-swatch";
      name.appendChild(dot);
    }
    name.appendChild(document.createTextNode(label));
    tr.appendChild(name);

    [stats.precision, stats.recall, stats.f1].forEach((value) => {
      const td = document.createElement("td");
      td.textContent = Number.isFinite(value) ? value.toFixed(2) : "—";
      tr.appendChild(td);
    });
    const support = document.createElement("td");
    support.textContent = stats.support === undefined ? "—" : stats.support;
    tr.appendChild(support);

    body.appendChild(tr);
  });

  table.appendChild(body);
  return table;
}

function renderDisagreements(metrics) {
  const box = document.createElement("div");
  const misses = (metrics.disagreements || []).slice(0, 6);
  if (!misses.length) {
    const none = document.createElement("div");
    none.className = "accuracy-coverage";
    none.textContent = metrics.n_pairs
      ? "No disagreements — the model matched the reviewer on every scored row."
      : "Nothing scored yet.";
    box.appendChild(none);
    return box;
  }
  misses.forEach((miss) => {
    const line = document.createElement("div");
    line.className = "accuracy-miss";
    // Read as "the model said X where you said Y" — predicted first, because
    // that's the thing being judged.
    const predicted = chip("", abbreviate(miss.predicted), bikeTypeAttrs(miss.predicted), true);
    const arrow = document.createElement("span");
    arrow.className = "arrow";
    arrow.textContent = "→";
    const actual = chip("", abbreviate(miss.actual), bikeTypeAttrs(miss.actual), true);
    const count = document.createElement("span");
    count.textContent = ` ×${miss.count}`;
    line.append(predicted, arrow, actual, count);
    line.title = `predicted ${miss.predicted}, reviewer said ${miss.actual} (${miss.count})`;
    box.appendChild(line);
  });
  return box;
}

function renderAccuracy(metrics) {
  const headline = el.accuracyHeadline;
  headline.innerHTML = "";
  el.accuracyMatrix.innerHTML = "";
  el.accuracyPerClass.innerHTML = "";
  el.accuracyDisagreements.innerHTML = "";
  el.accuracyCoverage.textContent = "";

  el.accuracyPanels.classList.toggle("is-empty", !metrics.n_pairs);

  if (!metrics.n_pairs) {
    // The normal state for a field whose model hasn't been trained yet
    // (phone_flag today) — say WHY there's nothing rather than showing an
    // empty matrix, which would read as "the model got everything wrong."
    const excluded = metrics.excluded || {};
    headline.textContent = "not scored yet";
    const why = document.createElement("div");
    why.className = "accuracy-empty";
    why.textContent = excluded.no_prediction
      ? `${excluded.no_prediction} reviewed rows carry no ${metrics.field} prediction — ` +
        "either they were reviewed before that column existed, or no model of that " +
        "kind has been trained yet. This fills in as new crossings are processed."
      : `No reviewed rows to score ${metrics.field} against yet.`;
    el.accuracyMatrix.appendChild(why);
    return;
  }

  const figure = document.createElement("span");
  figure.className = "accuracy-figure";
  figure.textContent = pct(metrics.accuracy);
  headline.appendChild(figure);
  headline.appendChild(document.createTextNode(
    ` agreement · ${metrics.n_pairs} scored · ${pct(metrics.coverage)} of reviewed`
  ));

  el.accuracyMatrix.appendChild(renderConfusionMatrix(metrics));
  el.accuracyPerClass.appendChild(renderPerClassTable(metrics));
  el.accuracyDisagreements.appendChild(renderDisagreements(metrics));

  // Coverage is reported as a first-class number, not a footnote: a high
  // agreement rate over a small slice is not evidence of much, and the
  // excluded counts are the only way to see which of those you're looking at.
  const excluded = metrics.excluded || {};
  el.accuracyCoverage.textContent =
    `Excluded: ${excluded.no_prediction || 0} reviewed rows with no prediction, ` +
    `${excluded.non_answer || 0} answered blank or "unsure" ` +
    `(not a claim to score against). ${excluded.unreviewed || 0} still pending.`;
}

async function refreshAccuracy() {
  try {
    const res = await fetch(`/api/accuracy?field=${encodeURIComponent(state.accuracyField)}`);
    const data = await res.json();
    if (!res.ok) return;
    if (data.fields && data.fields.length) renderAccuracyTabs(data.fields);
    renderAccuracy(data);
  } catch (e) {
    // Leave the last numbers up rather than blanking the strip — a momentary
    // fetch failure says nothing about the model's accuracy.
  }
}

function renderAccuracyTabs(fields) {
  const box = el.accuracyTabs;
  box.innerHTML = "";
  fields.forEach((field) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "accuracy-tab" + (field === state.accuracyField ? " selected" : "");
    btn.textContent = field;
    btn.addEventListener("click", () => {
      state.accuracyField = field;
      localStorage.setItem("reviewTool.accuracyField", field);
      refreshAccuracy();
    });
    box.appendChild(btn);
  });
}

// ---- Anchoring the overlay to the PICTURE, not the pane -----------------
//
// The clip is `object-fit: contain` in a pane whose aspect ratio it almost
// never matches (clips are roughly 4:3, the pane is as tall as the viewport),
// so it renders letterboxed with black bands on two sides. Anything
// positioned against the pane therefore sits in a band rather than on the
// image — which is where the chips and the still crop used to be.
//
// There's no CSS way to select the rendered content box of a contain-fitted
// video, so compute it: the browser scales by whichever axis binds first and
// centres the result. `.video-frame` is then stretched to exactly that, and
// everything that should hug the picture is positioned inside it.

function positionVideoFrame() {
  const video = el.clipPlayer;
  const pane = video.parentElement;
  const paneRect = pane.getBoundingClientRect();
  const videoRect = video.getBoundingClientRect();

  // Offset of the video ELEMENT within the pane (0 in the current layout,
  // but measured rather than assumed so a padding change can't silently
  // shift the overlay off the picture).
  let left = videoRect.left - paneRect.left;
  let top = videoRect.top - paneRect.top;
  let width = videoRect.width;
  let height = videoRect.height;

  const nativeW = video.videoWidth;
  const nativeH = video.videoHeight;
  // No metadata yet, or no playable clip at all: fall back to the element box
  // so the readout still appears rather than collapsing to nothing.
  if (nativeW && nativeH && width && height) {
    const scale = Math.min(width / nativeW, height / nativeH);
    const shownW = nativeW * scale;
    const shownH = nativeH * scale;
    left += (width - shownW) / 2;
    top += (height - shownH) / 2;
    width = shownW;
    height = shownH;
  }

  const frame = el.videoFrame.style;
  frame.left = `${Math.round(left)}px`;
  frame.top = `${Math.round(top)}px`;
  frame.width = `${Math.round(width)}px`;
  frame.height = `${Math.round(height)}px`;
}

function setOverlayVisible(visible) {
  state.overlayVisible = visible;
  el.liveOverlay.classList.toggle("is-hidden", !visible);
  localStorage.setItem("reviewTool.overlayVisible", visible ? "1" : "0");
}

// ---- Phone-evidence marking (docs/SPEC.md §2.4.1, §2.7.3) --------------

function renderMarkedPhoneTimes() {
  // The whole row only exists for positives — any frame of a rider not
  // using a phone is already a valid negative, so a False row has nothing
  // to anchor and shouldn't be nagged about it.
  const needsMark = state.editValues.phoneFlag === true;
  // A class rather than an inline `display`, so the stylesheet keeps ownership
  // of what layout this group takes when it IS shown — an inline value here
  // would silently win over .field-group and have to be kept in sync with it.
  el.groups.markPhone.classList.toggle("is-hidden", !needsMark);
  if (!needsMark) return;

  const marks = state.markedPhoneTimes;
  if (marks.length === 0) {
    el.markedPhoneTimeLabel.textContent = "not marked yet — press m";
    el.markedPhoneTimeLabel.className = "marked-time unmarked";
  } else {
    const listed = marks.map((t) => `${t.toFixed(EVIDENCE_TIME_DISPLAY_DECIMALS)}s`).join(", ");
    const full = marks.length >= state.phoneEvidenceMaxMarks ? " (max)" : "";
    el.markedPhoneTimeLabel.textContent = `marked @ ${listed}${full}`;
    el.markedPhoneTimeLabel.className = "marked-time marked";
  }
  el.buttons.markPhoneMoment.disabled = marks.length >= state.phoneEvidenceMaxMarks;
  // Marks double as ticks on the clip timeline — keep them in sync.
  renderClipTimeline();
}

// ---- Clip timeline: the crossing window made visible --------------------
// (docs/SPEC.md §2.4's at-the-crossing policy, §2.7.3.) The native <video>
// scrubber can't show which stretch of the clip the pipeline actually
// judges, so this strip draws it: highlighted window, one tick per mark
// (dimmed when outside the window), a playhead, click to seek.

function crossingWindowInClip() {
  /* Mirror of vision/phone_dataset.py's crossing_window_in_clip: the
     crossing sits CLIP_SECONDS_BEFORE into the clip, except when the
     crossing happened within the video's first seconds and the clip's
     before-side is truncated — min() resolves exactly that. Null when
     there's no playable clip to place a window on. */
  const row = currentRow();
  const duration = el.clipPlayer.duration;
  if (!row || !Number.isFinite(duration) || duration <= 0) return null;
  const crossed = Number(row.crossed_time_sec);
  const center = Number.isFinite(crossed) && crossed >= 0
    ? Math.min(state.clipSecondsBefore, crossed)
    : state.clipSecondsBefore;
  return {
    lo: Math.max(0, center - state.phoneJudgeWindowBeforeSec),
    hi: Math.min(duration, center + state.phoneJudgeWindowAfterSec),
    duration,
  };
}

function isMarkOutsideCrossingWindow(mark, win) {
  /* Same half-sample-window slack the dataset builder allows
     (filter_marks_to_crossing_window) — the warning must agree with what
     the build will actually drop. */
  const slack = state.phoneEvidenceWindowSec / 2;
  return mark < win.lo - slack || mark > win.hi + slack;
}

function renderClipTimeline() {
  const win = crossingWindowInClip();
  if (!win) {
    el.clipTimeline.style.display = "none";
    return;
  }
  el.clipTimeline.style.display = "block";
  const pct = (t) => `${Math.min(100, Math.max(0, (t / win.duration) * 100))}%`;

  el.timelineWindow.style.left = pct(win.lo);
  el.timelineWindow.style.width = pct(win.hi - win.lo);

  for (const tick of el.clipTimeline.querySelectorAll(".timeline-mark")) tick.remove();
  for (const mark of state.markedPhoneTimes) {
    const tick = document.createElement("div");
    tick.className = "timeline-mark" + (isMarkOutsideCrossingWindow(mark, win) ? " out-of-window" : "");
    tick.style.left = pct(mark);
    tick.title = `phone moment @ ${mark.toFixed(EVIDENCE_TIME_DISPLAY_DECIMALS)}s`
      + (isMarkOutsideCrossingWindow(mark, win) ? " — outside the crossing window (won't train anything)" : "");
    el.clipTimeline.appendChild(tick);
  }
}

el.clipPlayer.addEventListener("timeupdate", () => {
  const duration = el.clipPlayer.duration;
  if (!Number.isFinite(duration) || duration <= 0) return;
  el.timelinePlayhead.style.left =
    `${Math.min(100, Math.max(0, (el.clipPlayer.currentTime / duration) * 100))}%`;
});

el.clipTimeline.addEventListener("click", (e) => {
  const duration = el.clipPlayer.duration;
  if (!Number.isFinite(duration) || duration <= 0) return;
  const rect = el.clipTimeline.getBoundingClientRect();
  const fraction = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
  el.clipPlayer.pause();
  el.clipPlayer.currentTime = fraction * duration;
});


function markPhoneMoment() {
  if (!currentRow()) return;
  const t = el.clipPlayer.currentTime;
  if (!Number.isFinite(t)) return;

  // Pause on mark: the marked frame stays on screen so the reviewer can
  // see what they actually anchored, instead of the loop carrying on and
  // leaving them guessing.
  el.clipPlayer.pause();

  if (state.markedPhoneTimes.length >= state.phoneEvidenceMaxMarks) {
    showError(
      `Already at the ${state.phoneEvidenceMaxMarks}-mark limit for one crossing — ` +
      "press shift+M to clear and re-mark the clearest moments."
    );
    return;
  }

  // Collapse a mark that lands within one sampling window of an existing
  // one: its training window would overlap that one's, so it buys
  // near-duplicate frames rather than a new pose. api_save dedups again on
  // the way in — this is just so the reviewer sees it happen.
  const mark = Number(t.toFixed(EVIDENCE_TIME_DECIMALS));
  const tooClose = state.markedPhoneTimes.some(
    (existing) => Math.abs(existing - mark) < state.phoneEvidenceWindowSec
  );
  if (tooClose) {
    showError(
      `Already marked a moment within ${state.phoneEvidenceWindowSec}s of that — ` +
      "mark a moment where the phone use looks different instead."
    );
    return;
  }

  state.markedPhoneTimes.push(mark);
  state.markedPhoneTimes.sort((a, b) => a - b);

  // Warn — don't block — on a mark outside the crossing window (§2.4's
  // at-the-crossing policy): the mark is saved (the truncation mapping is
  // fuzzy at the edges, so the build makes the final call), but the
  // reviewer should know it can't anchor training frames, and that if the
  // phone use is ONLY visible off-crossing the right answer under the
  // policy is "no phone".
  const win = crossingWindowInClip();
  if (win && isMarkOutsideCrossingWindow(mark, win)) {
    showError(
      "That mark is outside the crossing window (highlighted on the timeline), " +
      "so it can't contribute training frames — phone use is judged at the " +
      "crossing only. If the phone use is only visible outside the window, " +
      "review this crossing as: no phone."
    );
  } else {
    showError("");
  }
  renderMarkedPhoneTimes();
}

function clearPhoneMarks() {
  if (state.markedPhoneTimes.length === 0) return;
  state.markedPhoneTimes = [];
  showError("");
  renderMarkedPhoneTimes();
}

function stepClip(deltaSec) {
  if (!Number.isFinite(el.clipPlayer.duration)) return;
  el.clipPlayer.pause();
  const next = el.clipPlayer.currentTime + deltaSec;
  el.clipPlayer.currentTime = Math.min(Math.max(next, 0), el.clipPlayer.duration);
}

function togglePlayback() {
  if (el.clipPlayer.paused) {
    el.clipPlayer.play().catch(() => {});
  } else {
    el.clipPlayer.pause();
  }
}

function selectDirection(value) {
  state.editValues.direction = value;
  refreshHighlights();
}

function selectPhoneFlag(value) {
  state.editValues.phoneFlag = value;
  // Flipping back to "no phone" drops every mark — leftover timestamps on
  // a negative row would be meaningless anchors pointing at frames nobody
  // is claiming show phone use.
  if (value !== true) state.markedPhoneTimes = [];
  refreshHighlights();
}

function selectBikeType(value) {
  state.editValues.bikeType = value;
  refreshHighlights();
}

function buildKeymap() {
  const map = {};
  for (const opt of DIRECTION_OPTIONS) map[opt.key] = () => selectDirection(opt.value);
  for (const opt of PHONE_OPTIONS) map[opt.key] = () => selectPhoneFlag(opt.value);
  for (const opt of state.bikeTypeOptions) map[opt.key] = () => selectBikeType(opt.value);
  return map;
}

function renderKeyLegend() {
  const lines = [];
  for (const opt of DIRECTION_OPTIONS) lines.push(`<b>${opt.key.toUpperCase()}</b> — direction: ${opt.label}`);
  for (const opt of PHONE_OPTIONS) lines.push(`<b>${opt.key.toUpperCase()}</b> — phone_flag: ${opt.label}`);
  for (const opt of state.bikeTypeOptions) lines.push(`<b>${opt.key.toUpperCase()}</b> — bike_type: ${opt.label}`);
  lines.push("<b>M</b> — mark phone moment (required for phone_flag: phone; mark several if they look different; keep marks inside the highlighted crossing window — phone use away from the crossing doesn't count)");
  lines.push("<b>Shift</b>+<b>M</b> — clear all phone moment marks");
  lines.push("<b>H</b> — show / hide the readout over the clip");
  lines.push("<b>Space</b> — play / pause clip");
  lines.push("<b>,</b> / <b>.</b> — step clip one frame back / forward");
  lines.push("<b>Enter</b> / <b>C</b> — confirm");
  lines.push("<b>U</b> — undo last confirm");
  lines.push("<b>&larr;</b> / <b>&rarr;</b> — prev / next row");
  el.keyLegendList.innerHTML = lines.map((l) => `<li>${l}</li>`).join("");
}

async function loadMeta() {
  const res = await fetch("/api/meta");
  const data = await res.json();
  const classes = data.bike_type_classes || [];

  if (Number.isFinite(data.phone_evidence_max_marks)) {
    state.phoneEvidenceMaxMarks = data.phone_evidence_max_marks;
  }
  if (Number.isFinite(data.phone_evidence_window_sec)) {
    state.phoneEvidenceWindowSec = data.phone_evidence_window_sec;
  }
  if (Number.isFinite(data.phone_judge_window_before_sec)) {
    state.phoneJudgeWindowBeforeSec = data.phone_judge_window_before_sec;
  }
  if (Number.isFinite(data.phone_judge_window_after_sec)) {
    state.phoneJudgeWindowAfterSec = data.phone_judge_window_after_sec;
  }
  if (Number.isFinite(data.clip_seconds_before)) {
    state.clipSecondsBefore = data.clip_seconds_before;
  }

  state.bikeTypeOptions = [
    // No `bikeType` on this one on purpose: "(unset)" is the absence of an
    // answer, so it gets no colour dot — a swatch here would make "no answer"
    // look like a seventh category.
    { value: "", label: "(unset)", key: BIKE_TYPE_KEYS[0], tone: "neutral" },
    ...classes.map((cls, i) => ({
      value: cls,
      label: cls,
      key: BIKE_TYPE_KEYS[i + 1] || "",
      tone: cls === "unsure" ? "neutral" : "info",
      bikeType: cls,
    })),
  ];

  buildButtonGroup(el.groups.bikeType, state.bikeTypeOptions, selectBikeType);
  state.keymap = buildKeymap();
  renderKeyLegend();
}

// ---- Row loading / rendering -------------------------------------------

async function fetchRows() {
  const qs = state.showAll ? "?all=1" : "";
  const res = await fetch(`/api/rows${qs}`);
  const data = await res.json();
  el.pendingCount.textContent = `${data.total_pending} pending`;
  return data.rows;
}

function currentRow() {
  return state.rows[state.currentIndex] || null;
}

// events.csv stores phone_flag as Python's str(bool) ("True"/"False") —
// this is the one spot that needs to know that on the way IN; on the way
// OUT (saveCurrent below) we always send a real JSON boolean, which
// Python's csv.DictWriter will stringify consistently going forward.
function isTruthyBoolString(value) {
  return String(value).trim().toLowerCase() === "true";
}

// phone_evidence_times comes back as a ";"-separated CSV string
// ("2.833;7.25") or blank — [] means "no anchors marked for this row".
function parseEvidenceTimes(value) {
  if (value === undefined || value === null || String(value).trim() === "") return [];
  return String(value)
    .split(EVIDENCE_TIME_SEP)
    .map((part) => Number(part))
    .filter((seconds) => Number.isFinite(seconds) && seconds >= 0)
    .sort((a, b) => a - b);
}

function updateUndoButtonState() {
  el.buttons.undo.disabled = !state.lastConfirmedEventId;
}

function renderRow() {
  const row = currentRow();
  showError("");
  el.clipError.style.display = "none";

  if (!row) {
    el.emptyState.style.display = "block";
    el.reviewCard.style.display = "none";
    return;
  }

  el.emptyState.style.display = "none";
  el.reviewCard.style.display = "flex";

  el.fields.eventId.textContent = row.event_id;
  el.fields.videoSource.textContent = row.video_source;
  el.fields.bikeId.textContent = row.track_id;
  el.fields.claimedByLine.textContent = row.claimed_by_line || "\u2014";
  el.fields.crossedTime.textContent = row.crossed_time_sec;
  el.fields.phoneModel.textContent = formatPhoneModelField(row);
  el.fields.status.textContent = row.review_status;
  el.fields.reviewedBy.textContent = row.reviewed_by || "\u2014";
  el.fields.reviewedAt.textContent = row.reviewed_at || "\u2014";

  state.editValues.direction = row.direction || "";
  state.editValues.phoneFlag = isTruthyBoolString(row.phone_flag);
  state.editValues.bikeType = row.bike_type || "";
  // Seed the marks from whatever this row already has on disk — both to
  // reset them per row, and so revisiting an already-marked reviewed row in
  // "Show all" doesn't force the reviewer to re-mark it just to re-confirm.
  state.markedPhoneTimes = parseEvidenceTimes(row.phone_evidence_times);
  refreshHighlights();

  el.queuePosition.textContent =
    `${state.currentIndex + 1} of ${state.rows.length} (${state.showAll ? "all" : "pending"})`;

  const clipUrl = `/api/clip?event_id=${encodeURIComponent(row.event_id)}`;
  if (el.clipPlayer.dataset.src !== clipUrl) {
    el.clipPlayer.dataset.src = clipUrl;
    el.clipPlayer.src = clipUrl;
    el.clipPlayer.play().catch(() => {
      // Autoplay can be blocked before any user interaction on the page
      // — harmless, the reviewer can just hit play manually once.
    });
  }

  const cropUrl = `/api/crop?event_id=${encodeURIComponent(row.event_id)}`;
  if (el.cropStill.dataset.src !== cropUrl) {
    el.cropStill.dataset.src = cropUrl;
    el.cropStill.style.display = "none";
    el.cropStill.src = cropUrl;
  }

  // `loadedmetadata` covers a NEW clip; this covers re-rendering the same row
  // (undo, a "show all" refresh), where no media event fires.
  positionVideoFrame();
}

el.clipPlayer.addEventListener("error", () => {
  el.clipError.textContent = "No playable clip for this event (missing clip_path, or the clip failed to encode).";
  el.clipError.style.display = "block";
  // No clip -> no clip time to place the crossing window in.
  el.clipTimeline.style.display = "none";
  // Nothing rendered to hug any more — fall back to the element box so the
  // readout doesn't end up sized to the previous clip's dimensions.
  positionVideoFrame();
});

// The clip's own dimensions are only known once metadata arrives, and they
// differ per crossing (each clip is cropped around its own rider), so the
// frame has to be recomputed for every row rather than measured once.
el.clipPlayer.addEventListener("loadedmetadata", positionVideoFrame);
// Duration is only known now, and the crossing window is placed in clip
// time — so the timeline can't render any earlier than this.
el.clipPlayer.addEventListener("loadedmetadata", renderClipTimeline);

// ResizeObserver rather than window.onresize: the pane is sized in vh and by
// flex, so it can change without the window doing so.
if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(positionVideoFrame).observe(el.clipPlayer);
} else {
  window.addEventListener("resize", positionVideoFrame);
}

el.cropStill.addEventListener("load", () => {
  el.cropStill.style.display = "block";
});
el.cropStill.addEventListener("error", () => {
  el.cropStill.style.display = "none";
});

async function loadQueue(preserveIndex) {
  const prevIndex = state.currentIndex;
  state.rows = await fetchRows();
  state.currentIndex = preserveIndex ? Math.min(prevIndex, Math.max(state.rows.length - 1, 0)) : 0;
  renderRow();
}

async function confirmCurrent() {
  const row = currentRow();
  if (!row) return;

  // A phone_flag=True row with no marked frame is useless as training
  // data (§2.4.1), so block it here rather than letting the reviewer
  // discover it from a 400. The one exception: if the clip never loaded
  // there IS no frame to mark, and a reviewer who can see the phone in
  // the still crop shouldn't be locked out of recording it — tell the
  // server so it accepts the positive with a blank anchor.
  const clipUnplayable = el.clipError.style.display === "block";
  const needsMark = state.editValues.phoneFlag === true && state.markedPhoneTimes.length === 0;
  if (needsMark && !clipUnplayable) {
    showError("Mark the clearest phone-use frame first: scrub the clip (space, , / .) and press m.");
    return;
  }

  const payload = {
    event_id: row.event_id,
    reviewed_by: el.reviewerName.value,
    direction: state.editValues.direction,
    phone_flag: state.editValues.phoneFlag,
    bike_type: state.editValues.bikeType,
    phone_evidence_times: state.markedPhoneTimes,
  };
  if (needsMark && clipUnplayable) payload.phone_evidence_unavailable = true;

  try {
    const res = await fetch("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Save failed.");
      return;
    }
  } catch (e) {
    showError(`Request failed: ${e}`);
    return;
  }

  state.lastConfirmedEventId = row.event_id;
  updateUndoButtonState();
  // The reviewed slice just grew by one row — this is what makes the accuracy
  // strip live rather than a number from whenever the page was opened.
  refreshAccuracy();

  if (state.showAll) {
    // Revisit mode: just refresh this row's own status in place, stay
    // put (a reviewer correcting one row shouldn't get yanked elsewhere
    // in a long "show all" list).
    await loadQueue(true);
  } else {
    // Pending mode: the just-confirmed row is no longer pending, so drop
    // it from the in-memory list and let whatever now lands on this same
    // index (i.e. the next pending row) render immediately — this IS
    // the auto-advance behavior.
    state.rows.splice(state.currentIndex, 1);
    if (state.currentIndex >= state.rows.length) {
      state.currentIndex = Math.max(state.rows.length - 1, 0);
    }
    renderRow();
    // Re-sync total_pending in the header without a full row reload.
    fetchRows();
  }
}

async function undoLastConfirm() {
  if (!state.lastConfirmedEventId) return;
  const eventId = state.lastConfirmedEventId;
  state.lastConfirmedEventId = null;
  updateUndoButtonState();

  try {
    const res = await fetch("/api/unreview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ event_id: eventId }),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Undo failed.");
      return;
    }
  } catch (e) {
    showError(`Request failed: ${e}`);
    return;
  }

  // An un-reviewed row leaves the scored slice again.
  refreshAccuracy();

  // Reload the queue (the undone row is pending again) and jump straight
  // to it so the reviewer immediately sees what they're re-deciding.
  await loadQueue(false);
  const idx = state.rows.findIndex((r) => r.event_id === eventId);
  if (idx >= 0) {
    state.currentIndex = idx;
    renderRow();
  }
}

function goPrev() {
  if (state.currentIndex > 0) {
    state.currentIndex -= 1;
    renderRow();
  }
}

function goNext() {
  if (state.currentIndex < state.rows.length - 1) {
    state.currentIndex += 1;
    renderRow();
  }
}

el.buttons.markPhoneMoment.addEventListener("click", markPhoneMoment);
el.buttons.confirm.addEventListener("click", confirmCurrent);
el.buttons.undo.addEventListener("click", undoLastConfirm);
el.buttons.prev.addEventListener("click", goPrev);
el.buttons.next.addEventListener("click", goNext);

el.showAllToggle.addEventListener("change", () => {
  state.showAll = el.showAllToggle.checked;
  loadQueue(false);
});

document.addEventListener("keydown", (e) => {
  // Ignore keystrokes while the reviewer is typing/focused on an editable
  // control (just the reviewer-name text box and the "show all" checkbox
  // now that direction/phone_flag/bike_type are buttons, not form
  // fields) — otherwise e.g. typing a name containing "c" would fire
  // Confirm.
  const active = document.activeElement;
  const isFormField = active && (
    active.tagName === "INPUT" || active.tagName === "SELECT" || active.tagName === "TEXTAREA"
  );

  if (e.key === "Enter" && !isFormField) {
    confirmCurrent();
    return;
  }
  if (isFormField) return;

  const key = e.key.toLowerCase();

  // Every clip/nav key below preventDefault()s: now that the <video> has
  // native controls it can hold focus, and the browser binds space and the
  // arrow keys itself (play/pause, seek ±5s, plus page scroll on space) —
  // without this they'd fire twice, once natively and once here.
  switch (key) {
    case "c":
      confirmCurrent();
      return;
    case "u":
      undoLastConfirm();
      return;
    case "h":
      // The readout sits over the top-left of the clip; if that's ever where
      // the thing you need to look at is, this gets it out of the way.
      setOverlayVisible(!state.overlayVisible);
      return;
    case "m":
      e.preventDefault();
      // shift+M is the "start over" escape hatch — clearing all marks and
      // re-marking is simpler to reason about mid-review than surgically
      // removing one of several, and it's the same key so there's nothing
      // extra to memorize.
      if (e.shiftKey) clearPhoneMarks();
      else markPhoneMoment();
      return;
    case " ":
      e.preventDefault();
      togglePlayback();
      return;
    case ",":
      e.preventDefault();
      stepClip(-FRAME_STEP_SEC);
      return;
    case ".":
      e.preventDefault();
      stepClip(FRAME_STEP_SEC);
      return;
    case "arrowleft":
      e.preventDefault();
      goPrev();
      return;
    case "arrowright":
      e.preventDefault();
      goNext();
      return;
    default:
      break;
  }

  const action = state.keymap[key];
  if (action) action();
});

(async function init() {
  // Defaults ON: a reviewer who doesn't know about `h` should get the readout,
  // not have to discover it. Only an explicit "0" hides it.
  setOverlayVisible(localStorage.getItem("reviewTool.overlayVisible") !== "0");
  state.accuracyField =
    localStorage.getItem("reviewTool.accuracyField") || state.accuracyField;
  // Collapsed by default — the headline in the summary carries the number you
  // actually watch; the matrix is for when that number surprises you.
  el.accuracyStrip.open = localStorage.getItem("reviewTool.accuracyOpen") === "1";
  el.accuracyStrip.addEventListener("toggle", () => {
    localStorage.setItem("reviewTool.accuracyOpen", el.accuracyStrip.open ? "1" : "0");
    // The strip changing height changes the pane, and therefore where the
    // clip's picture is — the ResizeObserver catches it, but only after
    // layout, so nudge it explicitly rather than showing one stale frame.
    positionVideoFrame();
  });
  buildButtonGroup(el.groups.direction, DIRECTION_OPTIONS, selectDirection);
  buildButtonGroup(el.groups.phoneFlag, PHONE_OPTIONS, selectPhoneFlag);
  await loadMeta();
  await loadQueue(false);
  await refreshAccuracy();
})();
