// Batch-run launcher frontend — docs/SPEC.md §2.8.3.
//
// The entire form, the live command preview, and the argv actually sent
// to /api/run are ALL derived from one thing: the /api/schema response,
// which is generated server-side by introspecting run_vision.py's own
// ArgumentParser (see tools/run_launcher/app.py's module docstring).
// Nothing about run_vision.py's flags is hardcoded here — the ENRICHMENT
// map below only ever upgrades how a field is *displayed* (widget type,
// AND now its copy — see below), it never changes what flag exists or
// what value gets sent for a field with no entry at all.

// Optional per-`dest` enrichment. Two independent things live in the same
// map entry, and a `dest` can use either, both, or neither:
//
//   1. WIDGET SWAP (`endpoint`/`key`/`placeholder`/`multiple`) — unchanged
//      from before: turns a generic text field into a dropdown (`profile`)
//      or a multi-select checkbox list (`input` — see "Multi-video queue"
//      below). Only triggers when `endpoint` is actually present; adding
//      `label`/`why` to a checkbox dest must NOT accidentally turn it into
//      a dropdown (see the isSelectEnrichment guard in renderField below —
//      this is the one bug this feature would silently cause if that guard
//      weren't there, since almost every dest has an entry now).
//
//   2. FRIENDLY COPY (`label`/`why`/`invert`) — plain-language
//      presentation for a technical CLI flag, so the launcher form reads
//      like a description of what you're choosing rather than an argparse
//      dump:
//        - `label`: human title shown instead of the raw `--flag-name`.
//        - `why`: a short "why you'd want this" line shown instead of
//          (or in addition to) run_vision.py's own --help text — that
//          --help text is left completely untouched in run_vision.py
//          itself; this is a presentation-only alternate copy for the GUI.
//          Keep these to a line: they render under every field, and a
//          paragraph here is a paragraph on screen.
//        - `invert: true`: for run_vision.py's `--no-...` flags (which are
//          all `store_true`, default False = "the feature is ON unless
//          you pass this flag"). Displaying that literally ("Skip saving
//          clips", unchecked = on) is a double-negative that's genuinely
//          confusing. `invert` flips the checkbox to read positively
//          ("Save video clips of each crossing", CHECKED = on) — see
//          renderField's checkbox-default-checked logic and buildCommand's
//          shouldPushFlag logic below for the two places this is honored.
//
// A `dest` with no entry at all here still renders fine — generic
// schema-inferred widget, and its label/help fall back to the raw
// `field.option` / run_vision.py's own --help text (see humanizeDest()
// below) — so adding a brand-new flag to run_vision.py needs ZERO changes
// here to show up correctly; it just won't have nice copy or a widget
// upgrade until an entry is added for it.
const ENRICHMENT = {
  input: {
    endpoint: "/api/videos", key: "videos", placeholder: "-- select video(s) --", multiple: true,
    // The label IS the path it lists, so it needs no separate "why" repeating
    // it. Rendered in mono (see launcher.css) because it's a literal path.
    label: "📁 data/input/video/",
  },
  profile: {
    endpoint: "/api/profiles", key: "profiles", placeholder: "-- default profile --",
    label: "Camera setup", why: "Which tripwire layout to use for counting/direction. "
      + "Leave as default unless the camera moved.",
  },

  output: {
    label: "Output video path",
    why: "Leave blank to save automatically alongside the others (data/output/video/).",
  },
  data_dir: {
    label: "Where to save results",
    why: "events.csv, crops, and clips land here. Leave blank for the default (data/output/).",
  },

  no_save_data: {
    invert: true, label: "Save event data (CSV)",
    why: "Keep a spreadsheet of every crossing. Turn off only for a quick throwaway test run.",
  },
  no_save_crops: {
    invert: true, label: "Save close-up rider images",
    why: "Still photos of each rider — used for review and to improve the bike-type guesser.",
  },
  no_save_thumbs: {
    invert: true, label: "Save preview thumbnails",
    why: "Small images used by other tools. Safe to leave off if you're not using them.",
  },
  no_save_clips: {
    invert: true, label: "Save video clips of each crossing",
    why: "The short clips the review tool plays so you can verify what actually happened.",
  },

  debug_detections: {
    label: "Log every raw detection (diagnostic)",
    why: "Heavy and slow — only useful for troubleshooting missed or extra detections.",
  },
  bike_merge_iou: {
    label: "Bike-merge sensitivity",
    why: "Fine-tunes how overlapping bike boxes get combined into one. Rarely needs changing.",
  },
  start_frame: {
    label: "Resume an interrupted run",
    why: "Pick up from this frame number after a crashed or stopped run.",
  },
  device: {
    label: "Processor",
    why: "Auto-picks the fastest available option (GPU if present). Change only to force CPU.",
  },
  imgsz: {
    label: "Detection resolution",
    why: "Higher = more accurate but slower. Leave default unless riders are being missed.",
  },
  segment_seconds: {
    label: "Output video chunk length (sec)",
    why: "How often the output video rotates to a fresh file while running. Defaults are fine.",
  },
  no_stitch: {
    invert: true, label: "Stitch video chunks into one file",
    why: "Combine the segments into a single continuous video once the run finishes.",
  },
  no_preview: {
    invert: true, label: "Show live preview while running",
    why: "Displays a running snapshot of the current frame in the panel on the right.",
  },

  no_bike_type_classify: {
    invert: true, label: "Guess each bike's type automatically",
    why: "Pre-fills the bike type so you usually just confirm it instead of typing it by hand.",
  },
  bike_type_weights: {
    label: "Use a specific bike-type model version",
    why: "Force an older/experimental trained model instead of automatically using the newest one.",
  },

  no_phone_classify: {
    invert: true, label: "Guess phone use automatically",
    why: "Pre-fills the phone flag from each crossing's clip. Does nothing until a phone model has been trained.",
  },
  phone_weights: {
    label: "Use a specific phone-use model version",
    why: "Force an older/experimental trained model instead of automatically using the newest one.",
  },
};

// The only field(s) shown outside the "Advanced settings" drawer. Choosing
// videos is the one thing every single run has to do; everything else has a
// working default, so it lives in the drawer (see init()'s comment for why
// this is an allowlist rather than a per-field "advanced" flag).
const PRIMARY_DESTS = new Set(["input"]);

let SCHEMA_FIELDS = [];   // raw /api/schema field list, in run_vision.py's declared order
let currentlyRunning = false;
let logCommittedHTML = "";  // finalized log lines (already ending in \n), pre-escaped
let logCurrentLine = "";    // in-progress line, overwritten by \r, pre-escaped

const el = (id) => document.getElementById(id);

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// Fallback label for any dest with no `label` in ENRICHMENT above (e.g. a
// brand-new run_vision.py flag that hasn't been given friendly copy yet) —
// "no_bike_type_classify" -> "No Bike Type Classify". Still readable, just
// not hand-tuned. Never used for a dest that has explicit copy.
function humanizeDest(dest) {
  return dest.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

// --- Form rendering -----------------------------------------------------

function fieldInputId(field) {
  return `field-${field.dest}`;
}

function renderField(field) {
  const wrap = document.createElement("div");
  wrap.className = "field" + (field.widget === "checkbox" ? " checkbox-field" : "");
  wrap.dataset.dest = field.dest;

  const inputId = fieldInputId(field);
  // `copy` covers BOTH the widget-swap and the friendly-copy purposes of
  // ENRICHMENT (see that const's own comment) — but only `endpoint`-bearing
  // entries should ever swap the widget. Without this guard, giving a
  // checkbox dest (e.g. no_save_clips) a copy-only entry (no `endpoint`)
  // would fall into the old `else if (enrichment)` branch below and
  // silently turn it into a dropdown — this is the one thing that HAS to
  // stay narrow now that nearly every dest has an entry.
  const copy = ENRICHMENT[field.dest] || {};
  const isMultiWidget = !!copy.multiple;
  const isSelectWidget = !!copy.endpoint && !copy.multiple;

  let inputEl;
  if (isMultiWidget) {
    // Multi-video checkbox list (docs/SPEC.md §2.8.3) — populated
    // asynchronously by loadEnrichedOptions() below. `inputEl` here is
    // the OUTER container (toolbar + scrollable list), not a form
    // control itself — getSelectedVideos() reads checkboxes out of its
    // `.multiselect-list` child directly rather than through
    // getFieldValue()/onFormChanged's generic per-field path, since this
    // one field produces N values, not one.
    inputEl = document.createElement("div");
    inputEl.className = "multiselect";
    inputEl.id = inputId;

    const toolbar = document.createElement("div");
    toolbar.className = "multiselect-toolbar";
    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.textContent = "All";
    allBtn.addEventListener("click", () => setVideoCheckboxes(() => true));
    const noneBtn = document.createElement("button");
    noneBtn.type = "button";
    noneBtn.textContent = "None";
    noneBtn.addEventListener("click", () => setVideoCheckboxes(() => false));
    const toProcessBtn = document.createElement("button");
    toProcessBtn.type = "button";
    toProcessBtn.textContent = "to_process/ only";
    toProcessBtn.title = "Select every video under data/input/video/to_process/";
    toProcessBtn.addEventListener("click", () =>
      setVideoCheckboxes((label) => label.startsWith("to_process/"))
    );
    toolbar.appendChild(allBtn);
    toolbar.appendChild(noneBtn);
    toolbar.appendChild(toProcessBtn);
    inputEl.appendChild(toolbar);

    const list = document.createElement("div");
    list.className = "multiselect-list";
    inputEl.appendChild(list);
  } else if (isSelectWidget) {
    inputEl = document.createElement("select");
    inputEl.id = inputId;
    const placeholderOpt = document.createElement("option");
    placeholderOpt.value = "";
    placeholderOpt.textContent = copy.placeholder;
    inputEl.appendChild(placeholderOpt);
    // Options populated asynchronously by loadEnrichedOptions() below —
    // this select starts out with only the placeholder.
  } else if (field.widget === "checkbox") {
    inputEl = document.createElement("input");
    inputEl.type = "checkbox";
    inputEl.id = inputId;
    // See ENRICHMENT's `invert` doc above: a `--no-...` flag's schema
    // default is always False ("feature on unless the flag is passed"),
    // so an inverted checkbox should start CHECKED (feature on).
    inputEl.checked = copy.invert ? !field.default : !!field.default;
  } else if (field.widget === "select") {
    inputEl = document.createElement("select");
    inputEl.id = inputId;
    const blankOpt = document.createElement("option");
    blankOpt.value = "";
    blankOpt.textContent = "-- default --";
    inputEl.appendChild(blankOpt);
    (field.choices || []).forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      inputEl.appendChild(opt);
    });
  } else if (field.widget === "number") {
    inputEl = document.createElement("input");
    inputEl.type = "number";
    inputEl.id = inputId;
    if (field.step) inputEl.step = field.step;
    if (field.default !== null && field.default !== undefined) {
      inputEl.placeholder = String(field.default);
    }
  } else {
    inputEl = document.createElement("input");
    inputEl.type = "text";
    inputEl.id = inputId;
    if (field.default !== null && field.default !== undefined && field.default !== false) {
      inputEl.placeholder = String(field.default);
    }
  }

  if (!isMultiWidget) {
    inputEl.addEventListener("input", onFormChanged);
    inputEl.addEventListener("change", onFormChanged);
  }

  const labelText = copy.label || humanizeDest(field.dest);

  if (field.widget === "checkbox") {
    wrap.appendChild(inputEl);
    const label = document.createElement("label");
    label.className = "field-label";
    label.htmlFor = inputId;
    label.textContent = labelText;
    wrap.appendChild(label);
  } else {
    const label = document.createElement("label");
    label.className = "field-label";
    if (!isMultiWidget) label.htmlFor = inputId;
    label.textContent = labelText;
    wrap.appendChild(label);
    wrap.appendChild(inputEl);
  }

  // ONLY hand-written `why` copy renders. There used to be a fallback to
  // run_vision.py's own --help text, and it was a bad default in both
  // directions: CLI help is written for a terminal (full paths, flag names,
  // "e.g. data/input/video/to_process/my_video.mp4") and reads as a wall of
  // technical prose in a form, while its presence made a field look
  // documented when nobody had actually written UI copy for it. Now a field
  // with no `why` simply shows no help line — which for the video picker is
  // right, since its label IS the path.
  //
  // /api/schema still carries `help` (it's a faithful reflection of the
  // parser); choosing not to display it is a presentation decision, and this
  // is where presentation decisions belong.
  const helpText = copy.why;
  if (helpText) {
    const help = document.createElement("div");
    help.className = "field-help";
    help.textContent = helpText;
    wrap.appendChild(help);
  }

  return wrap;
}

function setVideoCheckboxes(predicate) {
  const field = SCHEMA_FIELDS.find((f) => f.dest === "input");
  if (!field) return;
  const container = el(fieldInputId(field));
  if (!container) return;
  container.querySelectorAll(".multiselect-list input[type=checkbox]").forEach((cb) => {
    cb.checked = predicate(cb.dataset.label || cb.value);
  });
  onFormChanged();
}

function getSelectedVideos() {
  const field = SCHEMA_FIELDS.find((f) => f.dest === "input");
  if (!field) return [];
  const container = el(fieldInputId(field));
  if (!container) return [];
  return Array.from(container.querySelectorAll(".multiselect-list input[type=checkbox]:checked"))
    .map((cb) => ({ value: cb.value, label: cb.dataset.label || cb.value }));
}

async function loadEnrichedOptions() {
  for (const [dest, enrichment] of Object.entries(ENRICHMENT)) {
    if (!enrichment.endpoint) continue;  // copy-only entry — no options to fetch
    const field = SCHEMA_FIELDS.find((f) => f.dest === dest);
    if (!field) continue;  // run_vision.py doesn't have this flag (anymore) — skip silently
    const containerEl = el(fieldInputId(field));
    if (!containerEl) continue;
    try {
      const res = await fetch(enrichment.endpoint);
      const data = await res.json();
      const items = data[enrichment.key] || [];
      if (enrichment.multiple) {
        const listEl = containerEl.querySelector(".multiselect-list");
        items.forEach((item) => {
          const row = document.createElement("label");
          row.className = "multiselect-item";
          const cb = document.createElement("input");
          cb.type = "checkbox";
          cb.value = item.value;
          cb.dataset.label = item.label;
          cb.addEventListener("change", onFormChanged);
          row.appendChild(cb);
          const span = document.createElement("span");
          span.textContent = item.label;
          row.appendChild(span);
          listEl.appendChild(row);
        });
      } else {
        items.forEach((item) => {
          const opt = document.createElement("option");
          opt.value = item.value;
          opt.textContent = item.label;
          containerEl.appendChild(opt);
        });
      }
    } catch (e) {
      console.error(`Failed to load options for ${dest}:`, e);
    }
  }
}

// --- Value extraction / command building --------------------------------

function shellQuote(value) {
  if (value === "") return "''";
  if (/^[A-Za-z0-9_.\-/]+$/.test(value)) return value;
  return "'" + value.replace(/'/g, "'\\''") + "'";
}

function getFieldValue(field) {
  const inputEl = el(fieldInputId(field));
  if (!inputEl) return null;
  if (field.widget === "checkbox") return inputEl.checked;
  return inputEl.value;
}

// Returns { jobs, sharedArgv, displayCommand, missingRequired, needsVideo }.
//
// sharedArgv: every flag EXCEPT `input` (that one's handled specially,
// see below) — omits any flag whose current value equals the schema
// default (or is empty for an optional text/number/select field),
// exactly mirroring the displayed command, so "what you see is what
// runs" — same rule as before the multi-video queue existed.
//
// jobs: one entry per SELECTED video (docs/SPEC.md §2.8.3's "Multi-video
// queue") — [{label, argv}, ...], each argv = ["--input", <that video>,
// ...sharedArgv]. Empty if no video is currently checked.
function buildCommand() {
  const sharedArgv = [];
  const missingRequired = [];
  let inputField = null;

  for (const field of SCHEMA_FIELDS) {
    if (field.dest === "input") {
      inputField = field;
      continue;  // handled below, once per selected video, not here
    }

    const value = getFieldValue(field);

    if (field.widget === "checkbox") {
      // Inverted checkboxes (see ENRICHMENT's `invert` doc above) read
      // positively in the UI ("Save video clips…", checked = on) but the
      // underlying flag is a `--no-...` store_true — so the flag actually
      // needs passing when the checkbox is UNCHECKED, the opposite of the
      // normal case.
      const invert = ENRICHMENT[field.dest] && ENRICHMENT[field.dest].invert;
      const shouldPush = invert ? value === false : value === true;
      if (shouldPush) sharedArgv.push(field.option);
      continue;
    }

    const trimmed = (value || "").trim();

    if (field.required && trimmed === "") {
      missingRequired.push(field.option);
      continue;
    }

    if (trimmed === "") continue;  // optional + blank -> let run_vision.py's own default apply

    const defaultStr = field.default === null || field.default === undefined
      ? ""
      : String(field.default);
    if (!field.required && trimmed === defaultStr) continue;

    sharedArgv.push(field.option, trimmed);
  }

  // "No videos picked" is kept OUT of missingRequired on purpose. It isn't
  // really an error — it's the form's opening state, and the fix for it is the
  // one control already on screen. So it's reported as `needsVideo` and the Run
  // button says what to do instead, rather than an error line telling you that
  // "--input" is missing (which named a CLI flag the form doesn't even show).
  // missingRequired stays for genuinely-unfillable fields; today `--input` is
  // the only required flag, so in practice it stays empty.
  const selectedVideos = getSelectedVideos();
  const needsVideo = !!(inputField && inputField.required && selectedVideos.length === 0);

  const jobs = selectedVideos.map((v) => ({
    label: v.label,
    argv: (inputField ? [inputField.option, v.value] : []).concat(sharedArgv),
  }));

  let displayCommand;
  if (jobs.length === 0) {
    displayCommand = ["python3", "python/run_vision.py", ...sharedArgv.map(shellQuote)].join(" ");
  } else {
    const firstCmd = ["python3", "python/run_vision.py", ...jobs[0].argv.map(shellQuote)].join(" ");
    displayCommand = jobs.length === 1
      ? firstCmd
      : `${firstCmd}\n# ...then ${jobs.length - 1} more video(s), queued with the same flags`;
  }

  return { jobs, sharedArgv, displayCommand, missingRequired, needsVideo };
}

// The Run button states what it will do, or what's stopping it. A disabled
// button plus a separate error line makes you look in two places to learn one
// thing; putting the reason on the control itself means the answer is where
// your attention already is.
function runButtonLabel(jobs, needsVideo) {
  if (needsVideo) return "Select at least one video";
  if (jobs.length > 1) return `Run ${jobs.length} videos`;
  return "Run";
}

function onFormChanged() {
  const { displayCommand, missingRequired, jobs, needsVideo } = buildCommand();
  el("command-preview").value = displayCommand;

  const runBtn = el("run-btn");
  runBtn.disabled = currentlyRunning || needsVideo || missingRequired.length > 0;
  runBtn.textContent = runButtonLabel(jobs, needsVideo);
  // Only genuinely-unfillable required fields land here now; the no-video case
  // is on the button above.
  el("controls-error").textContent = missingRequired.length
    ? `Missing required: ${missingRequired.join(", ")}`
    : "";
}

// --- Run / Stop / streaming log ------------------------------------------

function appendLogChunk(text) {
  // Emulate a terminal's handling of bare '\r' (tqdm's progress-bar
  // redraw mechanism): '\r' resets the in-progress line rather than
  // advancing it, so the bar animates in place instead of spamming one
  // new line per frame. '\n' commits the in-progress line and starts a
  // fresh one.
  for (const ch of text) {
    if (ch === "\n") {
      logCommittedHTML += logCurrentLine + "\n";
      logCurrentLine = "";
    } else if (ch === "\r") {
      logCurrentLine = "";
    } else {
      logCurrentLine += escapeHtml(ch);
    }
  }
  const logEl = el("log");
  logEl.innerHTML = logCommittedHTML + logCurrentLine;
  logEl.scrollTop = logEl.scrollHeight;
}

function setStatus(mode, text) {
  const banner = el("status-banner");
  banner.className = `status-banner status-${mode}`;
  banner.textContent = text;
}

// Shared "is any subprocess busy" toggle for the batch-run queue
// (handleRun) and both retrain chains (handleTrainBikeType,
// handleTrainPhoneUse) - the backend only ever allows ONE of
// _current_proc's jobs to run at a time regardless of which endpoint
// started it (see app.py's module docstring's "Retrain bike-type model"
// section), so the UI mirrors that: Run and both Retrains are mutually
// exclusive, and Stop works against whichever one is actually running.
// Every button that can claim that single slot has to be disabled here,
// or the UI would offer an action the server can only answer with a 409.
// Independently-tracked subprocesses like the review tool are
// DELIBERATELY not part of this - they stay open/closeable regardless of
// this flag.
function setBusy(running, label) {
  currentlyRunning = running;
  el("stop-btn").disabled = !running;
  el("train-btn").disabled = running;
  el("train-phone-btn").disabled = running;
  onFormChanged();  // re-evaluates run-btn's disabled state/label too
  setStatus(running ? "running" : "idle", running ? (label || "Running…") : "Idle");
}



// Fetches `url` (POST, JSON `body`), then streams the chunked
// text/plain response into the shared #log panel exactly like a
// terminal (see appendLogChunk's own doc) - the one piece of plumbing
// api_run() and api_train_bike_type() both need on the frontend side.
// Caller is responsible for resetting the log/queue display and
// toggling setBusy() before/after calling this.
async function runAndStream(url, body) {
  let res;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (e) {
    setStatus("error", "Failed to reach server");
    return;
  }

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    setStatus("error", errBody.error || `Failed to start (HTTP ${res.status})`);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      appendLogChunk(decoder.decode(value, { stream: true }));
    }
  } catch (e) {
    appendLogChunk(`\n[stream error: ${e}]\n`);
  }
}

async function handleRun() {
  const { jobs, missingRequired } = buildCommand();
  if (missingRequired.length || jobs.length === 0) return;

  logCommittedHTML = "";
  logCurrentLine = "";
  el("log").innerHTML = "";
  renderQueueList(jobs.map((j) => ({ label: j.label, status: "pending" })));

  setBusy(true, "Running…");
  await runAndStream("/api/run", { jobs });
  setBusy(false);
  await pollQueueStatus();
  // The run just logged new crossings — update the review count now instead of
  // leaving a stale number on the button for up to REVIEW_POLL_MS.
  await refreshReviewStatus();
}

// "Retrain bike-type model" toolbar button - chains
// training/build_bike_type_dataset.py then training/train_bike_type.py
// via /api/train_bike_type (see app.py's module docstring). No form
// fields of its own; the two-step queue it shows is just for user
// feedback - the actual queue state lives server-side like the batch
// run's does.
async function handleTrainBikeType() {
  logCommittedHTML = "";
  logCurrentLine = "";
  el("log").innerHTML = "";
  renderQueueList([
    { label: "Build bike-type dataset", status: "pending" },
    { label: "Train bike-type classifier", status: "pending" },
  ]);

  setBusy(true, "Retraining bike-type model…");
  await runAndStream("/api/train_bike_type", {});
  setBusy(false);
  await pollQueueStatus();
}

// "Retrain phone model" toolbar button — the phone-use counterpart of
// handleTrainBikeType above (docs/SPEC.md §2.4.1), chaining
// training/build_phone_dataset.py then training/train_phone_use.py via
// /api/train_phone_use. Same server-side queue machinery, so Stop and the
// queue panel work on it unchanged, and it can't run concurrently with a
// batch run.
//
// Expect the first clicks to stop at the build step: it needs
// config.PHONE_MIN_POSITIVE_EXAMPLES reviewed positives that carry a marked
// moment, and positives reviewed before the marking control existed have
// none. The build script prints that as a `positive_without_marks` count in
// the log panel rather than failing silently, so the log is the place to
// look when nothing gets trained.
async function handleTrainPhoneUse() {
  logCommittedHTML = "";
  logCurrentLine = "";
  el("log").innerHTML = "";
  renderQueueList([
    { label: "Build phone-use dataset", status: "pending" },
    { label: "Train phone-use classifier", status: "pending" },
  ]);

  setBusy(true, "Retraining phone-use model…");
  await runAndStream("/api/train_phone_use", {});
  setBusy(false);
  await pollQueueStatus();
}

async function handleStop() {


  el("stop-btn").disabled = true;
  try {
    const res = await fetch("/api/stop", { method: "POST" });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      appendLogChunk(`\n[stop failed: ${body.error || res.status}]\n`);
      el("stop-btn").disabled = !currentlyRunning;
    }
  } catch (e) {
    appendLogChunk(`\n[stop failed: ${e}]\n`);
    el("stop-btn").disabled = !currentlyRunning;
  }
}

// --- Queue panel (docs/SPEC.md §2.8.3 "Multi-video queue") --------------
//
// Purely a READ of /api/status's `jobs` list — the actual queue state
// lives server-side (tools/run_launcher/app.py's `_jobs`). Polled
// continuously (like the preview panel below) so a freshly-loaded page
// mid-batch still shows the current queue, and so statuses update live
// as each job starts/finishes without needing to parse the log text.

const QUEUE_POLL_MS = 1500;
let queuePollTimer = null;

function renderQueueList(jobs) {
  const listEl = el("queue-list");
  if (!listEl) return;
  listEl.innerHTML = "";
  if (!jobs.length) {
    const li = document.createElement("li");
    li.className = "queue-empty";
    li.textContent = "No jobs queued.";
    listEl.appendChild(li);
    return;
  }
  jobs.forEach((job, i) => {
    const li = document.createElement("li");
    li.className = `queue-item queue-status-${job.status}`;
    const idx = document.createElement("span");
    idx.className = "queue-item-index";
    idx.textContent = `${i + 1}.`;
    const label = document.createElement("span");
    label.className = "queue-item-label";
    label.textContent = job.label;
    const status = document.createElement("span");
    status.className = "queue-item-status";
    status.textContent = job.status;
    li.appendChild(idx);
    li.appendChild(label);
    li.appendChild(status);
    listEl.appendChild(li);
  });
}

async function pollQueueStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    renderQueueList(data.jobs || []);
  } catch (e) {
    // Server unreachable momentarily — leave whatever's currently shown.
  }
}

function startQueuePolling() {
  if (queuePollTimer) return;
  pollQueueStatus();
  queuePollTimer = setInterval(pollQueueStatus, QUEUE_POLL_MS);
}

// --- Live preview panel (docs/SPEC.md §2.8.2) ---------------------------
//
// Deliberately dumb polling, matching vision/preview.py's own module
// docstring: no MJPEG/websocket streaming, just re-fetch a small JSON
// status endpoint on an interval and, when there's something new,
// reassign <img>.src with a cache-busting query param. Runs continuously
// (not just gated behind currentlyRunning) so a freshly-loaded page can
// pick up a run that's already in progress (backend falls back to the
// most-recently-modified *_latest.jpg in that case — see
// run_launcher/app.py's _resolve_preview_dir_and_stem()).

const PREVIEW_POLL_MS = 1500;
let previewPollTimer = null;

function formatPreviewProgress(checkpoint) {
  if (!checkpoint) return "no run in progress";
  const { last_frame, total_frames, last_time_sec, updated_at } = checkpoint;
  const pct = total_frames ? (100 * last_frame / total_frames) : null;
  const pctStr = pct !== null ? `${pct.toFixed(1)}%` : "?";
  const frameStr = total_frames ? `frame ${last_frame} / ${total_frames}` : `frame ${last_frame}`;
  const timeStr = last_time_sec !== null && last_time_sec !== undefined ? ` · ${last_time_sec}s` : "";
  const updatedStr = updated_at ? ` · updated ${updated_at.split("T")[1] || updated_at}` : "";
  el("preview-progress-bar-fill").style.width = pct !== null ? `${Math.min(100, pct)}%` : "0%";
  return `${frameStr} · ${pctStr}${timeStr}${updatedStr}`;
}

async function pollPreview() {
  try {
    const res = await fetch("/api/preview/status");
    const data = await res.json();
    el("preview-progress-text").textContent = formatPreviewProgress(data.checkpoint);

    const img = el("preview-image");
    if (data.has_image) {
      img.src = `/api/preview/image?t=${Date.now()}`;
      img.classList.add("has-image");
    }
  } catch (e) {
    // Server unreachable momentarily — leave whatever's currently shown,
    // try again on the next tick rather than clearing the panel.
  }
}

function startPreviewPolling() {
  if (previewPollTimer) return;
  pollPreview();
  previewPollTimer = setInterval(pollPreview, PREVIEW_POLL_MS);
}

// --- Review tool widget ------------------------------------------------

//
// tools/review_tool/app.py, launched/tracked as a SEPARATE subprocess
// from the batch run above (see run_launcher/app.py's module docstring)
// — its own status independent of currentlyRunning/setRunning().

// How often to re-read the pending count. Much slower than the queue/preview
// polls (1500ms) on purpose: this number only moves when a run logs new
// crossings or when someone reviews a row in the other tab, and each poll
// costs a full events.csv read server-side.
const REVIEW_POLL_MS = 5000;

// Last count the server reported, so start/stop can re-render the button
// without blanking the number while waiting for the next poll. `null` means
// "not known yet / no events.csv", which is a DIFFERENT label from 0 — see
// reviewButtonLabel.
let reviewPending = null;
// Drives BOTH helper tools' status refresh — see startHelperToolPolling below.
let helperPollTimer = null;

// There used to be a separate "running / not running" status line beside these
// buttons. It spent a whole row describing the TOOL when the useful fact is how
// much work is waiting, so the count moved onto the button itself and the line
// went away. The two things that line also carried have homes:
//   - which data dir the tool is pointed at -> the button's tooltip
//   - failures -> the status banner (via setStatus), which is the page's
//     existing error surface and, unlike #controls-error, isn't wiped by the
//     next form change.
function reviewButtonLabel(pending) {
  if (pending === null || pending === undefined) return "Review crossings ↗";
  if (pending === 0) return "All crossings reviewed ↗";
  if (pending === 1) return "1 crossing to review ↗";
  return `${pending} crossings to review ↗`;
}

function updateReviewUI(running, dataDir, pending) {
  if (pending !== undefined) reviewPending = pending;

  const openBtn = el("review-open-btn");
  const stopBtn = el("review-stop-btn");

  openBtn.textContent = reviewButtonLabel(reviewPending);
  openBtn.title = dataDir
    ? `Opens the review tool on ${dataDir}/events.csv`
    : "Opens the review tool on the default data directory";
  // Enabled even at zero: the review tool's "Show all" mode is how you revisit
  // rows you've already decided on.
  openBtn.disabled = false;

  stopBtn.disabled = !running;
  // Drives the marching-border animation (launcher.css) — the only signal that
  // the review server is actually alive now that the status text is gone.
  stopBtn.classList.toggle("is-live", !!running);
}

function showReviewError(message) {
  setStatus("error", `Review tool: ${message}`);
}

async function refreshReviewStatus() {
  try {
    const res = await fetch("/api/review/status");
    const data = await res.json();
    updateReviewUI(data.running, data.data_dir, data.pending);
  } catch (e) {
    // Leave the last known count on the button rather than replacing it with
    // an error — a momentarily unreachable launcher says nothing about how
    // many crossings are waiting.
  }
}

async function handleReviewOpen() {
  const openBtn = el("review-open-btn");
  openBtn.disabled = true;
  openBtn.textContent = "Starting…";
  try {
    const res = await fetch("/api/review/start", { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      showReviewError(data.error || "failed to start.");
      updateReviewUI(false, data.data_dir);
      return;
    }
    window.open(data.url, "_blank");
    updateReviewUI(true, data.data_dir);
  } catch (e) {
    showReviewError(`failed to start: ${e}`);
    updateReviewUI(false, null);
  }
}

async function handleReviewStop() {
  el("review-stop-btn").disabled = true;
  try {
    const res = await fetch("/api/review/stop", { method: "POST" });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      showReviewError(data.error || "failed to shut down.");
    }
  } catch (e) {
    showReviewError(`failed to shut down: ${e}`);
  }
  await refreshReviewStatus();
}

// --- Tripwire editor widget (docs/SPEC.md §2.8.1) -----------------------
//
// tools/profile_editor/app.py, opened and tracked exactly like the review tool
// above (run_launcher/app.py's _ManagedTool handles both). Simpler on this side
// for two reasons: there's no count to put on the button, and the tool takes no
// --data-dir, so its only state is up/down.
//
// Its row is relocated under the "Camera setup" dropdown by init() rather than
// living where the markup puts it — see launcher.html.

function updateEditorUI(running) {
  const stopBtn = el("editor-stop-btn");
  stopBtn.disabled = !running;
  // Same marching border as the review tool's shut-down button (launcher.css's
  // .is-live). Both children are detached, so for both of them this is the only
  // indication the server is still up after you've closed its tab.
  stopBtn.classList.toggle("is-live", !!running);
}

function showEditorError(message) {
  setStatus("error", `Tripwire editor: ${message}`);
}

async function refreshEditorStatus() {
  try {
    const res = await fetch("/api/editor/status");
    const data = await res.json();
    updateEditorUI(data.running);
  } catch (e) {
    // Momentarily unreachable launcher — leave the button as it is and retry
    // on the next tick, same as the review poll.
  }
}

async function handleEditorOpen() {
  const openBtn = el("editor-open-btn");
  openBtn.disabled = true;
  const label = openBtn.textContent;
  openBtn.textContent = "Starting…";
  try {
    const res = await fetch("/api/editor/start", { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      showEditorError(data.error || "failed to start.");
      updateEditorUI(false);
      return;
    }
    window.open(data.url, "_blank");
    updateEditorUI(true);
  } catch (e) {
    showEditorError(`failed to start: ${e}`);
    updateEditorUI(false);
  } finally {
    openBtn.textContent = label;
    openBtn.disabled = false;
  }
}

async function handleEditorStop() {
  el("editor-stop-btn").disabled = true;
  try {
    const res = await fetch("/api/editor/stop", { method: "POST" });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      showEditorError(data.error || "failed to shut down.");
    }
  } catch (e) {
    showEditorError(`failed to shut down: ${e}`);
  }
  await refreshEditorStatus();
}

// --- Helper-tool polling ------------------------------------------------
//
// One timer for both helper tools rather than one each: they're polled at the
// same interval for the same reason, and two timers drifting against each other
// is just two chances to leak one.

function startHelperToolPolling() {
  if (helperPollTimer !== null) return;
  helperPollTimer = setInterval(() => {
    refreshReviewStatus();
    refreshEditorStatus();
  }, REVIEW_POLL_MS);
}

// A "Phone tuner widget" block sat here until 2026-07-29: a third
// independently-tracked subprocess (open/stop, status polling) for
// tools/phone_tuner/, the slider UI over the pose-geometry phone
// heuristic. Removed with that heuristic (docs/SPEC.md §2.4).

// --- Init ------------------------------------------------------------


async function checkInitialStatus() {

  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    renderQueueList(data.jobs || []);
    if (data.running) {
      setBusy(true);
      setStatus("running", `Running (pid ${data.pid}) — started before this page loaded; ` +
        "output won't backfill, but Stop still works.");
    }

  } catch (e) {
    // Server not reachable yet — ignore, form still renders fine.
  }
}

async function init() {
  const res = await fetch("/api/schema");
  const data = await res.json();
  SCHEMA_FIELDS = data.fields;

  // Only PRIMARY_DESTS render on the main screen; EVERYTHING else goes into
  // the collapsed "Advanced settings" drawer.
  //
  // This replaced a per-field `advanced: true` flag in ENRICHMENT (removed
  // 2026-07-29). The flag had accumulated the wrong default: each new
  // run_vision.py flag arrived un-marked and therefore landed on the main
  // screen, so the everyday form slowly grew to a dozen checkboxes and paths
  // that a normal run never touches. Inverting it to an explicit allowlist
  // means the drawer is where a new flag goes unless someone decides
  // otherwise, which is the right way round.
  const container = el("form-fields");
  const advancedContainer = el("advanced-fields");
  SCHEMA_FIELDS.forEach((field) => {
    const target = PRIMARY_DESTS.has(field.dest) ? container : advancedContainer;
    target.appendChild(renderField(field));
  });

  // Park the tripwire-editor row under the "Camera setup" dropdown. It can't be
  // in the template at that position because the whole field list is generated
  // from /api/schema, and it isn't built inside renderField() because that
  // function has to stay generic — a per-dest special case there is how you end
  // up with the form renderer knowing about individual flags. Moving one node
  // after the fact keeps both properties. If run_vision.py ever drops
  // --profile, the row simply stays where the markup put it (inside the drawer)
  // rather than disappearing along with the field.
  const profileWrap = advancedContainer.querySelector('.field[data-dest="profile"]');
  if (profileWrap) profileWrap.appendChild(el("editor-controls"));

  await loadEnrichedOptions();
  onFormChanged();
  await checkInitialStatus();
  await refreshReviewStatus();
  await refreshEditorStatus();
  startPreviewPolling();
  startQueuePolling();
  startHelperToolPolling();


  el("run-btn").addEventListener("click", handleRun);
  el("stop-btn").addEventListener("click", handleStop);
  el("copy-btn").addEventListener("click", () => {
    navigator.clipboard.writeText(el("command-preview").value);
  });
  el("clear-log-btn").addEventListener("click", () => {
    logCommittedHTML = "";
    logCurrentLine = "";
    el("log").innerHTML = "";
  });
  el("review-open-btn").addEventListener("click", handleReviewOpen);
  el("review-stop-btn").addEventListener("click", handleReviewStop);
  el("editor-open-btn").addEventListener("click", handleEditorOpen);
  el("editor-stop-btn").addEventListener("click", handleEditorStop);
  el("train-btn").addEventListener("click", handleTrainBikeType);
  el("train-phone-btn").addEventListener("click", handleTrainPhoneUse);
}




init();
