// Tripwire editor frontend — docs/SPEC.md §2.8.1.
//
// Deliberately vanilla JS, no build tooling/framework — this is a small,
// local, single-purpose tool (§2.8.1's own stated constraint), not worth
// a bundler for.
//
// Coordinate system: the canvas is always sized to exactly match the
// loaded frame's aspect ratio, and every click is stored as a RATIO
// (pixelX / canvas.width, pixelY / canvas.height) rather than a raw
// pixel — this is precisely vision/camera_profile.py's start_ratio/
// end_ratio/trap_side schema, so no separate pixel<->ratio conversion
// step is needed server-side at all; what's drawn here IS the ratio.

const state = {
  videoPath: null,
  totalFrames: 0,
  image: null,       // current frame's Image object
  lines: [],         // [{name, rule, start_ratio, end_ratio, trap_side, triggering_anchors, correct_direction}]
  drawMode: null,    // null | {type: 'line_start'} | {type: 'line_end', start} | {type: 'trap_point', lineIndex}
};

// Per-rule colours. Deliberately left as they were through the 2026-07-30
// restyle: unlike everything in editor.css, these are drawn on top of an
// arbitrary VIDEO FRAME, not on the UI's own background, so the theme change
// doesn't bear on them. All three are dark enough to carry white text (see
// the label chip in redrawCanvas) and saturated enough to find against
// asphalt.
const RULE_COLORS = {
  bidirectional: '#2a6df5',
  counting_only: '#1a9c4a',
  unconditional_wrong_side: '#d92b2b',
};

// The on-canvas tripwire label. Mono because the name is a literal value
// that ends up in the profile JSON — the same rule the rest of the tool
// follows (tools/_shared/static/type.css). Weight/size are baked in here
// rather than read from the CSS tokens because canvas text can't inherit
// anything; the fallback chain matters for exactly the same reason the CSS
// one does (no internet, maybe no vendored font yet).
const CANVAS_LABEL_PX = 13;
const CANVAS_LABEL_FONT =
  `600 ${CANVAS_LABEL_PX}px "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace`;

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const hintEl = document.getElementById('canvas-hint');

function setHint(text) {
  hintEl.textContent = text;
}

// --- Video / frame loading ------------------------------------------------

async function loadVideoList() {
  const res = await fetch('/api/videos');
  const data = await res.json();
  const sel = document.getElementById('video-select');
  sel.innerHTML = '';
  for (const v of data.videos) {
    const opt = document.createElement('option');
    opt.value = v;
    opt.textContent = v;
    sel.appendChild(opt);
  }
  if (data.videos.length > 0) {
    await onVideoChange();
  }
}

async function onVideoChange() {
  const sel = document.getElementById('video-select');
  state.videoPath = sel.value;
  if (!state.videoPath) return;

  const res = await fetch(`/api/video_info?path=${encodeURIComponent(state.videoPath)}`);
  const info = await res.json();
  if (info.error) {
    setHint(`Error: ${info.error}`);
    return;
  }
  state.totalFrames = info.total_frames;
  const slider = document.getElementById('frame-slider');
  slider.max = Math.max(info.total_frames - 1, 0);
  slider.value = 0;
  document.getElementById('frame-label').textContent = `0 / ${info.total_frames}`;
  await loadFrame(0);
}

async function loadFrame(frameIdx) {
  if (!state.videoPath) return;
  const url = `/api/frame?path=${encodeURIComponent(state.videoPath)}&frame=${frameIdx}`;
  const res = await fetch(url);
  if (!res.ok) {
    setHint(`Error loading frame ${frameIdx}.`);
    return;
  }
  const blob = await res.blob();
  const img = new Image();
  img.onload = () => {
    // Canvas always matches the frame's aspect ratio exactly, capped at
    // 1100px wide for reasonable on-screen display — every click
    // coordinate is stored as canvasPixel/canvas.width|height, so this
    // display size is arbitrary and never touches the saved ratios.
    const displayWidth = Math.min(1100, img.naturalWidth);
    const displayHeight = Math.round(displayWidth * (img.naturalHeight / img.naturalWidth));
    canvas.width = displayWidth;
    canvas.height = displayHeight;
    state.image = img;
    redrawCanvas();
  };
  img.src = URL.createObjectURL(blob);
}

// --- Canvas drawing --------------------------------------------------------

function ratioToPixel(ratio) {
  return [ratio[0] * canvas.width, ratio[1] * canvas.height];
}

function redrawCanvas() {
  if (!state.image) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(state.image, 0, 0, canvas.width, canvas.height);

  state.lines.forEach((line, i) => {
    const color = RULE_COLORS[line.rule] || '#888';
    const [sx, sy] = ratioToPixel(line.start_ratio);
    const [ex, ey] = ratioToPixel(line.end_ratio);

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.fillRect(sx - 4, sy - 4, 8, 8);
    ctx.fillRect(ex - 4, ey - 4, 8, 8);

    // White text on a filled chip in the rule's own colour, rather than the
    // black-text-with-a-white-outline it used to be. Same change, and the
    // same reason, as the burned-in video overlay (vision/overlay.py's
    // _draw_chip): an outline has to fight whatever is behind it and gets
    // muddy over busy footage, while a solid chip brings its own background
    // and reads at any size. It also ties the label to its line by colour
    // without needing a leader.
    ctx.font = CANVAS_LABEL_FONT;
    ctx.textBaseline = 'middle';
    const label = `${i + 1}. ${line.name || '(unnamed)'}`;
    const chipH = CANVAS_LABEL_PX + 7;
    const chipW = ctx.measureText(label).width + 12;
    const chipX = (sx + ex) / 2 + 8;
    const chipY = (sy + ey) / 2 - 8;  // chip's BOTTOM edge
    ctx.fillStyle = color;
    ctx.fillRect(chipX, chipY - chipH, chipW, chipH);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, chipX + 6, chipY - chipH / 2);

    if (line.rule === 'unconditional_wrong_side' && line.trap_side) {
      const [tx, ty] = ratioToPixel(line.trap_side);
      ctx.beginPath();
      ctx.arc(tx, ty, 7, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  });

  // In-progress line while drawing (first point already placed).
  if (state.drawMode && state.drawMode.type === 'line_end') {
    const [sx, sy] = ratioToPixel(state.drawMode.start);
    ctx.strokeStyle = '#999';
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(state.lastMouse ? state.lastMouse[0] : sx, state.lastMouse ? state.lastMouse[1] : sy);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

canvas.addEventListener('mousemove', (e) => {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  state.lastMouse = [(e.clientX - rect.left) * scaleX, (e.clientY - rect.top) * scaleY];
  if (state.drawMode && state.drawMode.type === 'line_end') {
    redrawCanvas();
  }
});

canvas.addEventListener('click', (e) => {
  if (!state.image) return;
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const px = (e.clientX - rect.left) * scaleX;
  const py = (e.clientY - rect.top) * scaleY;
  const ratio = [px / canvas.width, py / canvas.height];

  if (!state.drawMode) return;

  if (state.drawMode.type === 'line_start') {
    state.drawMode = { type: 'line_end', start: ratio };
    setHint('Click the tripwire\'s END point.');
  } else if (state.drawMode.type === 'line_end') {
    const newLine = {
      name: `line_${state.lines.length + 1}`,
      rule: 'counting_only',
      start_ratio: state.drawMode.start,
      end_ratio: ratio,
      trap_side: null,
      triggering_anchors: 'corners',
      correct_direction: 'in',
    };
    state.lines.push(newLine);
    state.drawMode = null;
    setHint('Tripwire added. Set its name/rule in the panel on the right, or draw another.');
    renderLinesList();
    redrawCanvas();
  } else if (state.drawMode.type === 'trap_point') {
    state.lines[state.drawMode.lineIndex].trap_side = ratio;
    state.drawMode = null;
    setHint('Trap point set.');
    renderLinesList();
    redrawCanvas();
  }
});

// --- Lines list panel --------------------------------------------------

function renderLinesList() {
  const container = document.getElementById('lines-list');
  container.innerHTML = '';

  if (state.lines.length === 0) {
    container.innerHTML = '<p class="field-help">No tripwires yet — press "Draw new tripwire" above.</p>';
    return;
  }

  state.lines.forEach((line, i) => {
    const card = document.createElement('div');
    card.className = 'line-card';

    const header = document.createElement('div');
    header.className = 'header';
    header.innerHTML = `<span class="order"><span class="swatch" style="background:${RULE_COLORS[line.rule]}"></span>${i + 1} of ${state.lines.length}</span>`;
    const btnGroup = document.createElement('span');
    const upBtn = mkButton('↑', 'small', () => moveLine(i, -1));
    const downBtn = mkButton('↓', 'small', () => moveLine(i, 1));
    const delBtn = mkButton('✕', 'small danger', () => deleteLine(i));
    btnGroup.append(upBtn, downBtn, delBtn);
    header.appendChild(btnGroup);
    card.appendChild(header);

    card.appendChild(mkRow('Name', mkTextInput(line.name, (v) => { line.name = v; redrawCanvas(); })));

    const ruleSelect = document.createElement('select');
    ['counting_only', 'bidirectional', 'unconditional_wrong_side'].forEach((r) => {
      const opt = document.createElement('option');
      opt.value = r;
      opt.textContent = r;
      if (r === line.rule) opt.selected = true;
      ruleSelect.appendChild(opt);
    });
    ruleSelect.addEventListener('change', () => {
      line.rule = ruleSelect.value;
      renderLinesList();
      redrawCanvas();
    });
    card.appendChild(mkRow('Rule', ruleSelect));

    if (line.rule === 'bidirectional') {
      const dirSelect = document.createElement('select');
      ['in', 'out'].forEach((d) => {
        const opt = document.createElement('option');
        opt.value = d;
        opt.textContent = `${d} = correct`;
        if (d === line.correct_direction) opt.selected = true;
        dirSelect.appendChild(opt);
      });
      dirSelect.addEventListener('change', () => { line.correct_direction = dirSelect.value; });
      card.appendChild(mkRow('Correct direction', dirSelect));
    }

    if (line.rule === 'counting_only' || line.rule === 'bidirectional') {
      const anchorSelect = document.createElement('select');
      ['corners', 'center'].forEach((a) => {
        const opt = document.createElement('option');
        opt.value = a;
        opt.textContent = a;
        if (a === line.triggering_anchors) opt.selected = true;
        anchorSelect.appendChild(opt);
      });
      anchorSelect.addEventListener('change', () => { line.triggering_anchors = anchorSelect.value; });
      card.appendChild(mkRow('Triggering anchors', anchorSelect));
    }

    if (line.rule === 'unconditional_wrong_side') {
      const trapRow = document.createElement('div');
      trapRow.className = 'row trap-row';
      const trapStatus = document.createElement('span');
      trapStatus.className = 'trap-status';
      trapStatus.textContent = line.trap_side
        ? `trap point: (${line.trap_side[0].toFixed(2)}, ${line.trap_side[1].toFixed(2)})`
        : 'no trap point set yet';
      const setTrapBtn = mkButton('Set trap point', 'small', () => {
        state.drawMode = { type: 'trap_point', lineIndex: i };
        setHint(`Click a point on the "wrong-way trap" side of tripwire "${line.name}".`);
      });
      trapRow.append(trapStatus, setTrapBtn);
      card.appendChild(trapRow);
    }

    container.appendChild(card);
  });
}

function mkRow(labelText, control) {
  const row = document.createElement('div');
  row.className = 'row';
  const label = document.createElement('label');
  label.textContent = labelText;
  label.appendChild(control);
  row.appendChild(label);
  return row;
}

function mkTextInput(value, onChange) {
  const input = document.createElement('input');
  input.type = 'text';
  input.value = value;
  input.addEventListener('input', () => onChange(input.value));
  return input;
}

function mkButton(text, cls, onClick) {
  const btn = document.createElement('button');
  btn.textContent = text;
  btn.className = cls;
  btn.type = 'button';
  btn.addEventListener('click', (e) => { e.preventDefault(); onClick(); });
  return btn;
}

function moveLine(i, delta) {
  const j = i + delta;
  if (j < 0 || j >= state.lines.length) return;
  const tmp = state.lines[i];
  state.lines[i] = state.lines[j];
  state.lines[j] = tmp;
  renderLinesList();
  redrawCanvas();
}

function deleteLine(i) {
  state.lines.splice(i, 1);
  renderLinesList();
  redrawCanvas();
}

// --- Profile load/save --------------------------------------------------

async function loadProfileDropdown() {
  const res = await fetch('/api/profiles');
  const data = await res.json();
  const sel = document.getElementById('profile-select');
  sel.innerHTML = '<option value="">-- new profile --</option>';
  for (const name of data.profiles) {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = name;
    sel.appendChild(opt);
  }
}

async function onProfileSelectChange() {
  const sel = document.getElementById('profile-select');
  const name = sel.value;
  if (!name) {
    state.lines = [];
    document.getElementById('profile-name').value = '';
    renderLinesList();
    redrawCanvas();
    return;
  }
  const res = await fetch(`/api/profile?name=${encodeURIComponent(name)}`);
  const data = await res.json();
  if (data.error) {
    setSaveStatus(data.error, false);
    return;
  }
  state.lines = data.lines || [];
  document.getElementById('profile-name').value = name;
  renderLinesList();
  redrawCanvas();
}

function setSaveStatus(text, ok) {
  const el = document.getElementById('save-status');
  el.textContent = text;
  el.className = ok ? 'ok' : 'err';
}

async function saveProfile() {
  const name = document.getElementById('profile-name').value.trim();
  if (!name) {
    setSaveStatus('Enter a profile name first.', false);
    return;
  }
  if (state.lines.length === 0) {
    setSaveStatus('Add at least one tripwire before saving.', false);
    return;
  }

  const profile = { lines: state.lines };
  const res = await fetch('/api/profile', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, profile }),
  });
  const data = await res.json();
  if (data.error) {
    setSaveStatus(`Error: ${data.error}`, false);
  } else {
    setSaveStatus(`Saved to ${data.path}`, true);
    loadProfileDropdown();
  }
}

// --- Wiring --------------------------------------------------------------

document.getElementById('video-select').addEventListener('change', onVideoChange);
document.getElementById('load-frame-btn').addEventListener('click', () => {
  loadFrame(parseInt(document.getElementById('frame-slider').value, 10));
});
document.getElementById('frame-slider').addEventListener('input', (e) => {
  document.getElementById('frame-label').textContent = `${e.target.value} / ${state.totalFrames}`;
});
document.getElementById('frame-slider').addEventListener('change', (e) => {
  loadFrame(parseInt(e.target.value, 10));
});
document.getElementById('new-line-btn').addEventListener('click', () => {
  state.drawMode = { type: 'line_start' };
  setHint('Click the tripwire\'s START point.');
});
document.getElementById('profile-select').addEventListener('change', onProfileSelectChange);
document.getElementById('save-btn').addEventListener('click', saveProfile);

loadVideoList();
loadProfileDropdown();
renderLinesList();
