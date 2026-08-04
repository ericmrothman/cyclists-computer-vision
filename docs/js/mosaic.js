/* Photo-mosaic engine — one circle per rider, sliced out of a sprite atlas.
 *
 * Same contract as waffle.js: everything is driven by the config object, there
 * is no per-chart code here, and the debug panel mutates that same object.
 * See charts.js for the chart definition and build_crop_atlas.py for the atlas.
 *
 * Canvas rather than DOM. 490 cells that redraw on every slider drag is more
 * than layout wants to do, and clipping a sprite into a circle is one
 * ctx.clip() instead of a wrapper element per cell.
 */

/* Design width in px — the drawing coordinate system. The canvas backing
 * store is scaled to whatever the container actually is, so `cellGap` reads as
 * "px at a 640px column", matching waffle.js. */
const DESIGN_WIDTH = 640;

export const DEFAULTS = {
  columns: 22,
  cellGap: 3,
  cellRadius: 4,
  cellShape: "circle",      // circle | rounded | square
  zoom: 1,                  // >1 crops further into each tile
  focusY: 0.5,              // which point of the tile lands at cell centre
  focusX: 0.5,
  sort: "time",             // time | type | direction | phone | video | shuffle
  blockMode: "contiguous",  // contiguous | newRow (each group starts a fresh row)
  ring: "type",             // none | type | direction | phone
  ringWidth: 1.5,
  saturate: 1,
  highlight: "none",        // none | wrong | phone
  dimOpacity: 0.25,
  dimGray: true,
  legend: "top",
  table: false,
  surface: "#f3d7a3",
  previewSize: 108,   // px edge of the crop shown in the hover tooltip
  phoneColor: "#ca3103",
  mutedColor: "#b8a077",
  title: "",
  note: "",
};

/* Knobs the debug panel exposes. Anything not listed (data, atlas, title,
 * note, target) stays in charts.js as story copy. */
export const CONTROLS = [
  { section: "Geometry" },
  { key: "columns", type: "range", min: 8, max: 45, step: 1 },
  { key: "cellGap", type: "range", min: 0, max: 12, step: 0.5, label: "cell gap" },
  { key: "cellShape", type: "select", options: ["circle", "rounded", "square"], label: "cell shape" },
  { key: "cellRadius", type: "range", min: 0, max: 16, step: 0.5, label: "corner radius" },

  { section: "Framing" },
  { key: "zoom", type: "range", min: 1, max: 2.5, step: 0.05, label: "crop zoom" },
  { key: "focusX", type: "range", min: 0, max: 1, step: 0.02, label: "focus x" },
  { key: "focusY", type: "range", min: 0, max: 1, step: 0.02, label: "focus y" },
  { key: "saturate", type: "range", min: 0, max: 1.6, step: 0.05, label: "saturation" },

  { section: "Order" },
  { key: "sort", type: "select", options: ["time", "type", "direction", "phone", "video", "shuffle"], label: "sort by" },
  { key: "blockMode", type: "select", options: ["contiguous", "newRow"], label: "block mode" },

  { section: "Marking" },
  { key: "ring", type: "select", options: ["none", "type", "direction", "phone"], label: "ring color" },
  { key: "ringWidth", type: "range", min: 0, max: 5, step: 0.25, label: "ring width" },
  { key: "highlight", type: "select", options: ["none", "wrong", "phone"], label: "highlight" },
  { key: "dimOpacity", type: "range", min: 0.05, max: 1, step: 0.05, label: "dim opacity" },
  { key: "dimGray", type: "checkbox", label: "dim desaturates" },

  { section: "Labels" },
  { key: "legend", type: "select", options: ["top", "bottom", "right", "false"], label: "legend position" },
  { key: "table", type: "checkbox", label: "table view" },
];

/* ---------- grouping ----------
   One place that answers "which bucket is this rider in", for sorting, ring
   color and the legend alike, so the three can never disagree. */

const GROUPERS = {
  type: (r) => r.type,
  direction: (r) => r.dir,
  phone: (r) => (r.phone ? "phone" : "no_phone"),
  video: (r) => r.video,
};

const PHONE_KEYS = ["phone", "no_phone"];

function groupKeys(mode, cfg) {
  if (mode === "type") return cfg.typeOrder;
  if (mode === "direction") return cfg.directionOrder;
  if (mode === "phone") return PHONE_KEYS;
  if (mode === "video") return [...new Set(cfg.data.map((r) => r.video))].sort();
  return [];
}

function labelFor(mode, key, cfg) {
  if (mode === "type") return cfg.typeLabels[key] || key;
  if (mode === "direction") return cfg.directionLabels[key] || key;
  if (mode === "phone") return key === "phone" ? "On a phone" : "Not on a phone";
  return key;
}

function colorFor(mode, key, cfg) {
  if (mode === "type") return cfg.colors[key];
  if (mode === "direction") return cfg.directionColors[key];
  if (mode === "phone") return key === "phone" ? cfg.phoneColor : cfg.mutedColor;
  return cfg.mutedColor;
}

/* Deterministic scatter — a real shuffle would reorder on every slider drag. */
function scatterKey(i) {
  let h = (i + 1) * 2654435761;
  h ^= h >>> 15;
  h = Math.imul(h, 2246822519);
  h ^= h >>> 13;
  return h >>> 0;
}

/* Riders in draw order, each tagged with the grid slot it occupies. In newRow
   mode a group's start is rounded up to a row boundary, which leaves holes —
   hence `slot` (grid position) separate from draw order. */
function ordered(cfg, columns) {
  const rows = cfg.data.map((r, i) => ({ ...r, index: i }));
  const mode = cfg.sort;

  let list;
  if (mode === "time") {
    list = rows;
  } else if (mode === "shuffle") {
    list = rows.slice().sort((a, b) => scatterKey(a.index) - scatterKey(b.index));
  } else {
    const keys = groupKeys(mode, cfg);
    const rank = new Map(keys.map((k, i) => [k, i]));
    const get = GROUPERS[mode];
    /* Array.prototype.sort is stable, so riders stay chronological inside
       each group without a second sort key. */
    const rankOf = (r) => (rank.has(get(r)) ? rank.get(get(r)) : keys.length);
    list = rows.slice().sort((a, b) => rankOf(a) - rankOf(b));
  }

  const grouped = mode !== "time" && mode !== "shuffle";
  const get = grouped ? GROUPERS[mode] : null;
  let slot = 0;
  let prev = null;

  return list.map((r) => {
    if (grouped && cfg.blockMode === "newRow") {
      const key = get(r);
      if (prev !== null && key !== prev && slot % columns !== 0) {
        slot = Math.ceil(slot / columns) * columns;
      }
      prev = key;
    }
    return { ...r, slot: slot++ };
  });
}

function isHighlit(r, highlight) {
  if (highlight === "wrong") return r.dir === "wrong";
  if (highlight === "phone") return r.phone;
  return true;
}

/* ---------- readouts for the debug panel ---------- */

export function readouts(config) {
  const cols = Math.round(config.columns);
  const n = config.data.length;
  /* Re-run the real layout rather than n/cols — newRow leaves holes, and a
     readout that disagrees with the chart is worse than no readout. */
  const cells = ordered(config, cols);
  const slots = cells.length ? cells[cells.length - 1].slot + 1 : 0;
  const gridRows = Math.max(1, Math.ceil(slots / cols));
  const lastRow = slots % cols;
  const out = {
    columns: {
      text: lastRow === 0
        ? `${cols} × ${gridRows} — exact fit`
        : `${cols} × ${gridRows} — ragged last row (${lastRow} of ${cols})`,
      warn: lastRow !== 0,
    },
  };

  if (config.sort !== "time" && config.sort !== "shuffle") {
    const get = GROUPERS[config.sort];
    const counts = new Map();
    for (const r of config.data) counts.set(get(r), (counts.get(get(r)) || 0) + 1);
    out.sort = {
      text: groupKeys(config.sort, config)
        .filter((k) => counts.has(k))
        .map((k) => `${labelFor(config.sort, k, config)} ${counts.get(k)}`)
        .join(" · "),
    };
  }

  if (config.highlight !== "none") {
    const hit = config.data.filter((r) => isHighlit(r, config.highlight)).length;
    out.highlight = {
      text: `${hit} of ${n} riders — ${((hit / n) * 100).toFixed(1)}%`,
    };
  }
  return out;
}

/* ---------- drawing ---------- */

function cellPath(ctx, x, y, size, shape, radius) {
  ctx.beginPath();
  if (shape === "circle") {
    ctx.arc(x + size / 2, y + size / 2, size / 2, 0, Math.PI * 2);
  } else if (shape === "square") {
    ctx.rect(x, y, size, size);
  } else {
    ctx.roundRect(x, y, size, size, Math.min(radius, size / 2));
  }
}

export function mosaic(userConfig) {
  const cfg = { ...DEFAULTS, ...userConfig };
  const root =
    typeof cfg.target === "string" ? document.querySelector(cfg.target) : cfg.target;
  if (!root) throw new Error(`mosaic: target not found: ${cfg.target}`);

  /* The debug panel re-renders on every slider tick, so tear down the previous
     pass's observer or they pile up on detached canvases. */
  root._mosaicObserver?.disconnect();
  root.innerHTML = "";
  root.className = "mosaic";
  root.style.setProperty("--mosaic-surface", cfg.surface);

  const columns = Math.max(1, Math.round(cfg.columns));
  const cells = ordered(cfg, columns);
  const slots = cells.length ? cells[cells.length - 1].slot + 1 : 0;
  const gridRows = Math.max(1, Math.ceil(slots / columns));

  const gap = cfg.cellGap;
  const cellSize = (DESIGN_WIDTH - (columns - 1) * gap) / columns;
  const designHeight = gridRows * cellSize + (gridRows - 1) * gap;

  if (cfg.title) {
    const h = document.createElement("div");
    h.className = "mosaic-title";
    h.textContent = cfg.title;
    root.append(h);
  }

  const body = document.createElement("div");
  body.className = `mosaic-body mosaic-body--${cfg.legend}`;
  root.append(body);

  /* ---- legend ---- */
  const legendMode = cfg.ring !== "none" ? cfg.ring : null;

  const renderLegend = () => {
    if (!legendMode) return;
    const counts = new Map();
    const get = GROUPERS[legendMode];
    for (const r of cfg.data) counts.set(get(r), (counts.get(get(r)) || 0) + 1);

    const legend = document.createElement("div");
    legend.className = `mosaic-legend mosaic-legend--${cfg.legend}`;
    for (const key of groupKeys(legendMode, cfg).filter((k) => counts.has(k))) {
      const item = document.createElement("div");
      item.className = "mosaic-legend-item";
      const dot = document.createElement("span");
      dot.className = "mosaic-legend-dot";
      dot.style.borderColor = colorFor(legendMode, key, cfg);
      const label = document.createElement("span");
      label.textContent = labelFor(legendMode, key, cfg);
      const value = document.createElement("span");
      value.className = "mosaic-legend-value";
      value.textContent = counts.get(key);
      item.append(dot, label, value);
      legend.append(item);
    }
    body.append(legend);
  };

  if (cfg.legend === "top") renderLegend();

  const gridWrap = document.createElement("div");
  gridWrap.className = "mosaic-grid";
  body.append(gridWrap);

  const canvas = document.createElement("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute(
    "aria-label",
    cfg.title || `Photo grid of ${cfg.data.length} cyclists`
  );
  canvas.style.aspectRatio = `${DESIGN_WIDTH} / ${designHeight}`;
  gridWrap.append(canvas);

  if (cfg.legend === "bottom" || cfg.legend === "right") renderLegend();

  const ctx = canvas.getContext("2d");
  const { tile, atlasColumns } = cfg.atlas;

  const draw = () => {
    /* Lay out in design units and let the backing store absorb both the
       container width and the device pixel ratio. */
    const cssWidth = gridWrap.clientWidth || DESIGN_WIDTH;
    const scale = cssWidth / DESIGN_WIDTH;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(designHeight * scale * dpr);
    ctx.setTransform(scale * dpr, 0, 0, scale * dpr, 0, 0);
    ctx.clearRect(0, 0, DESIGN_WIDTH, designHeight);

    /* Source sub-rect inside the tile: zoom shrinks it, focus slides it. */
    const src = tile / cfg.zoom;
    const offX = (tile - src) * cfg.focusX;
    const offY = (tile - src) * cfg.focusY;
    const ringMode = cfg.ring;

    for (const c of cells) {
      const col = c.slot % columns;
      const row = Math.floor(c.slot / columns);
      const x = col * (cellSize + gap);
      const y = row * (cellSize + gap);

      const lit = isHighlit(c, cfg.highlight);
      const filters = [];
      if (cfg.saturate !== 1) filters.push(`saturate(${cfg.saturate})`);
      if (!lit && cfg.dimGray) filters.push("grayscale(1)");

      ctx.save();
      ctx.globalAlpha = lit ? 1 : cfg.dimOpacity;
      ctx.filter = filters.length ? filters.join(" ") : "none";
      cellPath(ctx, x, y, cellSize, cfg.cellShape, cfg.cellRadius);
      ctx.clip();
      ctx.drawImage(
        cfg.atlas.image,
        (c.index % atlasColumns) * tile + offX,
        Math.floor(c.index / atlasColumns) * tile + offY,
        src,
        src,
        x,
        y,
        cellSize,
        cellSize
      );
      ctx.restore();

      if (ringMode !== "none" && cfg.ringWidth > 0) {
        const w = cfg.ringWidth;
        ctx.save();
        ctx.globalAlpha = lit ? 1 : cfg.dimOpacity;
        ctx.lineWidth = w;
        ctx.strokeStyle = colorFor(ringMode, GROUPERS[ringMode](c), cfg);
        cellPath(ctx, x + w / 2, y + w / 2, cellSize - w, cfg.cellShape, cfg.cellRadius);
        ctx.stroke();
        ctx.restore();
      }
    }
  };

  draw();

  /* Redraw at the new width when the column resizes. */
  const observer = new ResizeObserver(draw);
  observer.observe(gridWrap);
  root._mosaicObserver = observer;

  /* ---- tooltip ---- */
  const tooltip = document.createElement("div");
  tooltip.className = "mosaic-tooltip";
  tooltip.style.opacity = 0;
  root.append(tooltip);

  const bySlot = new Map(cells.map((c) => [c.slot, c]));

  const hitTest = (event) => {
    const rect = canvas.getBoundingClientRect();
    const scale = rect.width / DESIGN_WIDTH;
    const x = (event.clientX - rect.left) / scale;
    const y = (event.clientY - rect.top) / scale;
    const col = Math.floor(x / (cellSize + gap));
    const row = Math.floor(y / (cellSize + gap));
    if (col < 0 || col >= columns || row < 0 || row >= gridRows) return null;
    const dx = x - col * (cellSize + gap);
    const dy = y - row * (cellSize + gap);
    if (dx > cellSize || dy > cellSize) return null; // in the gap
    if (cfg.cellShape === "circle") {
      const r = cellSize / 2;
      if ((dx - r) ** 2 + (dy - r) ** 2 > r * r) return null;
    }
    return bySlot.get(row * columns + col) || null;
  };

  canvas.addEventListener("mousemove", (event) => {
    const c = hitTest(event);
    if (!c) {
      tooltip.style.opacity = 0;
      canvas.style.cursor = "default";
      return;
    }
    canvas.style.cursor = "crosshair";

    const p = cfg.previewSize;
    const mins = Math.floor(c.t / 60);
    const secs = (c.t % 60).toFixed(1).padStart(4, "0");
    tooltip.innerHTML =
      `<span class="mosaic-tooltip-thumb" style="` +
      `width:${p}px;height:${p}px;` +
      `background-image:url('${cfg.atlas.url}');` +
      `background-size:${atlasColumns * p}px auto;` +
      `background-position:-${(c.index % atlasColumns) * p}px -${Math.floor(c.index / atlasColumns) * p}px">` +
      `</span>` +
      `<span class="mosaic-tooltip-text">` +
      `<strong>${cfg.typeLabels[c.type] || c.type}</strong>` +
      `<span class="mosaic-tooltip-dir" style="color:${cfg.directionColors[c.dir]}">` +
      `${cfg.directionLabels[c.dir] || c.dir}</span>` +
      `<span class="mosaic-tooltip-meta">${c.video.replace("cycling-computer-vision_", "")} · ${mins}:${secs}</span>` +
      `</span>`;

    const rootRect = root.getBoundingClientRect();
    tooltip.style.opacity = 1;
    tooltip.style.left = `${event.clientX - rootRect.left}px`;
    tooltip.style.top = `${event.clientY - rootRect.top}px`;
  });

  canvas.addEventListener("mouseleave", () => {
    tooltip.style.opacity = 0;
  });

  /* ---- note ---- */
  if (cfg.note) {
    const note = document.createElement("div");
    note.className = "mosaic-note";
    note.textContent = cfg.note;
    root.append(note);
  }

  /* ---- table view ----
     The circles carry no readable value, so this is the numeric relief —
     a real <details>, same as the waffle. */
  if (cfg.table) {
    const counts = new Map();
    for (const r of cfg.data) {
      const k = r.type;
      const e = counts.get(k) || { total: 0, wrong: 0, phone: 0 };
      e.total++;
      if (r.dir === "wrong") e.wrong++;
      if (r.phone) e.phone++;
      counts.set(k, e);
    }
    const details = document.createElement("details");
    details.className = "mosaic-table";
    const rowsHtml = cfg.typeOrder
      .filter((k) => counts.has(k))
      .map((k) => {
        const e = counts.get(k);
        return (
          `<tr><td><span class="mosaic-swatch" style="background:${cfg.colors[k]}"></span></td>` +
          `<td>${cfg.typeLabels[k]}</td><td class="num">${e.total}</td>` +
          `<td class="num">${e.wrong}</td><td class="num">${e.phone}</td></tr>`
        );
      })
      .join("");
    const n = cfg.data.length;
    details.innerHTML =
      `<summary>Show the numbers</summary><table>` +
      `<thead><tr><th></th><th>Type</th><th>Riders</th><th>Wrong way</th><th>On a phone</th></tr></thead>` +
      `<tbody>${rowsHtml}</tbody>` +
      `<tfoot><tr><td></td><td>Total</td><td class="num">${n}</td>` +
      `<td class="num">${cfg.data.filter((r) => r.dir === "wrong").length}</td>` +
      `<td class="num">${cfg.data.filter((r) => r.phone).length}</td></tr></tfoot></table>`;
    root.append(details);
  }

  return {
    config: cfg,
    canvas,
    redraw: draw,
    riders: cells.length,
    columns,
    rows: gridRows,
    cellSize,
  };
}

/* ---------- atlas loading ---------- */

/* Resolves to { image, url, tile, atlasColumns, atlasRows } plus the rider
   rows, which is exactly what mosaic() wants on cfg.atlas / cfg.data. */
export async function loadAtlas(manifestUrl) {
  const manifest = await fetch(manifestUrl).then((r) => {
    if (!r.ok) throw new Error(`mosaic: cannot load ${manifestUrl} (${r.status})`);
    return r.json();
  });
  const url = new URL(manifest.atlas, new URL(manifestUrl, location.href)).href;
  const image = await new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`mosaic: cannot load atlas ${url}`));
    img.src = url;
  });
  return {
    riders: manifest.riders,
    atlas: {
      image,
      url,
      tile: manifest.tile,
      atlasColumns: manifest.atlasColumns,
      atlasRows: manifest.atlasRows,
    },
  };
}

export default mosaic;
