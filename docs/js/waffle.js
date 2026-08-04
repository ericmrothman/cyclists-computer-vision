/* Waffle chart engine.
 *
 * One square = `unit` observations. Categories are laid out as contiguous
 * blocks in the order given — that order is also the order the palette was
 * CVD-validated in, so don't reorder one without re-checking the other.
 *
 * Everything is driven by the config object; there is no per-chart code.
 * See charts.js for the chart definitions.
 */

import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7/+esm";

/* Design width in px. The SVG uses this as its viewBox width and scales to
 * whatever the container actually is, so `gap` reads as "px at a 640px column"
 * — an intuitive unit for the debug panel to expose. */
const DESIGN_WIDTH = 640;

export const DEFAULTS = {
  unit: 1,
  columns: 35,
  cellGap: 3,
  cellRadius: 2,
  cellShape: "rounded",     // square | rounded | circle
  fill: "row",              // row (row-major) | column (column-major)
  startCorner: "top-left",  // top-left | bottom-left
  blockMode: "contiguous",  // contiguous | newRow (each category starts a fresh row)
  legend: "top",            // top | bottom | right | false
  valueFormat: "both",      // count | pct | both
  directLabels: true,
  table: true,
  surface: "#f3d7a3",
  ghostKeys: [],
  ghostColor: "#c9b184",
  /* [{ keys, label }] — ring a run of categories so it can be annotated as
     one thing. Story copy, so it lives in charts.js, not in the panel. */
  groups: [],
  groupPad: 4,              // px outside the cell edge, at design width
  groupRadius: 10,          // outline corner radius
  groupWidth: 1,            // stroke px, unscaled by container width
  groupDash: "solid",       // solid | dashed | dotted
  groupLabelPosition: "side", // side | above | below | none
  /* The side annotation hangs outside the SVG box rather than taking a gutter
     out of it, so the grid keeps the full column width and stays centred. All
     of these are design-width px or 0-1 fractions of the grid height, so the
     annotation scales with the chart. */
  groupLabelSide: "right",  // right | left
  groupLabelY: 0.3,         // where the text sits, as a fraction of grid height
  groupAnchorY: 0.3,        // where the arrow lands on the outline
  groupLabelDistance: 26,   // gap between the grid edge and the text
  groupLabelWidth: 140,
  groupLeaderCurve: 0,      // -1..1, bow perpendicular to the leader
  groupLeaderHead: 7,       // arrowhead length, 0 for none
  title: "",
  note: "",
};

/* Knobs the debug panel exposes for this viz. Anything not listed here
 * (data, title, note, target) stays in charts.js as story copy. */
export const CONTROLS = [
  { section: "Geometry" },
  { key: "columns", type: "range", min: 10, max: 70, step: 1 },
  { key: "cellGap", type: "range", min: 0, max: 12, step: 0.5, label: "cell gap" },
  { key: "cellRadius", type: "range", min: 0, max: 8, step: 0.5, label: "corner radius" },
  { key: "cellShape", type: "select", options: ["square", "rounded", "circle"], label: "cell shape" },

  { section: "Unit" },
  { key: "unit", type: "range", min: 1, max: 20, step: 1, label: "crossings per square" },

  { section: "Layout" },
  { key: "fill", type: "select", options: ["row", "column"], label: "fill direction" },
  { key: "startCorner", type: "select", options: ["top-left", "bottom-left"], label: "start corner" },
  { key: "blockMode", type: "select", options: ["contiguous", "newRow"], label: "block mode" },

  { section: "Labels" },
  { key: "legend", type: "select", options: ["top", "bottom", "right", "false"], label: "legend position" },
  { key: "valueFormat", type: "select", options: ["count", "pct", "both"], label: "value format" },
  { key: "directLabels", type: "checkbox", label: "direct labels" },
  { key: "table", type: "checkbox", label: "table view" },

  { section: "Group outline" },
  { key: "groupPad", type: "range", min: 0, max: 16, step: 0.5, label: "outline padding" },
  { key: "groupRadius", type: "range", min: 0, max: 24, step: 1, label: "outline radius" },
  { key: "groupWidth", type: "range", min: 0.25, max: 4, step: 0.25, label: "outline weight" },
  { key: "groupDash", type: "select", options: ["solid", "dashed", "dotted"], label: "outline style" },
  {
    key: "groupLabelPosition",
    type: "select",
    options: ["side", "above", "below", "none"],
    label: "annotation",
  },
  { key: "groupLabelSide", type: "select", options: ["right", "left"], label: "side" },
  { key: "groupLabelY", type: "range", min: 0, max: 1, step: 0.02, label: "label height" },
  { key: "groupAnchorY", type: "range", min: 0, max: 1, step: 0.02, label: "arrow target" },
  { key: "groupLabelDistance", type: "range", min: 0, max: 160, step: 2, label: "label distance" },
  { key: "groupLabelWidth", type: "range", min: 70, max: 280, step: 5, label: "label width" },
  { key: "groupLeaderCurve", type: "range", min: -1, max: 1, step: 0.05, label: "leader curve" },
  { key: "groupLeaderHead", type: "range", min: 0, max: 16, step: 0.5, label: "arrowhead" },
];

/* Readouts shown under their control in the panel. */
export function readouts(config) {
  const cols = Math.round(config.columns);
  const squares = Math.round(config.data.reduce((s, d) => s + d.value / config.unit, 0));
  const rows = Math.ceil(squares / cols);
  const exact = squares % cols === 0;
  return {
    columns: {
      text: exact
        ? `${cols} × ${rows} — exact fit`
        : `${cols} × ${rows} — ragged last row (${squares % cols} of ${cols})`,
      warn: !exact,
    },
    unit: {
      text:
        config.unit === 1
          ? `${squares} squares, one per crossing`
          : `${squares} squares at ${config.unit} crossings each`,
    },
    /* The side annotation is drawn outside the SVG, so this is how much room
       the page column needs beside the chart before it gets clipped. */
    groupLabelDistance: {
      text: `reaches ${Math.round(
        ((config.groupLabelDistance + config.groupLabelWidth) / DESIGN_WIDTH) * 100
      )}% of the chart width past the grid edge`,
    },
  };
}

/* Largest-remainder allocation, so the squares sum to exactly the rounded
 * total instead of drifting. A no-op at unit:1 with integer counts, but the
 * unit != 1 charts will need it. */
function allocate(data, unit) {
  const raw = data.map((d) => d.value / unit);
  const floors = raw.map(Math.floor);
  const total = Math.round(d3.sum(raw));
  const counts = floors.slice();

  let remainder = total - d3.sum(floors);
  const byFraction = raw
    .map((r, i) => [r - floors[i], i])
    .sort((a, b) => b[0] - a[0]);

  for (let k = 0; remainder > 0 && byFraction.length; k++, remainder--) {
    counts[byFraction[k % byFraction.length][1]]++;
  }
  return { counts, total };
}

/* Expand categories into a flat list of cells, each carrying its category.
 * In newRow mode a category's start index is rounded up to a row boundary,
 * which leaves holes — hence `slot` (grid position) separate from cell order. */
function buildCells(data, counts, columns, blockMode) {
  const cells = [];
  let slot = 0;

  data.forEach((d, i) => {
    if (blockMode === "newRow" && slot % columns !== 0) {
      slot = Math.ceil(slot / columns) * columns;
    }
    for (let k = 0; k < counts[i]; k++) {
      cells.push({ slot: slot++, datum: d, indexInCategory: k });
    }
  });

  return cells;
}

function positionOf(slot, { columns, rows, fill, startCorner }) {
  let row, col;
  if (fill === "column") {
    col = Math.floor(slot / rows);
    row = slot % rows;
  } else {
    row = Math.floor(slot / columns);
    col = slot % columns;
  }
  if (startCorner === "bottom-left") row = rows - 1 - row;
  return { row, col };
}

/* ------------------------------------------------------------------
   Group outline
   ------------------------------------------------------------------
   A group is contiguous in slot order, but column-major fill turns that run
   into a staircase rather than a rectangle, so this traces the real border of
   the occupied cells instead of assuming a shape. Same code therefore works
   for either fill direction, either start corner, and newRow mode.

   Occupancy is keyed "row,col". Grid point (c, r) is the top-left corner of
   cell (r, c), so the four cells around a point are (r-1,c-1) (r-1,c)
   (r,c-1) (r,c). */

const cellKey = (r, c) => `${r},${c}`;

/* Every grid edge with a cell on exactly one side, stitched into closed
   loops. Loops come out clockwise in screen coordinates; a group with a hole
   in it yields more than one. */
function traceLoops(occupied) {
  const has = (r, c) => occupied.has(cellKey(r, c));
  const edges = new Map(); // "c,r" of the start point -> [end points]
  const push = (c1, r1, c2, r2) => {
    const k = `${c1},${r1}`;
    if (!edges.has(k)) edges.set(k, []);
    edges.get(k).push([c2, r2]);
  };

  for (const key of occupied) {
    const [r, c] = key.split(",").map(Number);
    if (!has(r - 1, c)) push(c, r, c + 1, r); //     top,    rightwards
    if (!has(r, c + 1)) push(c + 1, r, c + 1, r + 1); // right,  downwards
    if (!has(r + 1, c)) push(c + 1, r + 1, c, r + 1); // bottom, leftwards
    if (!has(r, c - 1)) push(c, r + 1, c, r); //         left,   upwards
  }

  const loops = [];
  for (const startKey of [...edges.keys()]) {
    while ((edges.get(startKey) || []).length) {
      const loop = [];
      let key = startKey;
      /* Walk edge to edge, consuming each, until we arrive back at the
         start. Push the point we are leaving, so the loop is the vertices in
         order. */
      do {
        const outs = edges.get(key);
        if (!outs || !outs.length) break; // open chain — can't happen on a cell set
        const [nc, nr] = outs.pop();
        const [c, r] = key.split(",").map(Number);
        loop.push({ c, r });
        key = `${nc},${nr}`;
      } while (key !== startKey);
      if (loop.length > 2) loops.push(loop);
    }
  }
  return loops;
}

/* Push a vertex outward by `pad`. The x push is set by whichever vertical
   edge meets the point (the group is on one side of it), the y push by the
   horizontal one; an axis with cells on both sides is mid-run and stays put.
   Convex corners move out diagonally, reflex corners into the notch — which
   is exactly what offsetting both incident edges outward produces. */
function padVertex({ c, r }, occupied, pad) {
  const has = (rr, cc) => occupied.has(cellKey(rr, cc));
  const nw = has(r - 1, c - 1), ne = has(r - 1, c);
  const sw = has(r, c - 1), se = has(r, c);

  let dx = 0, dy = 0;
  if (sw !== se) dx = sw ? pad : -pad;
  else if (nw !== ne) dx = nw ? pad : -pad;
  if (ne !== se) dy = ne ? pad : -pad;
  else if (nw !== sw) dy = nw ? pad : -pad;
  return { dx, dy };
}

/* Drop the collinear points along each straight run, so the corner radius
   applies at real corners instead of being clamped to half a cell. */
function dropCollinear(points) {
  const n = points.length;
  const out = points.filter((v, i) => {
    const p = points[(i - 1 + n) % n], q = points[(i + 1) % n];
    return Math.abs((v.x - p.x) * (q.y - v.y) - (v.y - p.y) * (q.x - v.x)) > 1e-6;
  });
  return out.length > 2 ? out : points;
}

function roundedPath(points, radius) {
  if (points.length < 3) return "";
  const n = points.length;
  const num = (v) => Math.round(v * 100) / 100;
  const at = (a, b, d) => {
    const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const t = Math.min(d / len, 0.5);
    return `${num(a.x + (b.x - a.x) * t)},${num(a.y + (b.y - a.y) * t)}`;
  };

  let d = "";
  for (let i = 0; i < n; i++) {
    const prev = points[(i - 1 + n) % n], v = points[i], next = points[(i + 1) % n];
    const r = Math.min(
      radius,
      Math.hypot(v.x - prev.x, v.y - prev.y) / 2,
      Math.hypot(next.x - v.x, next.y - v.y) / 2
    );
    d += `${i === 0 ? "M" : "L"}${at(v, prev, r)}`;
    if (r > 0.01) d += `Q${num(v.x)},${num(v.y)} ${at(v, next, r)}`;
  }
  return `${d}Z`;
}

const clamp01 = (v) => Math.min(1, Math.max(0, +v || 0));

/* Leader from the label to the arrow target. `curve` bows it perpendicular to
   that line, so the control is the same whichever side the label is on and
   whether the two ends line up or not. The arrowhead follows the curve's
   tangent at the target rather than assuming horizontal. */
function leaderPath(from, to, curve, head) {
  const n = (v) => Math.round(v * 10) / 10;
  const dx = to.x - from.x, dy = to.y - from.y;
  const len = Math.hypot(dx, dy) || 1;
  const bow = curve * len * 0.3;
  /* Control point: the midpoint, pushed along the perpendicular. */
  const cx = (from.x + to.x) / 2 - (dy / len) * bow;
  const cy = (from.y + to.y) / 2 + (dx / len) * bow;

  let d = Math.abs(bow) < 0.5
    ? `M${n(from.x)},${n(from.y)}L${n(to.x)},${n(to.y)}`
    : `M${n(from.x)},${n(from.y)}Q${n(cx)},${n(cy)} ${n(to.x)},${n(to.y)}`;

  if (head > 0.5) {
    const tx = to.x - (Math.abs(bow) < 0.5 ? from.x : cx);
    const ty = to.y - (Math.abs(bow) < 0.5 ? from.y : cy);
    const tl = Math.hypot(tx, ty) || 1;
    const ux = tx / tl, uy = ty / tl;
    const bx = to.x - ux * head, by = to.y - uy * head;
    const w = head * 0.55;
    d += `M${n(bx - uy * w)},${n(by + ux * w)}L${n(to.x)},${n(to.y)}` +
      `L${n(bx + uy * w)},${n(by - ux * w)}`;
  }
  return d;
}

function formatValue(d, total, valueFormat) {
  const pct = total ? (d.value / total) * 100 : 0;
  const pctText = pct >= 10 ? `${Math.round(pct)}%` : `${pct.toFixed(1)}%`;
  if (valueFormat === "count") return `${d.value}`;
  if (valueFormat === "pct") return pctText;
  return `${d.value} · ${pctText}`;
}

export function waffle(userConfig) {
  const cfg = { ...DEFAULTS, ...userConfig };
  const root = d3.select(
    typeof cfg.target === "string" ? document.querySelector(cfg.target) : cfg.target
  );
  if (root.empty()) throw new Error(`waffle: target not found: ${cfg.target}`);

  root.selectAll("*").remove();
  root.classed("waffle", true).style("--waffle-surface", cfg.surface);

  const data = cfg.data.filter((d) => d.value > 0);
  const { counts, total } = allocate(data, cfg.unit);
  const grandTotal = d3.sum(data, (d) => d.value);

  const columns = Math.max(1, Math.round(cfg.columns));
  const cells = buildCells(data, counts, columns, cfg.blockMode);
  const slots = cells.length ? cells[cells.length - 1].slot + 1 : 0;
  const rows = Math.max(1, Math.ceil(slots / columns));

  if (cells.length !== total) {
    console.warn(
      `waffle: rendered ${cells.length} squares but allocation expected ${total}`
    );
  }

  const gap = cfg.cellGap;
  const cellSize = (DESIGN_WIDTH - (columns - 1) * gap) / columns;
  const height = rows * cellSize + (rows - 1) * gap;

  const colorFor = (d) =>
    cfg.ghostKeys.includes(d.key) ? cfg.ghostColor : cfg.colors[d.key];

  /* ---- header ----
   * Title and note read as one block above the chart, matching the stream:
   * the note is the dek under the headline, not a footnote hanging off the
   * bottom. */
  if (cfg.title || cfg.note) {
    const head = root.append("div").attr("class", "waffle-head");
    if (cfg.title) head.append("div").attr("class", "waffle-title").text(cfg.title);
    if (cfg.note) head.append("div").attr("class", "waffle-note").text(cfg.note);
  }

  /* ---- legend ---- */
  const legendData = data.map((d, i) => ({ ...d, count: counts[i] }));

  const renderLegend = (parent) => {
    const legend = parent
      .append("div")
      .attr("class", `waffle-legend waffle-legend--${cfg.legend}`);

    const items = legend
      .selectAll("div")
      .data(legendData)
      .join("div")
      .attr("class", "waffle-legend-item")
      .attr("data-key", (d) => d.key);

    items
      .append("span")
      .attr("class", `waffle-swatch waffle-swatch--${cfg.cellShape}`)
      .style("background", colorFor);

    items.append("span").attr("class", "waffle-legend-label").text((d) => d.label);

    if (cfg.directLabels) {
      items
        .append("span")
        .attr("class", "waffle-legend-value")
        .text((d) => formatValue(d, grandTotal, cfg.valueFormat));
    }
    return legend;
  };

  /* legend:right needs grid and legend side by side */
  const body = root
    .append("div")
    .attr("class", `waffle-body waffle-body--${cfg.legend}`);

  if (cfg.legend === "top") renderLegend(body);

  const gridWrap = body.append("div").attr("class", "waffle-grid");

  const svg = gridWrap
    .append("svg")
    .attr("viewBox", `0 0 ${DESIGN_WIDTH} ${height}`)
    .attr("role", "img")
    .attr("aria-label", cfg.title || "Waffle chart")
    .attr("preserveAspectRatio", "xMidYMid meet");

  const shape = cfg.cellShape;
  const radius =
    shape === "circle" ? cellSize / 2 : shape === "square" ? 0 : cfg.cellRadius;

  const geo = { columns, rows, fill: cfg.fill, startCorner: cfg.startCorner };

  const occupancyOf = (subset) =>
    new Set(
      subset.map((c) => {
        const { row, col } = positionOf(c.slot, geo);
        return cellKey(row, col);
      })
    );

  /* Border of a set of cells, in px. Grid point -> px is measured from the
     cell edge: half the gap gets us to the midpoint between neighbours, `pad`
     past it. At pad 0 the shapes of two neighbouring sets therefore tile
     exactly, with no seam between them. */
  const outlineOf = (occupied, pad) => {
    const toPx = ({ c, r }) => {
      const { dx, dy } = padVertex({ c, r }, occupied, pad);
      return {
        x: c * (cellSize + gap) - gap / 2 + dx,
        y: r * (cellSize + gap) - gap / 2 + dy,
      };
    };
    return traceLoops(occupied).map((loop) => dropCollinear(loop.map(toPx)));
  };

  svg
    .selectAll("rect")
    .data(cells)
    .join("rect")
    .attr("class", "waffle-cell")
    .attr("data-key", (c) => c.datum.key)
    .attr("x", (c) => positionOf(c.slot, geo).col * (cellSize + gap))
    .attr("y", (c) => positionOf(c.slot, geo).row * (cellSize + gap))
    .attr("width", cellSize)
    .attr("height", cellSize)
    .attr("rx", radius)
    .attr("ry", radius)
    .attr("fill", (c) => colorFor(c.datum));

  /* ---- group outlines ----
   * Drawn after the cells so the line sits over the gaps, and stroked with
   * non-scaling-stroke so "thin" stays thin at any container width. */
  for (const group of cfg.groups || []) {
    const keys = new Set(group.keys);
    const members = cells.filter((c) => keys.has(c.datum.key));
    if (!members.length) continue;

    const occupied = occupancyOf(members);
    const loops = outlineOf(occupied, cfg.groupPad);
    const d = loops.map((loop) => roundedPath(loop, cfg.groupRadius)).join(" ");

    /* Dash lengths are multiples of the stroke weight, so the pattern keeps
       its proportions at any outline weight. non-scaling-stroke puts them in
       screen px, which is also what keeps the dashes even as the chart scales. */
    const w = cfg.groupWidth;
    const dash = {
      dashed: [w * 3.2, w * 2.2],
      dotted: [0.01, w * 2.4],
    }[cfg.groupDash];

    svg
      .append("path")
      .attr("class", "waffle-group-outline")
      .attr("d", d)
      .attr("fill", "none")
      .attr("stroke-width", w)
      .attr("stroke-dasharray", dash ? dash.join(" ") : null)
      .attr("stroke-linecap", cfg.groupDash === "dotted" ? "round" : null)
      .attr("vector-effect", "non-scaling-stroke");

    if (!group.label || cfg.groupLabelPosition === "none") continue;

    const value = d3.sum(
      data.filter((dd) => keys.has(dd.key)),
      (dd) => dd.value
    );
    const pct = grandTotal ? (value / grandTotal) * 100 : 0;
    const text = group.label
      .replace("{pct}", pct >= 10 ? `${Math.round(pct)}%` : `${pct.toFixed(1)}%`)
      .replace("{count}", value)
      .replace("{total}", grandTotal);

    const pos = cfg.groupLabelPosition;
    const pts = loops.flat();

    /* The label is HTML — page typography, not viewBox-scaled type — but it is
       placed in % of the SVG box, so it stays locked to the shape it points at
       however wide the chart renders. */
    if (pos !== "side") {
      const x0 = d3.min(pts, (p) => p.x);
      const label =
        pos === "above" ? gridWrap.insert("div", "svg") : gridWrap.append("div");
      label
        .attr("class", `waffle-group-label waffle-group-label--${pos}`)
        .style("margin-left", `${(x0 / DESIGN_WIDTH) * 100}%`)
        .style("width", `${((d3.max(pts, (p) => p.x) - x0) / DESIGN_WIDTH) * 100}%`)
        .text(text);
      continue;
    }

    /* The arrow lands on the outline at the row the target slider picks,
       rather than on the bounding box, so it always touches the real edge of
       the shape — including the far side of a staircase step. */
    const dir = cfg.groupLabelSide === "left" ? -1 : 1;
    const ay = clamp01(cfg.groupAnchorY) * height;
    const row = Math.min(rows - 1, Math.max(0, Math.floor((ay + gap / 2) / (cellSize + gap))));
    const colsInRow = [];
    for (const k of occupied) {
      const [r, c] = k.split(",").map(Number);
      if (r === row) colsInRow.push(c);
    }
    if (!colsInRow.length) continue; // the group doesn't reach this row

    const col = dir > 0 ? Math.max(...colsInRow) : Math.min(...colsInRow);
    const ax =
      dir > 0
        ? (col + 1) * (cellSize + gap) - gap / 2 + cfg.groupPad
        : col * (cellSize + gap) - gap / 2 - cfg.groupPad;

    /* Everything from here sits outside the viewBox on one side. The SVG is
       overflow:visible and the label is absolutely positioned past 100%, so
       the grid keeps the full column width — the annotation is what breaks
       out. The page column has to have that much room beside it. */
    const boxX =
      dir > 0
        ? DESIGN_WIDTH + cfg.groupLabelDistance
        : -cfg.groupLabelDistance - cfg.groupLabelWidth;
    const ly = clamp01(cfg.groupLabelY) * height;
    const lx = dir > 0 ? boxX - 8 : boxX + cfg.groupLabelWidth + 8;

    const leader = leaderPath(
      { x: lx, y: ly },
      { x: ax, y: ay },
      cfg.groupLeaderCurve,
      cfg.groupLeaderHead
    );

    /* Drawn twice: a surface-colored halo under the ink, so the line stays
       readable where it crosses the dots between the group and the edge. */
    svg
      .append("path")
      .attr("class", "waffle-group-leader-halo")
      .attr("d", leader)
      .attr("fill", "none")
      .attr("stroke", cfg.surface)
      .attr("stroke-width", cfg.groupWidth * 3.5)
      .attr("vector-effect", "non-scaling-stroke");

    svg
      .append("path")
      .attr("class", "waffle-group-leader")
      .attr("d", leader)
      .attr("fill", "none")
      .attr("stroke-width", cfg.groupWidth)
      .attr("vector-effect", "non-scaling-stroke");

    gridWrap
      .append("div")
      .attr("class", `waffle-group-label waffle-group-label--side waffle-group-label--${cfg.groupLabelSide}`)
      .style("left", `${(boxX / DESIGN_WIDTH) * 100}%`)
      .style("width", `${(cfg.groupLabelWidth / DESIGN_WIDTH) * 100}%`)
      .style("top", `${(ly / height) * 100}%`)
      .text(text);
  }

  if (cfg.legend === "bottom" || cfg.legend === "right") renderLegend(body);

  /* ---- tooltip ----
   * One hit shape per category rather than one per dot. The tooltip is a
   * category readout anyway, and hovering dot by dot meant every gap between
   * circles fired a mouseleave. Traced at pad 0 so the blocks tile with no
   * seam: the pointer is always inside exactly one of them. */
  const tooltip = root.append("div").attr("class", "waffle-tooltip").style("opacity", 0);

  const hits = svg.append("g").attr("class", "waffle-hits");

  data.forEach((datum, idx) => {
    const members = cells.filter((c) => c.datum.key === datum.key);
    if (!members.length) return;

    hits
      .append("path")
      .attr(
        "d",
        outlineOf(occupancyOf(members), 0)
          .map((loop) => roundedPath(loop, 0))
          .join(" ")
      )
      .attr("fill", "transparent")
      .attr("fill-rule", "evenodd")
      .on("mouseenter", () => {
        root.classed("is-hovering", true);
        root.selectAll("[data-key]").classed("is-dimmed", function () {
          return this.getAttribute("data-key") !== datum.key;
        });
        tooltip
          .style("opacity", 1)
          .html(
            `<span class="waffle-tooltip-swatch" style="background:${colorFor(datum)}"></span>` +
              `<strong>${datum.label}</strong>` +
              `<span class="waffle-tooltip-value">${formatValue(datum, grandTotal, "both")}</span>` +
              (cfg.unit === 1 ? "" : `<span class="waffle-tooltip-unit">${counts[idx]} squares</span>`)
          );
      })
      .on("mousemove", (event) => {
        const [x, y] = d3.pointer(event, root.node());
        tooltip.style("left", `${x}px`).style("top", `${y}px`);
      })
      .on("mouseleave", () => {
        root.classed("is-hovering", false);
        root.selectAll("[data-key]").classed("is-dimmed", false);
        tooltip.style("opacity", 0);
      });
  });

  /* ---- table view ----
   * Required relief for the sub-3:1 swatches (see the palette notes in the
   * plan) — a real <details>, not a screen-reader-only table. */
  if (cfg.table) {
    const details = root.append("details").attr("class", "waffle-table");
    details.append("summary").text("Show the numbers");
    const table = details.append("table");
    table
      .append("thead")
      .append("tr")
      .selectAll("th")
      .data(["", "Category", "Crossings", "Share"])
      .join("th")
      .text((d) => d);

    const tr = table
      .append("tbody")
      .selectAll("tr")
      .data(legendData)
      .join("tr");

    tr.append("td")
      .append("span")
      .attr("class", "waffle-swatch")
      .style("background", colorFor);
    tr.append("td").text((d) => d.label);
    tr.append("td").attr("class", "num").text((d) => d.value);
    tr.append("td")
      .attr("class", "num")
      .text((d) => `${((d.value / grandTotal) * 100).toFixed(1)}%`);

    const foot = table.append("tfoot").append("tr");
    foot.append("td");
    foot.append("td").text("Total");
    foot.append("td").attr("class", "num").text(grandTotal);
    foot.append("td").attr("class", "num").text("100%");
  }

  return { config: cfg, squares: cells.length, rows, columns, cellSize, total: grandTotal };
}

export default waffle;
