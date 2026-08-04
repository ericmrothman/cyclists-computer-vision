/* Chart definitions. This is the file to tweak.
 *
 * The waffle engine lives in waffle.js and takes no per-chart code — every
 * chart below is a config block.
 */

import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7/+esm";
import { DEFAULTS as WAFFLE_DEFAULTS } from "./waffle.js";
import { STREAM_DEFAULTS } from "./stream.js";
import { DEFAULTS as MOSAIC_DEFAULTS } from "./mosaic.js";
import { DEFAULTS as TABLE_DEFAULTS } from "./table.js";

/* ------------------------------------------------------------------
   Palette
   ------------------------------------------------------------------
   Derived from the per-class colors in the review tool
   (python/tools/review_tool/static/review.css) so the story matches the
   tool, then re-stepped to pass the dataviz checks against this page's
   cream surface. Verified ALL CHECKS PASS at:

     node docs/js/vendor/validate_palette.js \
       "#55aee8,#0d8a76,#2f52b8,#b3541f,#7a46b0" \
       --mode light --surface "#f3d7a3"

   Worst adjacent CVD dE 18.0, worst normal-vision dE 19.2.

   BIKE_ORDER is not cosmetic. Adjacency is the colorblind-safety mechanism,
   and it is the exact order the palette was validated in — re-run the
   validator if you reorder it or change a hue.

   The order also carries the argument: the two electric types come first so
   they form one unbroken run at the head of the waffle, which is what the
   group outline rings and annotates.

   electric_citibike sits at 1.75:1 against the cream, under the 3:1 mark
   floor. That is legal only because the chart ships visible value labels
   and a table view. Don't remove both. */

export const SURFACE = "#f3d7a3";

export const BIKE_ORDER = [
  "electric_citibike",
  "other_ebike",
  "regular_citibike",
  "other_road_bike",
  "scooter",
];

export const BIKE_COLORS = {
  electric_citibike: "#55aee8",
  other_ebike: "#0d8a76",
  regular_citibike: "#2f52b8",
  other_road_bike: "#b3541f",
  scooter: "#7a46b0",
};

export const BIKE_LABELS = {
  electric_citibike: "Citi Bike e-bike",
  other_ebike: "Other e-bike",
  regular_citibike: "Citi Bike classic",
  other_road_bike: "Road bike",
  scooter: "Scooter",
};

/* The two electric types, as one thing to ring and annotate. Depends on them
   being adjacent at the head of BIKE_ORDER — the outline traces whatever
   cells they occupy, but only a contiguous run reads as a single group. */
export const ELECTRIC_KEYS = ["electric_citibike", "other_ebike"];

/* Polarity colors for the wrong-way charts — not identity, so these
   deliberately do not reuse the bike hues.

   `correct` differs by form. In a static waffle the correct-way squares are
   background mass, so they take the recessive tan. In the animated stream
   they are their own lane moving the opposite way, so they take a green that
   reads as "with traffic".

   Red/green is normally the pair to avoid, but it validates here:
     "#cf2323,#399a77" --pairs all --surface "#f3d7a3"
   clears the CVD gate (deutan dE 10.4, normal-vision dE 30.1) and direction of
   travel carries the distinction independently of hue. The green sits at 2.48:1
   against the tan surface, under the 3:1 bar — the relief the validator asks
   for is the always-on lane labels (showLaneLabels), so don't turn those off. */
export const DIRECTION_COLORS = {
  wrong: "#ca3103",
  correct: "#b8a077",
};

/* Shared by the animated stream and the mosaic's direction rings — one
   polarity pair for the whole story. */
export const STREAM_COLORS = {
  wrong: "#cf2323",
  correct: "#399a77",
};

export const DIRECTION_LABELS = {
  wrong: "Wrong way",
  correct: "With traffic",
};

export const GHOST_COLOR = "#c9b184";

/* ------------------------------------------------------------------
   Data
   ------------------------------------------------------------------
   CSVs are copies of data/output/csv/. Re-copy them when the numbers
   change. Percent columns in the source files use inconsistent scales
   (0-1 in one file, 0-100 in another), so we read only the raw counts and
   compute shares ourselves. */

export async function loadData() {
  const [byType, wrongWay, rates] = await Promise.all([
    d3.csv("./data/bike_type_percentages.csv", d3.autoType),
    d3.csv("./data/wrong_way_crossing_percentages.csv", d3.autoType),
    d3.csv("./data/phone_crossing_rates.csv", d3.autoType),
  ]);

  const wrongByKey = new Map(wrongWay.map((d) => [d.bike_type, d.crossings_wrong]));
  const totalByKey = new Map(byType.map((d) => [d.bike_type, d.crossings_total]));
  const rateByKey = new Map(rates.map((d) => [d.bike_type, d]));

  /* One row per type for the rank tables: the two numerators beside their
     shared denominator. The pct_ columns in the source file are ignored —
     table.js divides, so the printed rate always matches the printed counts. */
  const rateRow = (key) => {
    const r = rateByKey.get(key);
    return {
      key,
      label: BIKE_LABELS[key],
      total: r.crossings_total,
      wrong: r.crossings_wrong,
      phone: r.phone_crossings_total,
    };
  };

  return {
    /* [{key, label, value}] in BIKE_ORDER, crossings per type */
    byType: BIKE_ORDER.filter((k) => totalByKey.has(k)).map((key) => ({
      key,
      label: BIKE_LABELS[key],
      value: totalByKey.get(key),
    })),
    /* [{key, label, value}] in BIKE_ORDER, wrong-way crossings per type */
    wrongByType: BIKE_ORDER.filter((k) => wrongByKey.has(k)).map((key) => ({
      key,
      label: BIKE_LABELS[key],
      value: wrongByKey.get(key),
    })),
    /* [{key, label, total, wrong, phone}] in BIKE_ORDER — the rank tables
       sort these themselves. */
    rates: BIKE_ORDER.filter((k) => rateByKey.has(k)).map(rateRow),
    totalCrossings: d3.sum(byType, (d) => d.crossings_total),
    totalWrong: d3.sum(wrongWay, (d) => d.crossings_wrong),
    totalPhone: d3.sum(rates, (d) => d.phone_crossings_total),
  };
}

/* ------------------------------------------------------------------
   Chart 1 — every crossing, by bike type
   ------------------------------------------------------------------ */

/* Geometry below is the config dialed in via the debug panel and pasted back.
   Note table:false — the table view is off, so the visible legend values are
   now the ONLY relief for electric_citibike's 1.75:1 fill. Keep directLabels
   on, or turn the table back on. */
export function bikeTypeConfig(data, overrides = {}) {
  return {
    /* Spread the engine defaults so every panel-controlled key exists on the
       config object. Without this a control the config omits renders from the
       default but displays as unset in the panel — the two silently disagree. */
    ...WAFFLE_DEFAULTS,
    target: "#chart-bike-types",
    data: data.byType,
    colors: BIKE_COLORS,
    surface: SURFACE,
    unit: 1,
    columns: 25,
    cellGap: 7,
    cellRadius: 0,
    cellShape: "circle",
    fill: "row",
    startCorner: "top-left",
    blockMode: "contiguous",
    legend: "bottom",
    valueFormat: "pct",
    directLabels: true,
    table: false,
    /* {pct} is computed from the data, so the copy can't drift from the
       chart the way a typed-in number would. */
    groups: [
      { keys: ELECTRIC_KEYS, label: "Electric bikes make up {pct} of all those counted" },
    ],
    groupPad: 0,
    groupRadius: 0,
    groupWidth: 3.25,
    groupDash: "dashed",
    groupLabelPosition: "side",
    groupLabelSide: "right",
    /* Row fill puts the electric block across the top, so the ring's right
       edge at mid-height is the grid edge — the leader reaches it without
       crossing any other type's dots. */
    groupLabelY: 0.52,
    groupAnchorY: 0.5,
    groupLabelDistance: 86,
    groupLabelWidth: 140,
    groupLeaderCurve: -0.5,
    groupLeaderHead: 9,
    title: "About 80% of the 486 bikes counted were classified as electric",
    note: "One dot represents one bike",
    ...overrides,
  };
}

/* ------------------------------------------------------------------
   Wrong-way stream — a rate, not a part-to-whole
   ------------------------------------------------------------------
   Both lanes come off one shared timeline, so the on-screen ratio is
   exact rather than only right on average. See stream.js. */

export function wrongWayStreamConfig(data, overrides = {}) {
  return {
    ...STREAM_DEFAULTS,
    target: "#chart-wrong-way-stream",
    wrong: data.totalWrong,
    correct: data.totalCrossings - data.totalWrong,
    colors: STREAM_COLORS,
    surface: SURFACE,
    dotRadius: 11,
    laneGap: 28,
    height: 305,
    speed: 105,
    spacing: 43,
    jitter: 0.55,
    mode: "loop",
    prefill: true,
    showCounter: false,
    showLaneLabels: true,
    labelAlign: "center",
    labelOffset: 18,
    title: "One in nine cyclists rides against traffic",
    // note:
    //   `${data.totalWrong} of ${data.totalCrossings} riders crossed against ` +
    //   `traffic — about one in nine.`,
    ...overrides,
  };
}

/* ------------------------------------------------------------------
   Rider mosaic — every verified crossing as its own photograph
   ------------------------------------------------------------------
   Not a summary: 490 circles, one per reviewed rider, sliced out of the
   sprite atlas built by python/tools/build_crop_atlas.py. Rebuild the atlas
   whenever the reviewed set changes — the manifest carries its own counts, so
   this config never hardcodes a total.

   The ring, not the fill, carries category here: the fill is the photograph.
   Rings sit on top of arbitrary street imagery rather than the cream surface,
   so the validated palette's surface-contrast guarantee does not cover them.
   That is what ringWidth is for — a 1.5px ring at these cell sizes reads as
   shape, and the legend plus the table view carry the actual numbers. */

export function riderMosaicConfig({ riders, atlas }, overrides = {}) {
  return {
    ...MOSAIC_DEFAULTS,
    target: "#chart-rider-mosaic",
    data: riders,
    atlas,
    colors: BIKE_COLORS,
    typeOrder: BIKE_ORDER,
    typeLabels: BIKE_LABELS,
    directionOrder: ["wrong", "correct"],
    directionColors: STREAM_COLORS,
    directionLabels: DIRECTION_LABELS,
    phoneColor: STREAM_COLORS.wrong,
    mutedColor: GHOST_COLOR,
    surface: SURFACE,
    columns: 22,
    cellGap: 3,
    cellShape: "circle",
    zoom: 1,
    focusX: 0.5,
    focusY: 0.5,
    saturate: 1,
    sort: "time",
    blockMode: "contiguous",
    ring: "type",
    ringWidth: 1.5,
    highlight: "none",
    dimOpacity: 0.25,
    dimGray: true,
    legend: "top",
    table: false,
    title: "Every rider we watched cross",
    note: `One circle is one cyclist, cropped from the frame they crossed in. ${riders.length} reviewed crossings.`,
    ...overrides,
  };
}

/* ------------------------------------------------------------------
   Rank tables — which bike breaks which rule most
   ------------------------------------------------------------------
   Both read the same rows (data.rates) and differ only in which numerator
   they rank on. Counts ride beside every rate on purpose — the smallest
   denominator here is 39, so the rate column alone would let a reader rank
   a type off a handful of sightings. Whole percents for the same reason: a
   tenth of a point is noise at n=39.

   Scooters are dropped: 4 sightings is a denominator, not a rate. The engine
   sums the rows it is given, so the "All bikes" line excludes them too and
   the column still adds up.

   Swatches match BIKE_COLORS so a reader who has seen the waffle doesn't
   need a second legend. They are decoration on top of a labelled row, not
   the only channel, so the surface-contrast floor doesn't bind here. */

const TABLE_KEYS = BIKE_ORDER.filter((k) => k !== "scooter");

const tableRows = (data, field) =>
  data.rates
    .filter((d) => TABLE_KEYS.includes(d.key))
    .map(({ key, label, total, ...rest }) => ({
      key,
      label,
      total,
      value: rest[field],
    }));

export function wrongWayTableConfig(data, overrides = {}) {
  return {
    ...TABLE_DEFAULTS,
    target: "#table-wrong-way",
    data: tableRows(data, "wrong"),
    colors: BIKE_COLORS,
    swatch: "circle",
    typeHead: "Bike type",
    countHead: "Wrong way count",
    totalHead: "Total count",
    rateHead: "Wrong way rate",
    decimals: 0,
    totalRowLabel: "All bikes",
    title: "Electric bikes are more likely to ride against traffic",
    note: "Share of each type's riders who crossed against traffic.",
    ...overrides,
  };
}

export function phoneTableConfig(data, overrides = {}) {
  return {
    ...TABLE_DEFAULTS,
    target: "#table-phone",
    data: tableRows(data, "phone"),
    colors: BIKE_COLORS,
    swatch: "circle",
    typeHead: "Bike type",
    countHead: "Phone count",
    totalHead: "Total count",
    rateHead: "Phone rate",
    decimals: 0,
    totalRowLabel: "All bikes",
    title: "Electric Citi Bikers are more likely to ride with a phone in hand",
    note: "Share of each type's riders seen touching a phone as they crossed.",
    ...overrides,
  };
}

export const CHARTS = {
  bikeTypes: bikeTypeConfig,
  wrongWayStream: wrongWayStreamConfig,
  riderMosaic: riderMosaicConfig,
  wrongWayTable: wrongWayTableConfig,
  phoneTable: phoneTableConfig,
};
