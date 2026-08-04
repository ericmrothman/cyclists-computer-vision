/* Rank table — a rate per category, sorted worst-first.
 *
 * Same contract as waffle.js / stream.js: this file takes no per-chart code,
 * every table is a config block in charts.js. It renders plain HTML (no d3,
 * no SVG) because a table of five rows is a table.
 *
 * Rows are sorted on the rate, descending. Rate is always computed here from
 * value/total — never read from a pct column — so the ranking can't disagree
 * with the counts printed beside it.
 */

export const DEFAULTS = {
  target: null,
  /* [{key, label, value, total}] — value is the subset (wrong-way, phone),
     total is the denominator (all crossings of that type). */
  data: [],
  colors: {},
  swatch: "circle",       /* "circle" | "square" | "none" */
  typeHead: "Bike type",
  rateHead: "Rate",
  countHead: "Count",
  totalHead: "Total",
  decimals: 0,
  totalRow: true,
  totalRowLabel: "All bikes",
  title: "",
  note: "",
};

const pct = (n, d, decimals) =>
  d > 0 ? `${(100 * n / d).toFixed(decimals)}%` : "—";

export function rankTable(userConfig = {}) {
  const config = { ...DEFAULTS, ...userConfig };
  const { data, colors, decimals } = config;

  const root = document.querySelector(config.target);
  if (!root) throw new Error(`rankTable: no element matches ${config.target}`);

  /* Descending by rate. Ties fall back to the larger denominator so the
     better-evidenced row sits higher. */
  const rows = [...data].sort(
    (a, b) => b.value / b.total - a.value / a.total || b.total - a.total
  );

  const sumValue = rows.reduce((s, d) => s + d.value, 0);
  const sumTotal = rows.reduce((s, d) => s + d.total, 0);

  root.innerHTML = "";
  /* add, not assign — the target may already carry a layout class such as
     .chart-wide from the page. */
  root.classList.add("rank-table");

  if (config.title || config.note) {
    const head = document.createElement("div");
    head.className = "rank-table-head";
    if (config.title) {
      const h = document.createElement("h3");
      h.className = "rank-table-title";
      h.textContent = config.title;
      head.append(h);
    }
    if (config.note) {
      const p = document.createElement("p");
      p.className = "rank-table-note";
      p.textContent = config.note;
      head.append(p);
    }
    root.append(head);
  }

  const table = document.createElement("table");

  /* Counts first, rate last: the reader passes the evidence on the way to the
     number the table is sorted on. */
  const headCells = [
    [config.typeHead, ""],
    [config.countHead, "num"],
    [config.totalHead, "num"],
    [config.rateHead, "num"],
  ];
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const [text, cls] of headCells) {
    const th = document.createElement("th");
    th.textContent = text;
    th.scope = "col";
    if (cls) th.className = cls;
    headRow.append(th);
  }
  thead.append(headRow);
  table.append(thead);

  const tbody = document.createElement("tbody");
  for (const d of rows) {
    const tr = document.createElement("tr");

    const th = document.createElement("th");
    th.scope = "row";
    const cell = document.createElement("span");
    cell.className = "rank-table-type";
    if (config.swatch !== "none") {
      const sw = document.createElement("span");
      sw.className = `rank-table-swatch rank-table-swatch--${config.swatch}`;
      sw.style.background = colors[d.key] ?? "currentColor";
      cell.append(sw);
    }
    cell.append(document.createTextNode(d.label));
    th.append(cell);
    tr.append(th);

    for (const [text, cls] of [
      [d.value.toLocaleString(), "num count"],
      [d.total.toLocaleString(), "num count"],
      [pct(d.value, d.total, decimals), "num rate"],
    ]) {
      const td = document.createElement("td");
      td.className = cls;
      td.textContent = text;
      tr.append(td);
    }

    tbody.append(tr);
  }
  table.append(tbody);

  if (config.totalRow) {
    const tfoot = document.createElement("tfoot");
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = config.totalRowLabel;
    tr.append(th);
    for (const [text, cls] of [
      [sumValue.toLocaleString(), "num count"],
      [sumTotal.toLocaleString(), "num count"],
      [pct(sumValue, sumTotal, decimals), "num rate"],
    ]) {
      const td = document.createElement("td");
      td.className = cls;
      td.textContent = text;
      tr.append(td);
    }
    tfoot.append(tr);
    table.append(tfoot);
  }

  root.append(table);

  return { rows, sumValue, sumTotal };
}
