/* Generic debug control panel — preview pages only, gated behind ?debug.
 *
 * Rule: this file contains no rendering code. Every control mutates the same
 * config object the viz already consumes and re-renders through the same
 * function, so the panel can never drift from the real chart.
 *
 * Each visualization supplies its own control spec (see CONTROLS in
 * waffle.js / stream.js), so this panel is shared, not forked.
 */

import { validate, contrast } from "./vendor/validate_palette.js";

export const SURFACES = {
  "page cream": "#f3d7a3",
  white: "#ffffff",
  dark: "#1a1a19",
};

const el = (tag, attrs = {}, children = []) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of [].concat(children)) node.append(c);
  return node;
};

export function mountDebugPanel({
  config,
  controls,
  /* { keys, labels, pairs } — `pairs` picks the CVD pairlist: "adjacent" for
     forms where only neighbouring categories touch (stacks, contiguous waffle
     blocks), "all" where any two marks can sit side by side. */
  colors = null,
  readouts = () => ({}),
  actions = [], // [{label, run}] — extra buttons, e.g. Restart
  render,
  mount,
  storeKey,
}) {
  /* Only panel-owned keys are persisted and emitted, so story copy
     (title, note, data, target) stays in the config module. */
  const panelKeys = controls
    .filter((c) => c.key)
    .map((c) => c.key)
    .concat(colors ? ["colors", "surface"] : ["surface"]);

  const load = () => {
    try {
      return JSON.parse(localStorage.getItem(storeKey)) || {};
    } catch {
      return {};
    }
  };
  const save = () => {
    const out = {};
    for (const k of panelKeys) if (k in config) out[k] = config[k];
    localStorage.setItem(storeKey, JSON.stringify(out));
  };

  Object.assign(config, load());
  document.body.style.setProperty("--preview-surface", config.surface);
  document.body.classList.toggle("is-dark-surface", config.surface === SURFACES.dark);
  render();

  const panel = el("aside", { class: "debug-panel" });
  const readoutNodes = {};
  const rerender = () => {
    save();
    render();
    refresh();
  };

  panel.append(el("h2", { text: "Controls" }));

  /* ---- controls from the spec ---- */
  for (const c of controls) {
    if (c.section) {
      panel.append(el("h3", { text: c.section }));
      continue;
    }

    const row = el("label", { class: "debug-row" });
    row.append(el("span", { class: "debug-label", text: c.label || c.key }));

    if (c.type === "select") {
      const input = el("select");
      for (const o of c.options) input.append(el("option", { value: o, text: o }));
      input.value = String(config[c.key]);
      input.addEventListener("change", () => {
        config[c.key] = input.value === "false" ? false : input.value === "true" ? true : input.value;
        rerender();
      });
      row.append(input);
    } else if (c.type === "checkbox") {
      const input = el("input", { type: "checkbox" });
      input.checked = !!config[c.key];
      input.addEventListener("change", () => {
        config[c.key] = input.checked;
        rerender();
      });
      row.append(input);
    } else {
      const input = el("input", { type: "range", min: c.min, max: c.max, step: c.step });
      input.value = config[c.key];
      const out = el("output", { class: "debug-value", text: config[c.key] });
      input.addEventListener("input", () => {
        config[c.key] = +input.value;
        out.textContent = input.value;
        rerender();
      });
      row.append(input, out);
    }

    panel.append(row);

    /* a readout slot lives directly under its control */
    const slot = el("p", { class: "debug-readout" });
    readoutNodes[c.key] = slot;
    panel.append(slot);
  }

  /* ---- surface ---- */
  panel.append(el("h3", { text: "Surface" }));
  const chips = el("div", { class: "debug-chips" });
  for (const [name, hex] of Object.entries(SURFACES)) {
    const chip = el("button", { class: "debug-chip", text: name, "data-hex": hex });
    chip.addEventListener("click", () => {
      config.surface = hex;
      document.body.style.setProperty("--preview-surface", hex);
      document.body.classList.toggle("is-dark-surface", hex === SURFACES.dark);
      chips.querySelectorAll(".debug-chip").forEach((b) =>
        b.classList.toggle("is-active", b.dataset.hex === hex)
      );
      rerender();
    });
    chip.classList.toggle("is-active", config.surface === hex);
    chips.append(chip);
  }
  panel.append(chips);

  /* ---- colors + live validation ---- */
  let colorRows = null;
  let verdict = null;

  if (colors) {
    panel.append(el("h3", { text: "Colors" }));
    colorRows = el("div", { class: "debug-colors" });

    for (const key of colors.keys) {
      const row = el("div", { class: "debug-color-row", "data-key": key });
      const swatch = el("input", { type: "color", value: config.colors[key] });
      const hex = el("input", { type: "text", class: "debug-hex", value: config.colors[key] });
      const name = el("span", { class: "debug-color-name", text: colors.labels[key] });
      const ratio = el("span", { class: "debug-ratio" });

      const apply = (v) => {
        if (!/^#[0-9a-f]{6}$/i.test(v)) return;
        config.colors = { ...config.colors, [key]: v };
        swatch.value = v;
        hex.value = v;
        rerender();
      };
      swatch.addEventListener("input", () => apply(swatch.value));
      hex.addEventListener("change", () => apply(hex.value.trim()));

      row.append(swatch, name, hex, ratio);
      colorRows.append(row);
    }
    panel.append(colorRows);

    verdict = el("div", { class: "debug-verdict" });
    panel.append(verdict);
  }

  /* ---- actions ---- */
  const actionRow = el("div", { class: "debug-actions" });
  const copyBtn = el("button", { class: "debug-btn", text: "Copy config as JSON" });
  copyBtn.addEventListener("click", async () => {
    const out = {};
    for (const k of panelKeys) out[k] = config[k];
    await navigator.clipboard.writeText(JSON.stringify(out, null, 2));
    copyBtn.textContent = "Copied";
    setTimeout(() => (copyBtn.textContent = "Copy config as JSON"), 1600);
  });
  actionRow.append(copyBtn);

  const resetBtn = el("button", { class: "debug-btn debug-btn--ghost", text: "Reset" });
  resetBtn.addEventListener("click", () => {
    localStorage.removeItem(storeKey);
    location.reload();
  });
  actionRow.append(resetBtn);
  panel.append(actionRow);

  if (actions.length) {
    const extra = el("div", { class: "debug-actions" });
    for (const a of actions) {
      const btn = el("button", { class: "debug-btn debug-btn--ghost", text: a.label });
      btn.addEventListener("click", () => {
        a.run(config);
        refresh();
      });
      extra.append(btn);
    }
    panel.append(extra);
  }

  /* ---- live readouts + validation ---- */
  function refresh() {
    const r = readouts(config) || {};
    for (const [key, node] of Object.entries(readoutNodes)) {
      const v = r[key];
      node.textContent = v ? v.text : "";
      node.style.display = v ? "" : "none";
      node.classList.toggle("is-warn", !!(v && v.warn));
    }

    if (!colors) return;

    const palette = colors.keys.map((k) => config.colors[k]);
    for (const row of colorRows.querySelectorAll(".debug-color-row")) {
      const c = contrast(config.colors[row.dataset.key], config.surface);
      const out = row.querySelector(".debug-ratio");
      out.textContent = `${c.toFixed(2)}:1`;
      out.className = `debug-ratio ${c >= 3 ? "is-pass" : "is-warn"}`;
    }

    const mode = config.surface === SURFACES.dark ? "dark" : "light";
    const { report, ok } = validate(palette, {
      mode,
      surface: config.surface,
      pairs: colors.pairs || "adjacent",
    });
    verdict.innerHTML = "";
    verdict.append(
      el("div", {
        class: `debug-verdict-head ${ok ? "is-pass" : "is-fail"}`,
        text: ok ? "ALL CHECKS PASS" : "FAILED — fix the marked checks",
      })
    );
    for (const [label, state, msg] of report) {
      const s =
        state === true || state === "pass"
          ? "pass"
          : state === false || state === "fail"
            ? "fail"
            : "warn";
      verdict.append(
        el("div", { class: "debug-check" }, [
          el("span", { class: `debug-badge is-${s}`, text: s.toUpperCase() }),
          el("span", { class: "debug-check-label", text: label }),
          el("span", { class: "debug-check-msg", text: msg }),
        ])
      );
    }
  }

  mount.append(panel);
  refresh();
  return { refresh };
}
