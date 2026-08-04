/* Animated traffic-stream visualization.
 *
 * Two lanes of dots. The bottom lane runs left-to-right (riders going with
 * traffic); the top lane runs right-to-left (wrong-way riders). This is a
 * RATE visualization — the reader watches traffic go by and sees how often a
 * wrong-way rider appears.
 *
 * The ratio is the data, so it is not a knob. Both lanes are emitted from ONE
 * shared timeline: every rider gets a slot, and each slot goes to the top lane
 * or the bottom lane according to a Bresenham-spread flag array. That means
 * every gap in the green lane is a red dot overhead, and the on-screen ratio
 * is exact at all times rather than only correct on average.
 *
 * Direction of travel and lane position carry the wrong/right distinction
 * independently of color, which is what makes the red/green pair legitimate
 * here — motion is the secondary encoding.
 */

const DESIGN_WIDTH = 640;
const SVG_NS = "http://www.w3.org/2000/svg";

export const STREAM_DEFAULTS = {
  wrong: 54,
  correct: 436,

  dotRadius: 7,
  laneGap: 26,
  height: 150,

  speed: 70,      // px per second
  spacing: 34,    // px between consecutive riders in the shared timeline
  jitter: 0.35,   // 0 = metronomic, 1 = very ragged

  mode: "loop",   // loop | once
  prefill: true,  // open mid-flow instead of with an empty stage
  showCounter: true,
  showLaneLabels: true,
  labelAlign: "right", // left | center | right
  labelOffset: 6,      // px gap between a label and its lane of dots

  colors: { wrong: "#ca3103", correct: "#0f7a43" },
  surface: "#f3d7a3",

  title: "",
  note: "",
};

/* Knobs the debug panel exposes. Ratio is deliberately absent — it's data. */
export const CONTROLS = [
  { section: "Motion" },
  { key: "speed", type: "range", min: 10, max: 300, step: 5, label: "speed (px/s)" },
  { key: "spacing", type: "range", min: 8, max: 120, step: 1, label: "spacing (px)" },
  { key: "jitter", type: "range", min: 0, max: 1, step: 0.05, label: "jitter" },

  { section: "Dots" },
  { key: "dotRadius", type: "range", min: 2, max: 20, step: 0.5, label: "dot radius" },
  { key: "laneGap", type: "range", min: 0, max: 90, step: 1, label: "lane gap" },
  { key: "height", type: "range", min: 60, max: 320, step: 5, label: "canvas height" },

  { section: "Playback" },
  { key: "mode", type: "select", options: ["loop", "once"], label: "mode" },
  { key: "prefill", type: "checkbox", label: "start mid-flow" },

  { section: "Labels" },
  { key: "showLaneLabels", type: "checkbox", label: "lane labels" },
  { key: "labelAlign", type: "select", options: ["left", "center", "right"], label: "label align" },
  { key: "labelOffset", type: "range", min: 0, max: 40, step: 1, label: "label offset" },
  { key: "showCounter", type: "checkbox", label: "running counter" },
];

export function readouts(config) {
  const { wrong, correct } = config;
  const total = wrong + correct;
  const every = wrong ? correct / wrong : 0;
  const onScreen = Math.ceil(DESIGN_WIDTH / Math.max(1, config.spacing));
  const perSec = config.speed / Math.max(1, config.spacing);
  const runSec = total / Math.max(0.001, perSec);

  return {
    spacing: {
      text:
        `${wrong} wrong : ${correct} right — 1 every ${every.toFixed(1)} riders ` +
        `(${((wrong / total) * 100).toFixed(1)}%)`,
    },
    speed: {
      text: `~${onScreen} riders on screen · ${perSec.toFixed(1)}/sec · full run ${Math.round(runSec)}s`,
      warn: perSec > 12,
    },
    mode: {
      text:
        config.mode === "once"
          ? `plays all ${total} riders once, then stops`
          : `repeats the ${total}-rider sequence forever`,
    },
  };
}

/* Bresenham spread: exactly `wrong` trues distributed as evenly as possible
 * across `total` slots. Beats random draws, which visibly clump and drift. */
export function wrongFlags(total, wrong) {
  const flags = new Array(total);
  let acc = 0;
  for (let i = 0; i < total; i++) {
    acc += wrong;
    if (acc >= total) {
      acc -= total;
      flags[i] = true;
    } else {
      flags[i] = false;
    }
  }
  return flags;
}

/* Seeded RNG so a given config animates identically every reload — makes the
 * preview reproducible and the tests deterministic. */
function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function stream(userConfig) {
  const cfg = { ...STREAM_DEFAULTS, ...userConfig };
  const node =
    typeof cfg.target === "string" ? document.querySelector(cfg.target) : cfg.target;
  if (!node) throw new Error(`stream: target not found: ${cfg.target}`);

  /* tear down any previous run before re-rendering */
  if (node.__streamStop) node.__streamStop();
  node.replaceChildren();
  node.className = "stream";
  node.style.setProperty("--stream-surface", cfg.surface);

  const total = cfg.wrong + cfg.correct;
  const flags = wrongFlags(total, cfg.wrong);

  const W = DESIGN_WIDTH;
  const H = cfg.height;
  const r = cfg.dotRadius;
  const yWrong = H / 2 - cfg.laneGap / 2;
  const yCorrect = H / 2 + cfg.laneGap / 2;

  /* Title and note read as one block above the stage — the note is the dek
     under the headline, not a footnote hanging off the bottom. */
  if (cfg.title || cfg.note) {
    const head = document.createElement("div");
    head.className = "stream-head";

    if (cfg.title) {
      const t = document.createElement("div");
      t.className = "stream-title";
      t.textContent = cfg.title;
      head.append(t);
    }

    if (cfg.note) {
      const n = document.createElement("div");
      n.className = "stream-note";
      n.textContent = cfg.note;
      head.append(n);
    }

    node.append(head);
  }

  const stage = document.createElement("div");
  stage.className = "stream-stage";
  node.append(stage);

  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", cfg.title || "Animated stream of riders");
  stage.append(svg);

  /* ---- lane labels ----
   * Positioned inside the stage and anchored to the lanes themselves rather
   * than stacked above/below it. `top` is a percentage of the stage height,
   * so the labels track the SVG as it scales and stay glued to their dots at
   * any `height`. The arrow in each label is what keeps the direction
   * readable without relying on hue. */
  if (cfg.showLaneLabels) {
    const laneLabel = (text, color, lane) => {
      const d = document.createElement("div");
      d.className = `stream-lane-label stream-lane-label--${lane}`;
      d.style.color = color;
      d.textContent = text;

      if (lane === "wrong") {
        /* sit above the top of the wrong-way lane */
        d.style.top = `${((yWrong - r) / H) * 100}%`;
        d.style.transform = `translateY(calc(-100% - ${cfg.labelOffset}px))`;
      } else {
        /* sit below the bottom of the with-traffic lane */
        d.style.top = `${((yCorrect + r) / H) * 100}%`;
        d.style.marginTop = `${cfg.labelOffset}px`;
      }

      if (cfg.labelAlign === "left") {
        d.style.left = "0";
      } else if (cfg.labelAlign === "center") {
        d.style.left = "0";
        d.style.right = "0";
        d.style.textAlign = "center";
      } else {
        d.style.right = "0";
        d.style.textAlign = "right";
      }
      return d;
    };

    stage.append(
      laneLabel("← wrong way", cfg.colors.wrong, "wrong"),
      laneLabel("with traffic →", cfg.colors.correct, "correct")
    );
  }

  const counter = document.createElement("div");
  counter.className = "stream-counter";
  if (cfg.showCounter) node.append(counter);

  /* ---- animation state ---- */
  const rand = rng(1337);
  const live = []; // {el, wrong, t0}
  let slot = 0;
  let emittedWrong = 0;
  let emittedCorrect = 0;
  let nextEmit = 0;
  /* `clock` is animation time, not wall time — prefill emits at negative
     timestamps, and a backgrounded tab can't accumulate a huge jump. */
  let clock = 0;
  let lastTs = null;
  let raf = null;
  let done = false;

  const travel = W + 2 * r;
  const baseInterval = () => cfg.spacing / Math.max(1, cfg.speed);

  function emit(now) {
    const isWrong = flags[slot % total];
    slot++;
    if (isWrong) emittedWrong++;
    else emittedCorrect++;

    const c = document.createElementNS(SVG_NS, "circle");
    c.setAttribute("r", r);
    c.setAttribute("cy", isWrong ? yWrong : yCorrect);
    /* position immediately, so prefilled dots are placed even if the first
       frame never runs (reduced motion renders a static frame) */
    const travelled0 = (clock - now) * cfg.speed;
    c.setAttribute("cx", (isWrong ? W + r - travelled0 : -r + travelled0).toFixed(2));
    c.setAttribute("fill", isWrong ? cfg.colors.wrong : cfg.colors.correct);
    c.setAttribute("class", `stream-dot-mark ${isWrong ? "is-wrong" : "is-correct"}`);
    c.setAttribute("data-dir", isWrong ? "wrong" : "correct");
    svg.append(c);
    live.push({ el: c, wrong: isWrong, t0: now });

    const j = 1 + (rand() - 0.5) * 2 * cfg.jitter;
    nextEmit = now + baseInterval() * Math.max(0.15, j);
  }

  function updateCounter() {
    if (!cfg.showCounter) return;
    const seen = emittedWrong + emittedCorrect;
    const pct = seen ? (emittedWrong / seen) * 100 : 0;
    counter.innerHTML =
      `<span class="stream-count"><b style="color:${cfg.colors.wrong}">${emittedWrong}</b> wrong way</span>` +
      `<span class="stream-count"><b style="color:${cfg.colors.correct}">${emittedCorrect}</b> with traffic</span>` +
      `<span class="stream-count stream-count--pct">${pct.toFixed(1)}% wrong way</span>`;
  }

  function frame(ts) {
    const t = ts / 1000;
    if (lastTs === null) lastTs = t;
    /* clamped so a backgrounded tab doesn't resume with one enormous step */
    clock += Math.min(0.1, t - lastTs);
    lastTs = t;

    /* emit — may need several per frame at high speed */
    let guard = 0;
    while (clock >= nextEmit && guard++ < 60) {
      if (cfg.mode === "once" && slot >= total) {
        done = true;
        break;
      }
      emit(clock);
    }

    /* advance + retire */
    for (let i = live.length - 1; i >= 0; i--) {
      const d = live[i];
      const travelled = (clock - d.t0) * cfg.speed;
      const x = d.wrong ? W + r - travelled : -r + travelled;
      d.el.setAttribute("cx", x.toFixed(2));
      if (travelled > travel) {
        d.el.remove();
        live.splice(i, 1);
      }
    }

    updateCounter();

    if (done && live.length === 0) {
      node.classList.add("is-finished");
      raf = null;
      return;
    }
    raf = requestAnimationFrame(frame);
  }

  /* Pre-seed the lanes so the stage opens already full. Without this the
     reader watches an empty box for the ~9s it takes the first dot to cross,
     and — since only 1 rider in 9 is wrong-way — sees no red at all at first.
     Emitting at negative timestamps places each dot exactly where it would be
     had the animation been running all along. */
  if (cfg.prefill) {
    let t = -travel / Math.max(1, cfg.speed);
    let g = 0;
    while (t < 0 && g++ < 2000) {
      emit(t);
      t = nextEmit;
    }
  }

  /* An auto-playing animation is exactly what prefers-reduced-motion is for.
     With no pause control there's nothing to opt back in with, so instead of
     starting paused we leave the prefilled frame standing as a static image
     of the traffic and never start the loop. */
  const reduceMotion =
    typeof window !== "undefined" &&
    window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

  if (reduceMotion) {
    updateCounter();
    node.classList.add("is-static");
  } else {
    raf = requestAnimationFrame(frame);
  }

  node.__streamStop = () => {
    if (raf) cancelAnimationFrame(raf);
    raf = null;
    node.__streamStop = null;
  };

  return {
    config: cfg,
    total,
    stop: node.__streamStop,
    counts: () => ({ wrong: emittedWrong, correct: emittedCorrect }),
  };
}

export default stream;
