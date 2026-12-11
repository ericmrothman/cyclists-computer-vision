/* Lazy background video — replaces the Bunny iframe embeds.
 *
 * Every clip on the page is a muted, looping, uncontrollable decoration, so the
 * full Bunny player (1MB of JS, re-parsed per iframe) bought us nothing. These
 * are plain <video> elements pointed at Bunny's MP4 renditions instead.
 *
 * Two observers, two different jobs:
 *   hydrate — swaps data-src/data-poster onto the element, 300px before it
 *             scrolls in, so nothing downloads until it's nearly needed
 *   play    — starts/stops playback at the viewport edge, so offscreen clips
 *             aren't burning a decode loop
 *
 * Inside a cross-origin iframe, browsers ignore rootMargin on the implicit
 * root, so hydrate and play fire at the same edge: hydrate switches preload to
 * "auto" and starts playback if the clip is already in view.
 */

const HYDRATE_MARGIN = "300px";
const inView = new WeakSet();

/* play() rejects if the browser declines autoplay (or if the element is torn
   down mid-promise). Nothing to recover — the poster stays up. */
function play(video) {
  video.play().catch(() => {});
}

function hydrate(video) {
  const { src, poster } = video.dataset;
  if (poster) {
    video.poster = poster;
    delete video.dataset.poster;
  }
  if (src) {
    video.preload = "auto";
    video.src = src;
    delete video.dataset.src;
    video.load();
    if (inView.has(video)) play(video);
  }
}

export function lazyVideo(selector = "video.bg-video") {
  const videos = Array.from(document.querySelectorAll(selector));
  if (!videos.length) return;

  const hydrator = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        hydrate(entry.target);
        hydrator.unobserve(entry.target);
      }
    },
    { rootMargin: HYDRATE_MARGIN },
  );

  const player = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      const video = entry.target;
      if (entry.isIntersecting) {
        inView.add(video);
        if (video.dataset.src) hydrate(video);
        play(video);
      } else {
        inView.delete(video);
        video.pause();
      }
    }
  });

  for (const video of videos) {
    video.addEventListener("canplay", () => {
      if (inView.has(video) && video.paused) play(video);
    });
    /* An already-hydrated element (the hero) only needs play/pause. */
    if (video.dataset.src) hydrator.observe(video);
    player.observe(video);
  }
}
