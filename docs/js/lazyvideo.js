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
 * The hero opts out of hydration: it ships with real src/poster attributes so
 * it starts loading during HTML parse rather than waiting on a callback.
 */

const HYDRATE_MARGIN = "300px";

function hydrate(video) {
  const { src, poster } = video.dataset;
  if (poster) {
    video.poster = poster;
    delete video.dataset.poster;
  }
  if (src) {
    video.src = src;
    delete video.dataset.src;
    video.load();
  }
}

/* play() rejects if the browser declines autoplay (or if the element is torn
   down mid-promise). Nothing to recover — the poster stays up. */
function play(video) {
  video.play().catch(() => {});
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
      if (entry.isIntersecting) play(entry.target);
      else entry.target.pause();
    }
  });

  for (const video of videos) {
    /* An already-hydrated element (the hero) only needs play/pause. */
    if (video.dataset.src) hydrator.observe(video);
    player.observe(video);
  }
}
