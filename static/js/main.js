(function () {
  const D = window.DEDIT, $ = id => document.getElementById(id);
  const hero = $("hero-trace"), LOOP = renderTrace.LOOP, frozen = new URLSearchParams(location.search).get("t");
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  let now = 0, last = null, visible = true, raf = 0;
  const still = () => frozen !== null ? +frozen : calm.matches ? LOOP : null;
  function tick(ts) {
    raf = 0;
    if (last !== null) now = (now + Math.min(ts - last, 100) / 1000) % LOOP;
    last = ts; renderTrace(hero, now); start();
  }
  function start() {
    if (still() !== null) { cancelAnimationFrame(raf); raf = 0; renderTrace(hero, still()); }
    else if (visible && !raf) raf = requestAnimationFrame(tick);
    else if (!visible) last = null;
  }
  renderTrace(hero, still() ?? 0);
  new IntersectionObserver(e => { visible = e[0].isIntersecting; start(); }).observe(hero);
  calm.addEventListener("change", start);
  addEventListener("resize", () => renderTrace(hero, still() ?? now));
  start();
  mountExplorer($("trace-explorer"));

  const set = d => ["DEdit", "Domino", "DFlash"].map(n => ({ name: n, color: `var(--${n.toLowerCase()})`, values: d[n], bold: n === "DEdit" }));
  function charts() {
  lineChart($("chart-selfiter"), set(D.selfIter), { x: ["1 pass", "2 passes", "3 passes"], min: 2, max: 8, ticks: [2, 4, 6, 8], yName: "Accepted length", label: "Accepted length by number of passes" });
  lineChart($("chart-window"), set(D.windowScaling), { x: ["W=16", "W=24", "W=32"], min: 5.5, max: 8, ticks: [6, 7, 8], yName: "Accepted length", label: "Accepted length by block size" });
  }
  charts();
  let wide = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== wide) { wide = innerWidth; charts(); } });

  document.querySelectorAll(".copy").forEach(b => {
    b.hidden = false;
    b.onclick = () => navigator.clipboard.writeText(b.nextElementSibling.textContent).then(() => {
      b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy", 1500);
    });
  });
})();
