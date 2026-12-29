/* A small SVG line chart with hover and keyboard tooltips. */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const s = (tag, at, text) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); if (text != null) e.textContent = text; return e; };
  function frame(box, W, H, label) {
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": label }), tip = document.createElement("div");
    tip.className = "tip"; box.replaceChildren(svg, tip);
    const show = (x, y, lines) => {
      tip.replaceChildren(...lines.map(([color, text]) => { const d = document.createElement("div"); if (color) { const i = document.createElement("i"); i.style.background = color; d.append(i); } d.append(text); return d; }));
      const k = svg.clientWidth / W, half = tip.offsetWidth / 2;
      tip.style.left = Math.min(Math.max(x * k, half), box.clientWidth - half) + "px"; tip.style.top = y * k - 10 + "px"; tip.classList.add("show");
    };
    const on = (e, x, y, lines) => {
      const go = () => show(x, y, lines), off = () => tip.classList.remove("show");
      e.addEventListener("pointerenter", go); e.addEventListener("focus", go); e.addEventListener("pointerleave", off); e.addEventListener("blur", off);
    };
    return { svg, on };
  }

  /* series: [{name, color, values}] */
  window.lineChart = function (box, series, o) {
    const W = Math.max(300, Math.min(520, box.clientWidth)), H = W * .42 + 112, L = 34, R = 92, Tp = 30, B = 40, n = o.x.length;
    const { svg, on } = frame(box, W, H, o.label);
    const X = i => L + 22 + i * (W - L - R - 22) / (n - 1), Y = v => Tp + (o.max - v) / (o.max - o.min) * (H - Tp - B);
    svg.append(s("text", { x: 0, y: 14 }, o.yName));
    for (const t of o.ticks) {
      svg.append(s("line", { x1: L, x2: W - R + 14, y1: Y(t), y2: Y(t), stroke: "var(--grid)" }));
      svg.append(s("text", { x: L - 10, y: Y(t) + 4, "text-anchor": "end" }, t));
    }
    o.x.forEach((name, i) => svg.append(s("text", { x: X(i), y: H - 12, "text-anchor": "middle" }, name)));
    for (const q of series) {
      svg.append(s("path", { class: "line", d: "M" + q.values.map((v, i) => X(i) + " " + Y(v)).join("L"), fill: "none", stroke: q.color, "stroke-width": q.bold ? 3 : 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      q.values.forEach((v, i) => svg.append(s("circle", { cx: X(i), cy: Y(v), r: 5, fill: q.color, stroke: "var(--page)", "stroke-width": 2 })));
      svg.append(s("text", { class: "label", x: X(n - 1) + 14, y: Y(q.values[n - 1]) + 5 }, q.name));
    }
    const step = X(1) - X(0);
    o.x.forEach((name, i) => {
      const order = [...series].sort((a, b) => b.values[i] - a.values[i]), top = Y(order[0].values[i]);
      const hit = s("rect", { class: "hit", x: X(i) - step / 2, y: Tp, width: step, height: H - Tp - B, fill: "transparent", tabindex: 0, role: "img", "aria-label": name + ": " + order.map(q => `${q.name} ${q.values[i].toFixed(2)}`).join(", ") });
      on(hit, X(i), top, order.map(q => [q.color, `${q.name} ${q.values[i].toFixed(2)}`]));
      svg.append(hit);
    });
  };
})();
