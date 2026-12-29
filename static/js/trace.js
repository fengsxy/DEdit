/* Token trace. renderTrace(el, t) is a pure function of time, so the page, a frozen
   frame (?t=N) and the exported video all draw the same thing. */
(function () {
  const T = window.DEDIT.trace, N = T.stages[0].tokens.length, LOOP = 12, GAP = 6;
  const HOLD = [[0, 3], [4.6, 7.4], [9, LOOP]];
  const KEY = [["accepted", "accepted"], ["mismatch", "first mismatch"], ["later_match", "already correct, after a mismatch"], ["wrong", "wrong"]];
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const part = (p, a, b) => { const x = clamp((p - a) / (b - a)); return x * x * (3 - 2 * x); };
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

  function keyRow() {
    const k = el("div", "key");
    for (const [cls, name] of KEY) { const s = el("span"); s.append(el("i", cls), name); k.append(s); }
    return k;
  }

  /* which stage is on screen at time t, and how far the edit to the next one has gone */
  function phase(t) {
    if (t >= HOLD[2][0]) return [2, 0];
    if (t >= HOLD[1][1]) return [1, (t - HOLD[1][1]) / (HOLD[2][0] - HOLD[1][1])];
    if (t >= HOLD[1][0]) return [1, 0];
    if (t >= HOLD[0][1]) return [0, (t - HOLD[0][1]) / (HOLD[1][0] - HOLD[0][1])];
    return [0, 0];
  }

  function build(box) {
    box.replaceChildren();
    const head = el("div", "trace-head"), steps = el("div", "steps"), count = el("div", "count");
    const names = T.stages.map(s => { const e = el("span", "", s.name); steps.append(e); return e; });
    const num = el("b"), meter = el("span", "meter"), fill = el("i");
    meter.append(fill);
    count.append(meter, num, el("span", "", "of " + N + " accepted"));
    head.append(steps, count);
    const stage = el("div", "stage"), nodes = new Map();
    T.stages.forEach(s => s.tokens.forEach(k => {
      if (nodes.has(k.id)) return;
      const n = el("div", "tok", k.text); nodes.set(k.id, n); stage.append(n);
    }));
    box.append(head, stage, keyRow());
    return box._trace = { names, num, fill, stage, nodes, index: T.stages.map(s => new Map(s.tokens.map(k => [k.id, k]))) };
  }

  window.renderTrace = function (box, t) {
    const R = box._trace || build(box);
    const w = R.stage.clientWidth, small = w < 480, h = small ? 28 : 34, min = small ? 72 : 86;
    const cols = Math.max(1, Math.floor((w + GAP) / (min + GAP))), cw = (w - GAP * (cols - 1)) / cols;
    const at = slot => [((slot - 1) % cols) * (cw + GAP), Math.floor((slot - 1) / cols) * (h + GAP + 4)];
    R.stage.style.height = Math.ceil(N / cols) * (h + GAP + 4) - GAP - 4 + "px";
    const [k, p] = phase(clamp(t, 0, LOOP)), A = R.index[k], B = R.index[Math.min(k + 1, 2)];
    const move = part(p, .2, .75), out = 1 - part(p, 0, .25), into = part(p, .7, .95), settled = p > .82;
    for (const [id, n] of R.nodes) {
      const a = A.get(id), b = p > 0 ? B.get(id) : a;
      if (!a && !b) { n.style.display = "none"; continue; }
      n.style.display = "";
      const from = at((a || b).slot), to = at((b || a).slot);
      n.style.width = cw + "px";
      n.style.transform = `translate(${from[0] + (to[0] - from[0]) * move}px, ${from[1] + (to[1] - from[1]) * move}px)`;
      n.style.opacity = a && b ? 1 : a ? out : into;
      n.style.zIndex = a && b && a.slot !== b.slot && p > 0 ? 3 : "";
      n.className = "tok " + (settled && b ? b : a || b).state;
    }
    const from = T.stages[k].accepted, to = T.stages[Math.min(k + 1, 2)].accepted;
    const shown = p > 0 ? Math.round(from + (to - from) * part(p, .8, 1)) : from;
    R.num.textContent = shown;
    R.fill.style.width = shown / N * 100 + "%";
    R.names.forEach((n, i) => n.classList.toggle("on", i === (settled ? k + 1 : k)));
  };
  window.renderTrace.LOOP = LOOP;

  /* Before / after rows for one edit, with a line for every token that survives it. */
  window.mountExplorer = function (box) {
    const OPS = [["shift", "Shift"], ["insert", "Insert"], ["delete", "Delete"], ["replace", "Replace"]];
    let step = 0, op = "shift";
    const head = el("div", "trace-head"), steps = el("div", "steps"), ops = el("div", "ops"), scroll = el("div", "scroll strip");
    scroll.tabIndex = 0; scroll.setAttribute("role", "group"); scroll.setAttribute("aria-label", "Tokens before and after the edit");
    const stepBtns = ["Draft → Edit 1", "Edit 1 → Edit 2"].map((name, i) => {
      const b = el("button", "", name); b.type = "button";
      b.onclick = () => { step = i; if (!T.ops[step].some(o => o.op === op)) op = "replace"; draw(); }; steps.append(b); return b;
    });
    const opBtns = OPS.map(([id, name]) => { const b = el("button", "", name); b.type = "button"; b.onclick = () => { op = id; draw(); }; ops.append(b); return b; });
    head.append(steps, ops); box.replaceChildren(head, scroll, keyRow());

    function draw() {
      const A = T.stages[step], B = T.stages[step + 1], hit = [new Set(), new Set()];
      T.ops[step].filter(o => o.op === op).forEach(o => [o.from, o.to].forEach((r, i) => { if (r) for (let s = r[0]; s <= r[1]; s++) hit[i].add(s); }));
      stepBtns.forEach((b, i) => { b.classList.toggle("on", i === step); b.setAttribute("aria-pressed", i === step); });
      opBtns.forEach((b, i) => { const id = OPS[i][0]; b.classList.toggle("on", id === op); b.setAttribute("aria-pressed", id === op); b.disabled = !T.ops[step].some(o => o.op === id); });
      const x = [], wd = []; let cur = 5;
      for (let i = 0; i < N; i++) {
        const w = Math.max(...T.stages.map(s => s.tokens[i].text.length)) * 8.5 + 16;
        x.push(cur); wd.push(w); cur += w + GAP;
      }
      const inner = el("div", "strip-in"); inner.style.width = cur + "px";
      const nums = el("div", "nums"); x.forEach((v, i) => { const n = el("span", "", i + 1); n.style.left = v + "px"; n.style.width = wd[i] + "px"; nums.append(n); });
      const row = (S, cls, set) => {
        const r = el("div", "row " + cls);
        S.tokens.forEach((k, i) => { const n = el("div", "tok " + k.state + (set.has(k.slot) ? " hl" : ""), k.text); n.style.left = x[i] + "px"; n.style.width = wd[i] + "px"; r.append(n); });
        return r;
      };
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("width", cur); svg.setAttribute("height", 64); svg.setAttribute("aria-hidden", "true");
      const mid = i => x[i] + wd[i] / 2, later = new Map(B.tokens.map((k, i) => [k.id, i]));
      const line = (i, j, on) => {
        const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
        p.setAttribute("d", `M${mid(i)} 4C${mid(i)} 34 ${mid(j)} 30 ${mid(j)} 60`); p.setAttribute("class", on ? "on" : ""); svg.append(p);
      };
      A.tokens.forEach((k, i) => { if (later.has(k.id)) line(i, later.get(k.id), op === "shift" && hit[0].has(k.slot)); });
      inner.append(nums, row(A, "before", hit[0]), svg, row(B, "after", hit[1]));
      scroll.replaceChildren(inner);
      const slots = [...hit[0], ...hit[1]], a = Math.min(...slots) - 1, b = Math.min(Math.max(...slots) - 1, a + 3);
      const lead = Math.max(12, Math.min((scroll.clientWidth - (x[b] + wd[b] - x[a])) / 2, x[a] - x[7] + 12));
      scroll.scrollLeft = x[a] - lead;
    }
    draw();
    let wide = innerWidth;
    addEventListener("resize", () => { if (innerWidth !== wide) { wide = innerWidth; draw(); } });
  };
})();
