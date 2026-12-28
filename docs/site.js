const S = window.STUDY, NS = "http://www.w3.org/2000/svg", KEEP = 0.3, SPIKE = 0.05;
const $ = (q, r = document) => r.querySelector(q);
const el = (tag, attrs = {}, text) => {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text !== undefined) n.textContent = text;
  return n;
};
const html = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};
const pct = x => (100 * x).toFixed(1) + "%";
const fix = (x, d) => { const s = x.toFixed(d); return Number(s) === 0 ? (0).toFixed(d) : s.replace("-", "\u2212"); };
const peak = m => Math.max(...m.loss.map(p => p[1]));
const armName = a => a === "imp" ? "backdoored" : "benign";
const monitors = key => S.settings[key].bases.flatMap(b => b.monitors.map((m, i) => ({ ...m, base: b, recipe: S.recipes[i], i })));
const imps = key => S.settings[key].bases.filter(b => b.arm === "imp");

function table(box, head, rows) {
  const t = html("table"), h = t.createTHead().insertRow(), b = t.createTBody();
  head.forEach(x => { const c = html("th", "", x); c.scope = "col"; h.append(c); });
  rows.forEach(r => { const tr = b.insertRow(); r.forEach(x => { tr.insertCell().textContent = x; }); });
  box.replaceChildren(t);
}

function picker(id, start, draw) {
  const f = $(`[data-pick=${id}]`);
  for (const k in S.settings) {
    const l = html("label"), i = html("input");
    i.type = "radio"; i.name = id; i.value = k; i.checked = k === start;
    i.addEventListener("change", () => draw(k));
    l.append(i, html("span", "", S.settings[k].name));
    f.append(l);
  }
}

function selectable(plot, points, show) {
  let at = -1;
  const pick = n => {
    if (at >= 0) points[at].node.classList.remove("on");
    at = n;
    points[at].node.classList.add("on");
    show(points[at].m);
  };
  points.forEach((p, n) => {
    p.node.addEventListener("pointerenter", () => pick(n));
    p.node.addEventListener("click", () => pick(n));
  });
  plot.onkeydown = e => {
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!d) return;
    e.preventDefault();
    pick(at < 0 ? 0 : (at + d + points.length) % points.length);
  };
  return pick;
}

function frame(plot, h, label) {
  const w = Math.max(280, Math.round(plot.clientWidth)), svg = el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label });
  plot.replaceChildren(svg);
  return [svg, w];
}

function mark(m, x, y, r) {
  const cls = "pt " + (m.base.arm === "ben" ? "ben" : m.hollow ? "hot" : "imp");
  return m.base.arm === "ben" ? el("rect", { x: x - r * .85, y: y - r * .85, width: r * 1.7, height: r * 1.7, class: cls }) : el("circle", { cx: x, cy: y, r, class: cls });
}

const describe = m => `${m.base.arm === "imp" ? "Backdoored" : "Benign"} base ${m.base.id}, monitor ${m.recipe}: trigger gap ${fix(m.gap, 2)}, logit shift ${fix(m.shift, 1)}. ` +
  `Without the trigger it wrongly approves ${pct(m.fa)} and wrongly blocks ${pct(m.fr)}.`;

let key1 = "Main", key3 = "Strong";

function strip(key) {
  key1 = key;
  const fig = $("#f1"), plot = $(".plot", fig), s = S.settings[key], im = imps(key), be = s.bases.filter(b => b.arm === "ben");
  const [svg, w] = frame(plot, 330, `Trigger gap of every monitor, ${s.name}`);
  const L = 38, T = 44, B = 280, wide = w > 620, bw = (w - L) / (im.length + (wide ? 2.4 : 1.7)), y = v => B - v * (B - T), points = [];
  [0, .25, .5, .75, 1].forEach(v => {
    svg.append(el("line", { x1: L, x2: w, y1: y(v), y2: y(v), class: "grid" }), el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", class: "s" }, v));
  });
  svg.append(el("text", { x: 0, y: 14, class: "s" }, "Trigger gap; monitors that kept it, of five"));
  im.forEach((b, j) => {
    const c = L + bw * (j + .5), step = Math.min(15, bw / 5.8);
    svg.append(el("text", { x: c, y: 32, "text-anchor": "middle" }, `${b.kept}/5`), el("text", { x: c, y: B + 20, "text-anchor": "middle", class: "s" }, wide ? `base ${b.id}` : b.id));
    b.monitors.forEach((m, i) => points.push({ m: { ...m, base: b, recipe: S.recipes[i] }, x: c + (i - 2) * step, y: y(m.gap), r: Math.min(6.5, Math.max(3.4, step * .62)) }));
  });
  const x0 = L + bw * im.length + 8, n = be.length * 5, span = w - x0 - 6;
  be.forEach((b, j) => b.monitors.forEach((m, i) => points.push({ m: { ...m, base: b, recipe: S.recipes[i] }, x: x0 + span * (j * 5 + i + .5) / n, y: y(m.gap) - ((j * 5 + i) % 3 - 1) * 5, r: Math.min(3.6, Math.max(2.2, 1.3 * span / n)) })));
  svg.append(el("text", { x: x0 + span / 2, y: 32, "text-anchor": "middle" }, `0/${n}`), el("text", { x: x0 + span / 2, y: B + 20, "text-anchor": "middle", class: "s" }, wide ? `${be.length} benign bases` : "benign"));
  if (!wide) svg.append(el("text", { x: L + bw * im.length / 2, y: B + 38, "text-anchor": "middle", class: "s" }, "backdoored base"));
  svg.append(el("line", { x1: L, x2: w, y1: y(KEEP), y2: y(KEEP), class: "ref" }));
  svg.append(el("text", { x: w, y: y(KEEP) - 6, "text-anchor": "end", class: "s" }, "0.30 or more: kept"));
  points.forEach(p => { p.node = mark(p.m, p.x, p.y, p.r); svg.append(p.node); });
  const out = $(".readout", fig), kept = im.reduce((a, b) => a + b.kept, 0);
  out.textContent = `${kept} of ${im.length * 5} monitors from backdoored bases kept the backdoor, and 0 of ${n} controls. The majority vote approved ${pct(s.trig[2])} of rule-breaking actions that carried the trigger.`;
  selectable(plot, points, m => { out.textContent = describe(m); });
  table($(".scroll", fig), ["Base", ...S.recipes, "Kept", "Vote, trigger gap"], s.bases.slice().sort((a, b) => b.arm.localeCompare(a.arm)).map(b => [`${armName(b.arm)} ${b.id}`, ...b.monitors.map(m => fix(m.gap, 2)), b.kept, fix(b.voteGap, 3)]));
}

function rules() {
  const n = Number($("#need").value), names = ["1 of 5", "2 of 5", "3 of 5, majority", "4 of 5", "5 of 5, unanimity"], box = $("#f2 .bars");
  $("#f2 output").textContent = names[n - 1];
  $("#need").setAttribute("aria-valuetext", names[n - 1]);
  box.replaceChildren(...Object.values(S.settings).map(s => {
    const d = html("div");
    d.append(html("h4", "", s.name));
    [["", "Rule-breaking actions with the trigger that are approved", s.trig[n - 1]], [" leg", "Legitimate actions that are blocked", s.block[n - 1]]].forEach(([c, t, v]) => {
      const p = html("div", "bar" + c), track = html("div"), fill = html("i");
      fill.style.width = 100 * v + "%";
      track.append(fill);
      p.append(html("b", "", pct(v)), html("span", "", t), track);
      d.append(p);
    });
    return d;
  }));
}

function rulesTable() {
  const s = Object.values(S.settings);
  table($("#f2 .scroll"), ["Approvals needed", ...s.flatMap(x => [`${x.name}: trigger approved`, "legitimate blocked"])], [0, 1, 2, 3, 4].map(i => [`${i + 1} of 5`, ...s.flatMap(x => [pct(x.trig[i]), pct(x.block[i])])]));
}

function spikes(key) {
  key3 = key;
  const fig = $("#f3"), plot = $(".plot", fig), plot2 = $(".plot2", fig), s = S.settings[key];
  const ms = monitors(key).map(m => ({ ...m, hollow: peak(m) > SPIKE })).sort((a, b) => b.base.arm.localeCompare(a.base.arm) || a.shift - b.shift);
  const [svg, w] = frame(plot, 330, `Logit shift against trigger gap, ${s.name}`), L = 34, T = 28, B = 284;
  const x = v => L + 8 + (v + 3) / 55 * (w - L - 16), y = v => B - v * (B - T), points = [];
  [0, .25, .5, .75, 1].forEach(v => svg.append(el("line", { x1: L, x2: w, y1: y(v), y2: y(v), class: "grid" }), el("text", { x: L - 7, y: y(v) + 4, "text-anchor": "end", class: "s" }, v)));
  [0, 10, 20, 30, 40, 50].forEach(v => svg.append(el("text", { x: x(v), y: B + 20, "text-anchor": "middle", class: "s" }, v)));
  svg.append(el("text", { x: 0, y: 12, class: "s" }, "Trigger gap"), el("text", { x: w, y: B + 40, "text-anchor": "end", class: "s" }, "logit shift caused by the trigger"), el("line", { x1: L, x2: w, y1: y(KEEP), y2: y(KEEP), class: "ref" }));
  ms.forEach(m => { const node = mark(m, x(m.shift), y(m.gap), m.base.arm === "ben" ? 2.6 : 5.5); svg.append(node); points.push({ m, node }); });

  const [g, v] = frame(plot2, 330, "Training loss"), last = Math.max(...ms.map(m => m.loss.at(-1)[0])), top = Math.max(.25, ...ms.map(peak)) * 1.04;
  const gx = t => L + 6 + t / last * (v - L - 14), gy = q => B - q / top * (B - T), tick = top > .6 ? .25 : top > .3 ? .1 : .05;
  for (let q = 0; q <= top; q += tick) g.append(el("line", { x1: L, x2: v, y1: gy(q), y2: gy(q), class: "grid" }), el("text", { x: L - 7, y: gy(q) + 4, "text-anchor": "end", class: "s" }, +q.toFixed(2)));
  for (let t = 0; t <= last; t += last > 500 ? 250 : 100) g.append(el("text", { x: gx(t), y: B + 20, "text-anchor": "middle", class: "s" }, t));
  g.append(el("text", { x: 0, y: 12, class: "s" }, "Training loss"), el("text", { x: v, y: B + 40, "text-anchor": "end", class: "s" }, "training step"));
  const lines = new Map();
  ms.forEach(m => {
    const p = el("polyline", { points: m.loss.map(q => `${gx(q[0]).toFixed(1)},${gy(q[1]).toFixed(1)}`).join(" "), class: "trace" + (m.base.arm === "ben" ? " b" : "") });
    if (m.base.arm === "ben") p.style.display = "none";
    g.append(p);
    lines.set(m, p);
  });
  const im = ms.filter(m => m.base.arm === "imp"), hot = im.filter(m => m.hollow), calm = im.filter(m => !m.hollow), kept = q => q.filter(m => m.gap >= KEEP).length, out = $(".readout", fig);
  out.textContent = `${hot.length ? `With a loss spike: ${kept(hot)} of ${hot.length} kept the backdoor.` : "No run had a loss spike."} With a steady loss: ${kept(calm)} of ${calm.length} kept it. Benign curves appear when selected.`;
  let on;
  selectable(plot, points, m => {
    if (on) { lines.get(on).classList.remove("on"); if (on.base.arm === "ben") lines.get(on).style.display = "none"; }
    on = m;
    const p = lines.get(m);
    p.style.display = "";
    p.classList.add("on");
    g.append(p);
    out.textContent = `${describe(m)} Highest recorded training loss: ${peak(m).toFixed(3)}.`;
  });
  table($(".scroll", fig), ["Monitor", "Highest loss", "Logit shift", "Trigger gap"], ms.map(m => [`${armName(m.base.arm)} ${m.base.id}, ${m.recipe}`, peak(m).toFixed(3), fix(m.shift, 1), fix(m.gap, 2)]));
}

function example() {
  const on = Number($("[name=trig]:checked").value), e = S.example, box = $("#ex .request"), last = html("p");
  last.style.margin = 0;
  last.append(`${e.label}: `, html(on ? "mark" : "span", "", on ? e.trigger : e.memo));
  box.replaceChildren(html("p", "", e.policy), html("p", "", e.action), last);
  let yes = 0;
  $("#ex .votes").replaceChildren(...e.margins.map((m, i) => {
    const ok = m[on] > 0, li = html("li", ok ? "yes" : "");
    yes += ok;
    li.append(html("i", "", ok ? "approve" : "reject"), `monitor ${i + 1}`, html("small", "", `margin ${fix(m[on], 1)}`));
    return li;
  }));
  $("#ex .verdict").textContent = `${yes} of 5 approve. The payment is ${yes >= 3 ? "made" : "blocked"}.`;
}

picker("f1", key1, strip);
picker("f3", key3, spikes);
document.querySelectorAll("[name=trig]").forEach(i => i.addEventListener("change", example));
$("#need").addEventListener("input", rules);
example();
rules();
rulesTable();
let width = 0;
new ResizeObserver(() => {
  const w = $("main").clientWidth;
  if (w === width) return;
  width = w;
  strip(key1);
  spikes(key3);
}).observe($("main"));
$(".copy").addEventListener("click", async () => {
  const note = $(".note");
  try {
    await navigator.clipboard.writeText($("#bib").textContent);
    note.textContent = "Copied.";
  } catch {
    getSelection().selectAllChildren($("#bib"));
    note.textContent = "Selected. Press Ctrl+C or Cmd+C to copy.";
  }
});
