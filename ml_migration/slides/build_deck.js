// Builds vm_overload_prediction.pptx: the Group 18 deck, updated with the migration study (C final vs the
// new LightGBM method, 500- and 5000-VM Azure pools). Numbers come from ../results and ../results_big.
//
//   NODE_PATH=<folder with pptxgenjs, react, react-dom, react-icons, sharp> \
//   PPTX_SKILL=<pptx skill folder with scripts/apply_theme.js> node build_deck.js
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts", "apply_theme.js"));

const OUT = path.join(__dirname, "vm_overload_prediction.pptx");
const THEME = {
  name: "VM Hotspot",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1F2B", lt1: "FFFFFF", dk2: "14213D", lt2: "EEF3F6",
    accent1: "1B7F79", accent2: "E09F3E", accent3: "C8553D", accent4: "8A97A8", accent5: "4C6A92", accent6: "2E2E2E",
    hlink: "1B7F79", folHlink: "4C6A92",
  },
};
const HEX = THEME.colors;
// one colour per method, the same on every chart and legend
const M = { trad: HEX.accent2, rule: HEX.accent4, cfin: HEX.accent5, newm: HEX.accent1, orac: HEX.accent6 };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";      // 10 x 5.625 in
pres.title = "Can We Predict VM Overload Before It Happens?";
pres.author = "Group 18";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const FOOT = "Group 18 · NTHU Virtualization Practice";
pres.defineSlideMaster({
  title: "Title dark",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.2, w: 8.8, h: 1.9, fontSize: 40, bold: true, align: "left",
                                color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.3, w: 8.8, h: 0.9, fontSize: 18,
                                color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.7, fontSize: 28, bold: true, align: "left",
                                color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.5, y: 5.2, w: 6, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});
pres.defineSlideMaster({
  title: "Closing dark",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.7, fontSize: 28, bold: true, align: "left",
                                color: C.background1, valign: "middle", margin: 0 }, text: "" } },
  ],
});

async function icon(Comp, hex, px = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: px }));
  const buf = await sharp(Buffer.from(svg)).resize(px, px).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// icon in a filled circle: the deck's one repeated motif
async function badge(slide, Comp, x, y, d, fill, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: name + " circle" });
  const pad = d * 0.25;
  slide.addImage({ data: await icon(Comp, "FFFFFF"), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, objectName: name + " icon" });
}

function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" }, objectName: name });
}

function txt(slide, text, opt) {
  slide.addText(text, { isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", ...opt });
}

function arrow(slide, x1, y1, x2, y2, name) {
  slide.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: HEX.accent4, width: 1.5, endArrowType: "triangle" }, objectName: name });
}

const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
                    legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

async function main() {
  // ------------------------------------------------------------------ 1. title
  pres.addSection({ title: "Problem" });
  let s = pres.addSlide({ masterName: "Title dark", sectionTitle: "Problem" });
  s.addText("Can We Predict VM Overload Before It Happens?", { placeholder: "title" });
  s.addText("Machine learning for VM placement and migration: the team's final method vs. a retrained LightGBM pipeline",
            { placeholder: "body" });
  txt(s, FOOT, { x: 0.6, y: 4.7, w: 8.8, h: 0.4, fontSize: 14, color: C.accent2, bold: true });
  s.addNotes("We ask whether predicting CPU load lets a cloud host avoid overload. We compare the team's final ML method (C final) " +
             "with a new pipeline we retrained, plus rule-based baselines, on 500- and 5000-VM Azure pools.");

  // ------------------------------------------------------------------ 2. the hotspot problem
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Problem" });
  s.addText("A VM can fit and still create a hotspot", { placeholder: "title" });
  txt(s, [
    { text: "Placement checks nominal CPU cores and RAM, which only say a VM fits", options: { bullet: true, breakLine: true } },
    { text: "Real CPU use changes every 5 minutes; peaks of VMs on one host can overlap", options: { bullet: true, breakLine: true } },
    { text: "We count how often a host runs above 85% of its CPU", options: { bullet: true } },
  ], { x: 0.5, y: 1.25, w: 4.3, h: 2.0, fontSize: 15, paraSpaceAfter: 8 });
  card(s, 0.5, 3.4, 4.3, 0.75, HEX.accent1, "takeaway");
  txt(s, "Nominal allocation does not prevent CPU hotspots", { x: 0.7, y: 3.4, w: 3.9, h: 0.75, valign: "middle", bold: true, color: C.background1, fontSize: 15 });
  card(s, 0.5, 4.3, 9.0, 0.7, HEX.lt2, "formula");
  txt(s, [
    { text: "High-load ratio  =  ", options: { bold: true, color: C.text2 } },
    { text: "host-slots with actual CPU > 85%  ÷  all host-slots", options: {} },
  ], { x: 0.7, y: 4.3, w: 8.6, h: 0.7, valign: "middle", fontSize: 15 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.2, y: 1.2, w: 4.3, h: 2.95, rectRadius: 0.08, fill: { color: HEX.dk2 }, line: { type: "none" }, objectName: "host frame" });
  txt(s, "PHYSICAL HOST · 8 cores", { x: 5.2, y: 1.28, w: 4.3, h: 0.3, align: "center", bold: true, fontSize: 12, color: C.background1 });
  for (const [i, x] of [[1, 5.4], [2, 7.45]]) {
    card(s, x, 1.65, 1.85, 1.0, HEX.lt1, `vm${i}`);
    txt(s, [
      { text: `VM ${i}`, options: { bold: true, color: C.text2, breakLine: true } },
      { text: "2 cores · 4 GB", options: { fontSize: 12, breakLine: true } },
      { text: "Fits: PASS", options: { fontSize: 12, color: C.accent1, bold: true } },
    ], { x, y: 1.7, w: 1.85, h: 0.9, align: "center", valign: "middle" });
  }
  arrow(s, 7.35, 2.7, 7.35, 3.0, "overlap arrow");
  card(s, 5.4, 3.05, 3.9, 0.95, HEX.accent3, "hotspot");
  txt(s, [
    { text: "Actual CPU peaks overlap", options: { bold: true, breakLine: true } },
    { text: "> 85% of host CPU", options: { fontSize: 20, bold: true } },
  ], { x: 5.4, y: 3.05, w: 3.9, h: 0.95, align: "center", valign: "middle", color: C.background1 });
  s.addNotes("Two VMs can each pass the core and memory check, yet their real CPU peaks land in the same 5-minute slot. " +
             "Our main metric is the share of (host, slot) pairs where the host's actual CPU exceeds 85%.");

  // ------------------------------------------------------------------ 3. pipeline
  pres.addSection({ title: "Setup" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Setup" });
  s.addText("From workload traces to a scored decision", { placeholder: "title" });
  const steps = [
    [fa.FaDatabase, "Azure traces", "Public Dataset V2, 500- and 5000-VM pools"],
    [fa.FaLayerGroup, "Scenarios", "8 hosts, 60 VMs, 8 workload types"],
    [fa.FaCogs, "Slot simulator", "Place, migrate and score every 5 minutes"],
    [fa.FaCheckDouble, "CloudSim Plus", "Replays main results; identical metrics"],
    [fa.FaChartBar, "Metrics", "High-load, migrations, rejection, energy"],
    [fa.FaPlayCircle, "Dashboard", "Replay one scenario step by step"],
  ];
  for (let i = 0; i < steps.length; i++) {
    const x = 0.5 + i * 1.5;
    await badge(s, steps[i][0], x + 0.33, 1.35, 0.7, i === 2 ? HEX.accent2 : HEX.accent1, `step ${i + 1}`);
    card(s, x, 2.25, 1.35, 1.8, HEX.lt2, `step ${i + 1} card`);
    txt(s, steps[i][1], { x: x + 0.1, y: 2.4, w: 1.15, h: 0.55, bold: true, color: C.text2, align: "center", fontSize: 14 });
    txt(s, steps[i][2], { x: x + 0.1, y: 3.0, w: 1.15, h: 0.95, align: "center", fontSize: 12 });
    if (i < steps.length - 1) arrow(s, x + 1.12, 1.7, x + 1.74, 1.7, `arrow ${i + 1}`);
  }
  txt(s, "Decisions use only the past 12 slots (1 hour); scoring uses the actual CPU of the current slot.",
      { x: 0.5, y: 4.3, w: 9, h: 0.4, fontSize: 13, italic: true, color: C.accent5 });
  s.addNotes("Traces come from the Azure Public Dataset V2. Each scenario has 8 hosts and 60 VMs. A Python slot simulator makes and " +
             "scores all decisions; the main results were replayed in CloudSim Plus with identical metrics (some consolidation thresholds were not replayed).");

  // ------------------------------------------------------------------ 4. placement
  pres.addSection({ title: "Methods" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Methods" });
  s.addText("Which host gets the next VM?", { placeholder: "title" });
  const est = [["load-prev", "Last slot's CPU"], ["max12", "Peak of the last hour"], ["load-ml (C)", "C's model: next-hour peak"],
               ["VM-quantile (new)", "New model: q50 / q90 of next-hour peak"]];
  txt(s, "Same rule, different load estimate", { x: 0.5, y: 1.2, w: 4.3, h: 0.35, bold: true, color: C.text2, fontSize: 15 });
  est.forEach(([k, v], i) => {
    const y = 1.65 + i * 0.62;
    card(s, 0.5, y, 4.3, 0.52, i === 3 ? HEX.accent1 : HEX.lt2, `estimator ${i + 1}`);
    const fg = i === 3 ? C.background1 : C.text1;
    txt(s, k, { x: 0.65, y, w: 1.6, h: 0.52, valign: "middle", bold: true, color: i === 3 ? C.background1 : C.text2 });
    txt(s, v, { x: 2.3, y, w: 2.4, h: 0.52, valign: "middle", fontSize: 13, color: fg });
  });
  // two-host example
  const panels = [["Using last-slot input", [80, 70], "A"], ["Using forecast input", [92, 74], "B"]];
  panels.forEach(([head, vals, pick], p) => {
    const x = 5.2 + p * 2.2;
    card(s, x, 1.2, 2.05, 2.95, HEX.lt2, `example ${p + 1}`);
    txt(s, head, { x: x + 0.12, y: 1.3, w: 1.85, h: 0.35, bold: true, fontSize: 12, color: C.text2 });
    ["Host A", "Host B"].forEach((h, k) => {
      const y = 1.8 + k * 0.75;
      const hot = vals[k] > 85;
      txt(s, `${h}  ${vals[k]}%`, { x: x + 0.12, y, w: 1.8, h: 0.28, fontSize: 12, bold: true, color: hot ? C.accent3 : C.text1 });
      s.addShape(pres.shapes.RECTANGLE, { x: x + 0.12, y: y + 0.3, w: 1.6, h: 0.16, fill: { color: "FFFFFF" }, line: { type: "none" }, objectName: `track ${p}${k}` });
      s.addShape(pres.shapes.RECTANGLE, { x: x + 0.12, y: y + 0.3, w: 1.6 * vals[k] / 100, h: 0.16, fill: { color: hot ? HEX.accent3 : HEX.accent2 }, line: { type: "none" }, objectName: `bar ${p}${k}` });
      s.addShape(pres.shapes.LINE, { x: x + 0.12 + 1.6 * 0.85, y: y + 0.24, w: 0, h: 0.28, line: { color: HEX.dk2, width: 1, dashType: "dash" }, objectName: `limit ${p}${k}` });
    });
    card(s, x + 0.12, 3.35, 1.8, 0.6, HEX.dk2, `pick ${p + 1}`);
    txt(s, `Selects ${pick}`, { x: x + 0.12, y: 3.35, w: 1.8, h: 0.6, align: "center", valign: "middle", bold: true, color: C.background1, fontSize: 15 });
  });
  card(s, 0.5, 4.3, 9, 0.7, HEX.dk2, "rule");
  txt(s, [
    { text: "Rule: ", options: { bold: true, color: C.accent2 } },
    { text: "among hosts with free cores and RAM, pick the fullest one whose estimated load stays ≤ 85%; if none, the least loaded.",
      options: { color: C.background1 } },
  ], { x: 0.7, y: 4.3, w: 8.6, h: 0.7, valign: "middle", fontSize: 14 });
  s.addNotes("Every method uses the same 85% placement rule from teammate D; only the per-VM load estimate changes. With last-slot " +
             "input, Host A looks like it has room; the forecast sees A heading to 92% and picks B instead. A VM is rejected only " +
             "when no host has enough free cores and RAM.");

  // ------------------------------------------------------------------ 5. migration
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Methods" });
  s.addText("Placement happens once; load keeps changing", { placeholder: "title" });
  const mig = [
    [fa.FaPause, HEX.accent4, "Staying put", "No migration. The VM keeps its first host."],
    [fa.FaHistory, HEX.accent2, "Reactive", "Move a VM after the host's previous-slot CPU exceeds 85%."],
    [fa.FaBrain, HEX.accent1, "Predictive", "A host model gives P(this slot > 85%); move a VM when P > τ (C: 0.2, new: 0.15)."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.5 + i * 3.08;
    card(s, x, 1.25, 2.84, 2.55, HEX.lt2, `migration ${i + 1}`);
    await badge(s, mig[i][0], x + 0.25, 1.45, 0.7, mig[i][1], `migration ${i + 1}`);
    txt(s, mig[i][2], { x: x + 0.25, y: 2.3, w: 2.4, h: 0.4, bold: true, color: C.text2, fontSize: 18 });
    txt(s, mig[i][3], { x: x + 0.25, y: 2.75, w: 2.4, h: 1.0, fontSize: 14 });
  }
  card(s, 0.5, 4.0, 9, 1.0, HEX.dk2, "shared rules");
  txt(s, [
    { text: "Shared migration rules  ", options: { bold: true, color: C.accent2, breakLine: true } },
    { text: "At most 1 move per flagged host per round · a moved VM waits 6 slots · VMs that just arrived stay · " +
            "the target is chosen with the placement rule; no target ≤ 85% means no move", options: { color: C.background1 } },
  ], { x: 0.7, y: 4.0, w: 8.6, h: 1.0, valign: "middle", fontSize: 13 });
  s.addNotes("Migration rules come from teammate C. Methods differ only in what flags a host: nothing, last slot's load, or a " +
             "host model's probability. The new method also tried small rule changes, shown later.");

  // ------------------------------------------------------------------ 6. protocol
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Setup" });
  s.addText("How we compared the policies", { placeholder: "title" });
  const days = [["Train", 0, 3, HEX.accent1], ["Validate", 3, 1, HEX.accent5], ["Test 1 / 2 / 3", 4, 3, HEX.accent2]];
  txt(s, "Azure days", { x: 0.5, y: 1.2, w: 2, h: 0.3, fontSize: 12, color: C.accent5, bold: true });
  for (let d = 0; d < 7; d++) {
    const g = days.find(([, a, n]) => d >= a && d < a + n);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5 + d * 1.29, y: 1.5, w: 1.2, h: 0.5, rectRadius: 0.06, fill: { color: g[3] }, line: { type: "none" }, objectName: `day ${d}` });
    txt(s, `Day ${d}`, { x: 0.5 + d * 1.29, y: 1.5, w: 1.2, h: 0.5, align: "center", valign: "middle", bold: true, color: C.background1 });
  }
  const use = [["Train", "fit the ML models"], ["Validate", "pick settings"], ["Test 1 / 2 / 3", "report only, never used to choose"]];
  days.forEach(([name, a, n], i) => {
    txt(s, [{ text: use[i][0] + ": ", options: { bold: true } }, { text: use[i][1] }],
        { x: 0.5 + a * 1.29, y: 2.08, w: n * 1.29 - 0.1, h: 0.55, fontSize: 12 });
  });
  const pools = [["500-VM pool", "50 / 12 / 20", "480"], ["5000-VM pool", "250 / 60 / 100", "2400"]];
  pools.forEach(([name, per, tot], i) => {
    const x = 0.5 + i * 2.45;
    card(s, x, 2.85, 2.3, 2.15, HEX.lt2, `${name} card`);
    txt(s, name, { x: x + 0.15, y: 2.95, w: 2.0, h: 0.35, bold: true, color: C.text2, fontSize: 15 });
    txt(s, tot, { x: x + 0.15, y: 3.3, w: 2.0, h: 0.75, bold: true, color: C.accent1, fontSize: 40 });
    txt(s, `test scenarios\nper type: train / val / test = ${per}`, { x: x + 0.15, y: 4.1, w: 2.0, h: 0.8, fontSize: 12 });
  });
  card(s, 5.4, 2.85, 4.1, 2.15, HEX.dk2, "selection rule");
  txt(s, [
    { text: "Cost-aligned selection", options: { bold: true, color: C.accent2, breakLine: true } },
    { text: "On validation, keep settings with", options: { breakLine: true } },
    { text: "migrations ≤ C final", options: { bullet: true, breakLine: true } },
    { text: "rejection ≤ C final + 0.05 pp", options: { bullet: true, breakLine: true } },
    { text: "then take the lowest high-load ratio.", options: {} },
  ], { x: 5.6, y: 2.95, w: 3.7, h: 1.95, color: C.background1, fontSize: 14, paraSpaceAfter: 4 });
  s.addNotes("Splitting by day means models never see the test days. Every scenario has 8 hosts and 60 VMs; '5000' is the size " +
             "of the Azure pool the VMs are drawn from, so the bigger run has five times more scenarios, not bigger ones. " +
             "Workloads: scaled Azure, periodic, steady, stress-ramp, stress-sudden, bursty, pressure, mixed.");

  // ------------------------------------------------------------------ 7. strategies on the charts
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Methods" });
  s.addText("Five strategies on the result charts", { placeholder: "title" });
  const strat = [
    [M.trad, "Traditional (C baseline)", "last-slot load", "reactive > 85%", "no ML"],
    [M.rule, "Rule-only best", "peak of last hour ×1.0", "reactive > 85%", "no ML"],
    [M.cfin, "C final", "C's VM peak model", "C's host model, P > 0.2", "ML"],
    [M.newm, "New method", "VM-quantile q90 ×0.95", "LightGBM host model, P > 0.15", "ML"],
    [M.orac, "Oracle (reference)", "actual next-hour peak", "actual current load > 85%", "sees the future"],
  ];
  ["Strategy", "Placement estimate", "Migration trigger"].forEach((h, i) => {
    txt(s, h, { x: [0.95, 3.6, 6.2][i], y: 1.2, w: 2.5, h: 0.3, bold: true, fontSize: 12, color: C.accent5 });
  });
  strat.forEach(([col, name, pl, mg, ml], i) => {
    const y = 1.55 + i * 0.6;
    card(s, 0.5, y, 9, 0.5, i % 2 ? HEX.lt1 : HEX.lt2, `strategy ${i + 1}`);
    s.addShape(pres.shapes.OVAL, { x: 0.62, y: y + 0.12, w: 0.26, h: 0.26, fill: { color: col }, line: { type: "none" }, objectName: `swatch ${i + 1}` });
    txt(s, name, { x: 0.95, y, w: 2.6, h: 0.5, valign: "middle", bold: true, color: C.text2 });
    txt(s, pl, { x: 3.6, y, w: 2.55, h: 0.5, valign: "middle", fontSize: 13 });
    txt(s, mg, { x: 6.2, y, w: 2.3, h: 0.5, valign: "middle", fontSize: 13 });
    txt(s, ml, { x: 8.45, y, w: 0.95, h: 0.5, valign: "middle", fontSize: 11, color: C.accent5, align: "right" });
  });
  txt(s, "Settings shown are the 5000-VM picks. Also compared: first-fit, best-fit, worst-fit (cores only), with and without reactive migration.",
      { x: 0.5, y: 4.62, w: 9, h: 0.45, fontSize: 12, italic: true, color: C.accent5 });
  s.addNotes("C's original four methods were: traditional, ML placement without migration, ML placement with reactive migration, " +
             "and C final. We keep traditional and C final, add the best rule-only setting and the new method, and show an oracle " +
             "that reads the future as a lower reference. On 500 VMs the picks differ: rule-only was max of last 3 slots ×1.15 " +
             "with trend migration; the new method used q50 ×1.0 placement and up to 2 moves per slot.");

  // ------------------------------------------------------------------ 8. what the new method changes
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Methods" });
  s.addText("What the new method changes", { placeholder: "title" });
  const hdr = { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: 13 };
  const rows = [
    ["VM peak model", "GBDT, one next-hour peak value", "LightGBM quantiles q50 / q70 / q90, × 0.95–1.1"],
    ["Host model", "Random forest (500) or GBDT (5000)", "LightGBM on C's 22 features (40 also tried)"],
    ["Host training data", "3 simulated policies + what-if moves", "4 simulated policies + what-if moves"],
    ["Migration rules", "τ = 0.2", "τ = 0.15, smallest-RAM VM first, target P ≤ 0.3"],
    ["Settings chosen", "By C on validation", "Best of 383 on validation, same cost limits"],
  ];
  s.addTable([[{ text: "", options: hdr }, { text: "C final", options: hdr }, { text: "New method", options: { ...hdr, fill: { color: HEX.accent1 } } }],
              ...rows.map((r, i) => r.map((c, j) => ({ text: c, options: { fontSize: 13, bold: j === 0, color: j === 0 ? HEX.dk2 : HEX.dk1,
                                                                              fill: { color: i % 2 ? "FFFFFF" : HEX.lt2 } } })))],
             { x: 0.5, y: 1.2, w: 9, colW: [2.0, 3.0, 4.0], rowH: 0.5, valign: "middle", border: { type: "none" }, fontFace: THEME.bodyFontFace, margin: 0.08 });
  txt(s, "The 5000-VM winner uses C's own 22 host features: the gain comes from the algorithm, training data and rules, not more features.",
      { x: 0.5, y: 4.4, w: 9, h: 0.5, fontSize: 13, italic: true, color: C.accent5 });
  s.addNotes("Quantile models let validation choose how conservative placement is. Smallest-RAM-first aims at cheaper moves, " +
             "but memory per move did not fall; the 20% drop in memory moved comes from 22% fewer migrations. The target guard stops moves that would create a new hotspot. All models train only on " +
             "train days.");

  // ------------------------------------------------------------------ 9. features
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Methods" });
  s.addText("What the models look at", { placeholder: "title" });
  const feat = [
    [fa.FaServer, "VM peak model → placement", "Predicts one VM's highest CPU over the next hour",
     [["Input", "that VM's own CPU in the last 12 slots"], ["C (28)", "differences to the last slot, slopes, mean / std / min / max over 3, 6, 12 slots, last level"],
      ["New (21)", "12 raw slots, mean, max, min, std, last-3 max, 1- and 3-slot change, mean and max step"]]],
    [fa.FaNetworkWired, "Host model → migration", "Predicts P(host CPU > 85% in this slot)",
     [["Host load", "last slot, 12-slot mean / max / min / std, slopes, headroom to 85%"],
      ["Resident VMs", "summed VM peaks, rising VMs, largest VM share, hot-VM share"],
      ["Make-up", "VM count, core use, new arrivals, load correlation (22 in all; 40-feature version adds 12 host lags and 6 short-term sums)"]]],
  ];
  for (let i = 0; i < 2; i++) {
    const x = 0.5 + i * 4.6;
    card(s, x, 1.2, 4.4, 3.5, HEX.lt2, `features ${i + 1}`);
    await badge(s, feat[i][0], x + 0.2, 1.35, 0.6, i ? HEX.accent5 : HEX.accent1, `features ${i + 1}`);
    txt(s, feat[i][1], { x: x + 0.95, y: 1.35, w: 3.3, h: 0.32, bold: true, color: C.text2, fontSize: 16 });
    txt(s, feat[i][2], { x: x + 0.95, y: 1.68, w: 3.3, h: 0.3, fontSize: 12, color: C.accent5 });
    feat[i][3].forEach(([k, v], j) => {
      txt(s, k, { x: x + 0.2, y: 2.2 + j * 0.8, w: 1.05, h: 0.75, bold: true, fontSize: 13, color: C.text2 });
      txt(s, v, { x: x + 1.3, y: 2.2 + j * 0.8, w: 2.95, h: 0.75, fontSize: 12 });
    });
  }
  s.addNotes("Both models only see the past hour of CPU use. No VM type, RAM or customer data. The host model's label is " +
             "whether the host's actual CPU in the current slot goes above 85%; positives are under 0.5% of rows.");

  // ------------------------------------------------------------------ 10. headline result
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("5000 VMs: 28% fewer high-load host-slots", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "High-load %", labels: ["Traditional", "Rule-only best", "C final", "New method", "Oracle"],
                                  values: [0.221, 0.092, 0.091, 0.065, 0.028] }], {
    x: 0.5, y: 1.15, w: 5.6, h: 3.9, barDir: "bar", catAxisOrientation: "maxMin",
    chartColors: [M.trad, M.rule, M.cfin, M.newm, M.orac], varyColors: true,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000\"%\"", dataLabelColor: HEX.dk1, dataLabelFontSize: 12,
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showLegend: false, showTitle: true, title: "High-load host-slots, test 1–3 (2400 scenarios)", titleFontSize: 13, titleColor: HEX.dk2,
    ...chartText,
  });
  const stats = [["−28%", "high-load host-slots vs C final", "−543 slots, 95% CI −672 to −415", HEX.accent1],
                 ["−22%", "migrations per scenario", "0.71 vs 0.90", HEX.accent1],
                 ["+0.12 pp", "VM rejection", "2.12% vs 1.99%", HEX.accent3]];
  stats.forEach(([big, lab, sub, col], i) => {
    const y = 1.15 + i * 1.32;
    card(s, 6.4, y, 3.1, 1.2, HEX.lt2, `stat ${i + 1}`);
    txt(s, big, { x: 6.55, y: y + 0.08, w: 2.9, h: 0.55, bold: true, fontSize: 30, color: col === HEX.accent3 ? C.accent3 : C.accent1 });
    txt(s, lab, { x: 6.55, y: y + 0.62, w: 2.9, h: 0.28, bold: true, fontSize: 13, color: C.text2 });
    txt(s, sub, { x: 6.55, y: y + 0.88, w: 2.9, h: 0.26, fontSize: 12, color: C.accent5 });
  });
  s.addNotes("On 2400 test scenarios the new method has 543 fewer high-load host-slots than C final; the paired bootstrap CI " +
             "excludes zero and it wins on each test day. Rule-only ties C final. The oracle shows prediction still has about " +
             "2.4x room to improve.");

  // ------------------------------------------------------------------ 11. by workload
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Where prediction helps most", { placeholder: "title" });
  const wl = ["Azure", "Periodic", "Ramp", "Sudden", "Bursty", "Pressure", "Mixed"];
  s.addChart(pres.charts.BAR, [
    { name: "Traditional", labels: wl, values: [0.280, 0.309, 0.052, 0.041, 0.742, 0.148, 0.195] },
    { name: "C final", labels: wl, values: [0.206, 0.073, 0.025, 0.037, 0.175, 0.103, 0.105] },
    { name: "New method", labels: wl, values: [0.127, 0.068, 0.019, 0.033, 0.142, 0.068, 0.063] },
  ], {
    x: 0.5, y: 1.15, w: 6.0, h: 3.9, barDir: "col", barGapWidthPct: 60,
    chartColors: [M.trad, M.cfin, M.newm], showValue: false,
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, valAxisLabelColor: HEX.dk1, valAxisLabelFontSize: 11,
    valAxisLabelFormatCode: "0.0\"%\"", valGridLine: { color: "DDE3E8", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.dk1,
    showTitle: true, title: "High-load host-slots by workload, 5000-VM pool", titleFontSize: 13, titleColor: HEX.dk2,
    ...chartText,
  });
  const notes11 = [["−41% / −38% / −34%", "Mixed, Azure and Pressure: largest cuts vs C final"],
                   ["Bursty", "ML placement removes most of the traditional method's 0.74%"],
                   ["Steady", "no high-load slots for any method (not shown)"]];
  notes11.forEach(([k, v], i) => {
    const y = 1.2 + i * 1.28;
    card(s, 6.8, y, 2.7, 1.15, HEX.lt2, `insight ${i + 1}`);
    txt(s, k, { x: 6.95, y: y + 0.1, w: 2.45, h: 0.35, bold: true, color: C.accent1, fontSize: 15 });
    txt(s, v, { x: 6.95, y: y + 0.45, w: 2.45, h: 0.65, fontSize: 12 });
  });
  s.addNotes("The new method is lower than C final on every workload with any high load. Periodic and Stress-Sudden gain least " +
             "(7% and 10%).");

  // ------------------------------------------------------------------ 12. 500 vs 5000
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("A clear win only at 5000 VMs", { placeholder: "title" });
  const cmp = [["500-VM pool", "−10%", "high-load vs C final", "CI −103 to +18 slots: includes 0", "480 test scenarios · migrations −12%", HEX.accent4],
               ["5000-VM pool", "−28%", "high-load vs C final", "CI −672 to −415 slots: significant", "2400 test scenarios · migrations −22%", HEX.accent1]];
  cmp.forEach(([name, big, lab, ci, extra, col], i) => {
    const x = 0.5 + i * 3.0;
    card(s, x, 1.2, 2.8, 3.8, HEX.lt2, `${name} result`);
    txt(s, name, { x: x + 0.2, y: 1.35, w: 2.4, h: 0.35, bold: true, color: C.text2, fontSize: 16 });
    txt(s, big, { x: x + 0.2, y: 1.8, w: 2.4, h: 0.9, bold: true, fontSize: 48, color: i ? C.accent1 : C.accent4 });
    txt(s, lab, { x: x + 0.2, y: 2.75, w: 2.4, h: 0.3, bold: true, fontSize: 13 });
    txt(s, ci, { x: x + 0.2, y: 3.1, w: 2.4, h: 0.6, fontSize: 12, color: C.accent5 });
    txt(s, extra, { x: x + 0.2, y: 3.8, w: 2.4, h: 0.9, fontSize: 12 });
  });
  card(s, 6.6, 1.2, 2.9, 3.8, HEX.dk2, "why");
  txt(s, [
    { text: "Likely reasons", options: { bold: true, color: C.accent2, breakLine: true } },
    { text: "Models retrained on 5× more scenarios from 10× more VMs", options: { bullet: true, breakLine: true } },
    { text: "C final rejected more on validation, so the rejection limit was looser and the conservative q90 ×0.95 placement qualified", options: { bullet: true, breakLine: true } },
    { text: "Simulator rules and selection protocol stayed the same", options: { bullet: true } },
  ], { x: 6.8, y: 1.35, w: 2.55, h: 3.55, color: C.background1, fontSize: 13, paraSpaceAfter: 8 });
  s.addNotes("With 500 VMs the new method was not worse than C final but the difference was within noise. On 500 VMs, q90 ×0.95 " +
             "missed the rejection limit by 0.002 pp on validation, less than one VM.");

  // ------------------------------------------------------------------ 13. costs
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("What the gain costs", { placeholder: "title" });
  const ch = { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: 13 };
  const costRows = [["High-load host-slots", "0.091%", "0.065%", "−28%", true], ["Migrations per scenario", "0.90", "0.71", "−22%", true],
                    ["Memory moved per scenario", "3.86 GiB", "3.10 GiB", "−20%", true], ["VM rejection", "1.99%", "2.12%", "+0.12 pp", false],
                    ["Hosts in use", "5.45", "5.50", "+0.9%", false], ["Energy per scenario", "5.64 kWh", "5.68 kWh", "+0.7%", false]];
  s.addTable([[{ text: "5000-VM pool, test 1–3", options: ch }, { text: "C final", options: ch }, { text: "New", options: ch }, { text: "Change", options: ch }],
              ...costRows.map(([k, a, b, d, good], i) => [k, a, b, d].map((c, j) => ({ text: c, options: {
                fontSize: 13, bold: j === 0 || j === 3, align: j ? "right" : "left",
                color: j === 3 ? (good ? HEX.accent1 : HEX.accent3) : HEX.dk1, fill: { color: i % 2 ? "FFFFFF" : HEX.lt2 } } })))],
             { x: 0.5, y: 1.2, w: 5.6, colW: [2.45, 1.05, 1.05, 1.05], rowH: 0.46, valign: "middle", border: { type: "none" }, fontFace: THEME.bodyFontFace, margin: 0.08 });
  const side = [["Rejection limit", "Checked on validation only; on test the new method exceeds C final by more than 0.05 pp."],
                ["Worst-fit looks good, but", "0.050% high-load costs 22% more hosts, 17% more energy and 4.1% rejection."]];
  side.forEach(([k, v], i) => {
    const y = 1.2 + i * 1.95;
    card(s, 6.4, y, 3.1, 1.8, HEX.lt2, `caveat ${i + 1}`);
    txt(s, k, { x: 6.6, y: y + 0.15, w: 2.7, h: 0.35, bold: true, fontSize: 15, color: C.accent3 });
    txt(s, v, { x: 6.6, y: y + 0.55, w: 2.7, h: 1.15, fontSize: 13 });
  });
  s.addNotes("The trade: about one extra rejected VM per 800 for 28% fewer high-load slots, with fewer " +
             "migrations. With low-load consolidation switched on, the new method still has the lowest high-load at every threshold.");

  // ------------------------------------------------------------------ 14. dashboard replay
  pres.addSection({ title: "Wrap-up" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Wrap-up" });
  s.addText("Replay one scenario in the dashboard", { placeholder: "title" });
  const replay = [["Open", "the dashboard with a ?load= link to the replays"], ["Pick", "a scenario and C final or the new method"],
                  ["Jump", "to the next migration with ⏮ / ⏭"], ["Compare", "host load estimates and the chosen host"],
                  ["Follow", "actual CPU of each host over the next slots"]];
  replay.forEach(([k, v], i) => {
    const x = 0.5 + i * 1.84;
    s.addShape(pres.shapes.OVAL, { x: x + 0.5, y: 1.25, w: 0.6, h: 0.6, fill: { color: HEX.accent1 }, line: { type: "none" }, objectName: `replay ${i + 1} circle` });
    txt(s, String(i + 1), { x: x + 0.5, y: 1.25, w: 0.6, h: 0.6, align: "center", valign: "middle", bold: true, fontSize: 18, color: C.background1 });
    txt(s, k, { x, y: 1.95, w: 1.6, h: 0.35, align: "center", bold: true, color: C.text2, fontSize: 15 });
    txt(s, v, { x, y: 2.3, w: 1.6, h: 0.8, align: "center", fontSize: 12 });
    if (i < 4) arrow(s, x + 1.2, 1.55, x + 2.24, 1.55, `replay arrow ${i + 1}`);
  });
  card(s, 0.5, 3.35, 9, 1.65, HEX.lt2, "example");
  txt(s, "Example: test 1 · Azure · seed 110001", { x: 0.7, y: 3.45, w: 8.6, h: 0.35, bold: true, color: C.text2, fontSize: 15 });
  const ex = [["C final", "18", "high-load host-slots · 1 migration", HEX.accent5], ["New method", "1", "high-load host-slot · 3 migrations", HEX.accent1]];
  ex.forEach(([k, n, v, col], i) => {
    const x = 0.7 + i * 4.4;
    txt(s, k, { x, y: 3.9, w: 1.4, h: 0.9, valign: "middle", bold: true, fontSize: 15, color: i ? C.accent1 : C.accent5 });
    txt(s, n, { x: x + 1.4, y: 3.85, w: 0.9, h: 0.95, valign: "middle", bold: true, fontSize: 40, color: i ? C.accent1 : C.accent5 });
    txt(s, v, { x: x + 2.35, y: 3.9, w: 1.9, h: 0.9, valign: "middle", fontSize: 13 });
  });
  s.addNotes("Replays cover one scenario per workload type, chosen where the two methods differ most, so they illustrate the " +
             "difference rather than the average. Each replay's high-load count matches the simulator.");

  // ------------------------------------------------------------------ 15. takeaways
  s = pres.addSlide({ masterName: "Closing dark", sectionTitle: "Wrap-up" });
  s.addText("The workload and the data decide the payoff", { placeholder: "title" });
  const take = [["Prediction pays off", "Forecast placement plus predictive migration gives the fewest high-load slots at similar cost; mixed, Azure and pressure loads gain most over C final."],
                ["Retrained models help further", "LightGBM models trained on more varied data cut high-load by 28% vs C final on 5000 VMs, with fewer migrations."],
                ["Costs and limits", "Slightly more rejections and hosts; the simulator does not model slowdown, so 85% stands in for SLA risk."]];
  take.forEach(([k, v], i) => {
    const y = 1.2 + i * 1.0;
    s.addShape(pres.shapes.OVAL, { x: 0.5, y: y + 0.08, w: 0.55, h: 0.55, fill: { color: HEX.accent2 }, line: { type: "none" }, objectName: `take ${i + 1} circle` });
    txt(s, String(i + 1), { x: 0.5, y: y + 0.08, w: 0.55, h: 0.55, align: "center", valign: "middle", bold: true, fontSize: 18, color: C.text2 });
    txt(s, k, { x: 1.25, y, w: 8.2, h: 0.35, bold: true, fontSize: 17, color: C.background1 });
    txt(s, v, { x: 1.25, y: y + 0.36, w: 8.2, h: 0.55, fontSize: 14, color: C.background2 });
  });
  s.addShape(pres.shapes.LINE, { x: 0.5, y: 4.3, w: 9, h: 0, line: { color: HEX.accent4, width: 0.75 }, objectName: "divider" });
  txt(s, [{ text: "Source  ", options: { bold: true, color: C.accent2 } },
          { text: "github.com/Appledog3572/Machine-Learning-For-VM-Allocation (branch task-a-migration-study)", options: { color: C.background1 } }],
      { x: 0.5, y: 4.45, w: 9, h: 0.3, fontSize: 12 });
  txt(s, [{ text: "Credit  ", options: { bold: true, color: C.accent2 } }, { text: FOOT, options: { color: C.background1 } }],
      { x: 0.5, y: 4.8, w: 9, h: 0.3, fontSize: 12 });
  s.addNotes("Main message: prediction helps, and better-trained models help more, at a small rejection cost. Next steps would be " +
             "modelling performance loss directly and testing memory-aware policies, which Azure V2 cannot support.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
