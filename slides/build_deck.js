// Builds vm_overload_prediction.pptx: the Group 18 deck about our predictive placement + migration method.
// Numbers come from ../ml_migration/results_big (5000-VM pool; the 500-VM pilot in the notes is ../ml_migration/results).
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
const M = { trad: HEX.accent2, rule: HEX.accent4, ours: HEX.accent1, orac: HEX.accent6 };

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

const WL = {   // high-load % by workload, from ../ml_migration/results_big/by_workload_ratio.csv
  trad: [0.2796, 0.3093, 0.0525, 0.0408, 0.7422, 0.1484, 0.195],
  rule: [0.1383, 0.0878, 0.0521, 0.0374, 0.1672, 0.1485, 0.1052],
  ours: [0.1274, 0.068, 0.0194, 0.0328, 0.1417, 0.0682, 0.0626],
};

async function main() {
  // ------------------------------------------------------------------ 1. title
  pres.addSection({ title: "Motivation" });
  let s = pres.addSlide({ masterName: "Title dark", sectionTitle: "Motivation" });
  s.addText("Can We Predict VM Overload Before It Happens?", { placeholder: "title" });
  s.addText("Forecast-guided VM placement and migration with machine learning", { placeholder: "body" });
  txt(s, FOOT, { x: 0.6, y: 4.7, w: 8.8, h: 0.4, fontSize: 14, color: C.accent2, bold: true });
  s.addNotes("We ask whether predicting CPU load lets a cloud host avoid overload. Our method uses two forecasts: one to decide " +
             "where a new VM goes, and one to decide when a running VM should move.");

  // ------------------------------------------------------------------ 2. the hotspot problem
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Motivation" });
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
      { text: "4 cores · 8 GB", options: { fontSize: 12, breakLine: true } },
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

  // ------------------------------------------------------------------ 3. why reacting is too late
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Motivation" });
  s.addText("Reacting means the hotspot already happened", { placeholder: "title" });
  const mins = ["−40", "−35", "−30", "−25", "−20", "−15", "−10", "−5", "0", "+5", "+10", "+15"];
  s.addChart(pres.charts.LINE, [
    { name: "Host CPU load", labels: mins, values: [50, 52, 37, 39, 46, 52, 57, 83, 88, 66, 70, 36] },
    { name: "85% limit", labels: mins, values: mins.map(() => 85) },
  ], {
    x: 0.5, y: 1.15, w: 5.7, h: 3.9, chartColors: [HEX.accent2, HEX.accent3], lineSize: 2.5, lineDataSymbolSize: 6,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: "0\"%\"",
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, valAxisLabelColor: HEX.dk1, valAxisLabelFontSize: 12,
    valGridLine: { color: "DDE3E8", size: 0.5 }, catGridLine: { style: "none" },
    showCatAxisTitle: true, catAxisTitle: "Minutes from the overload", catAxisTitleFontSize: 12, catAxisTitleColor: HEX.dk1, catAxisTitleFontFace: "+mn-lt",
    showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.dk1,
    showTitle: true, title: "One host under a reactive rule (bursty test scenario)", titleFontSize: 13, titleColor: HEX.dk2, ...chartText,
  });
  [["0 min", "The host reaches 88%. The rule has not acted: it looks at the last slot, which showed only 83%.", C.accent3],
   ["+5 min", "The rule sees the overload and moves a VM, one slot too late.", C.text2],
   ["Our goal", "Forecast the load, so the VM is placed well or moved before the peak.", C.accent1]].forEach(([k, v, col], i) => {
    const y = 1.2 + i * 1.28;
    card(s, 6.5, y, 3.0, 1.15, HEX.lt2, `moment ${i + 1}`);
    txt(s, k, { x: 6.65, y: y + 0.1, w: 2.7, h: 0.32, bold: true, color: col, fontSize: 15 });
    txt(s, v, { x: 6.65, y: y + 0.43, w: 2.75, h: 0.65, fontSize: 12 });
  });
  s.addNotes("Real data from our test set: scenario test2, bursty, seed 515061, host h01, under the reactive baseline. Load climbs " +
             "from 57% to 83% to 88% in ten minutes. The rule looks at the previous slot, so it moves a VM only after the overload.");

  // ------------------------------------------------------------------ 4. method overview
  pres.addSection({ title: "Method" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("Our method: two forecasts, two decisions", { placeholder: "title" });
  const lanes = [
    ["When a VM arrives", HEX.accent1, [[fa.FaServer, "VM peak model", "Forecasts this VM's highest CPU over the next hour"],
                                        [fa.FaMapMarkerAlt, "Predictive placement", "Puts the VM on a host that should stay at or below 85%"]]],
    ["Every 5 minutes", HEX.accent5, [[fa.FaHeartbeat, "Host risk model", "Gives the probability that a host exceeds 85% in this slot"],
                                      [fa.FaExchangeAlt, "Predictive migration", "Moves a VM off the host before the slot is overloaded"]]],
  ];
  for (let r = 0; r < 2; r++) {
    const y = 1.25 + r * 1.6, [when, col, boxes] = lanes[r];
    card(s, 0.5, y, 1.7, 1.4, col, `lane ${r + 1}`);
    txt(s, when, { x: 0.6, y, w: 1.5, h: 1.4, align: "center", valign: "middle", bold: true, fontSize: 16, color: C.background1 });
    for (let b = 0; b < 2; b++) {
      const x = 2.6 + b * 3.6;
      arrow(s, x - 0.37, y + 0.7, x - 0.03, y + 0.7, `lane ${r + 1} arrow ${b + 1}`);
      card(s, x, y, b ? 3.3 : 3.2, 1.4, HEX.lt2, `lane ${r + 1} box ${b + 1}`);
      await badge(s, boxes[b][0], x + 0.15, y + 0.4, 0.6, col, `lane ${r + 1} box ${b + 1}`);
      txt(s, boxes[b][1], { x: x + 0.9, y: y + 0.17, w: 2.25, h: 0.35, bold: true, fontSize: 15, color: C.text2 });
      txt(s, boxes[b][2], { x: x + 0.9, y: y + 0.54, w: 2.25, h: 0.8, fontSize: 13 });
    }
  }
  card(s, 0.5, 4.45, 9, 0.55, HEX.dk2, "input note");
  txt(s, "Both models see only the past hour of CPU use (12 slots), never the future", { x: 0.7, y: 4.45, w: 8.6, h: 0.55, valign: "middle", bold: true, fontSize: 14, color: C.background1 });
  s.addNotes("Placement happens once, but load keeps changing, so we predict at both moments. The VM model looks an hour ahead " +
             "because a placement lasts. The host model looks at the slot about to run, because migration can act at once.");

  // ------------------------------------------------------------------ 5. placement
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("Placement: use the next hour, not the last slot", { placeholder: "title" });
  [["Forecast each VM's peak", "90th percentile of its highest CPU in the next hour, scaled by 0.95"],
   ["Add it up per host", "Forecast peaks of the VMs already there plus the new VM"],
   ["Pick the fullest safe host", "Highest estimate that stays at or below 85%; if none, the least loaded host"]].forEach(([k, v], i) => {
    const y = 1.2 + i * 1.0;
    s.addShape(pres.shapes.OVAL, { x: 0.5, y: y + 0.05, w: 0.5, h: 0.5, fill: { color: HEX.accent1 }, line: { type: "none" }, objectName: `place ${i + 1} circle` });
    txt(s, String(i + 1), { x: 0.5, y: y + 0.05, w: 0.5, h: 0.5, align: "center", valign: "middle", bold: true, fontSize: 16, color: C.background1 });
    txt(s, k, { x: 1.2, y, w: 3.7, h: 0.32, bold: true, fontSize: 16, color: C.text2 });
    txt(s, v, { x: 1.2, y: y + 0.33, w: 3.7, h: 0.6, fontSize: 13 });
  });
  [["Last-slot load", [80, 70], "A"], ["Our forecast", [92, 74], "B"]].forEach(([head, vals, pick], p) => {
    const x = 5.2 + p * 2.2;
    card(s, x, 1.2, 2.1, 2.95, HEX.lt2, `example ${p + 1}`);
    txt(s, head, { x: x + 0.15, y: 1.3, w: 1.8, h: 0.35, bold: true, fontSize: 14, color: C.text2 });
    ["Host A", "Host B"].forEach((h, k) => {
      const y = 1.8 + k * 0.75, hot = vals[k] > 85;
      txt(s, `${h}  ${vals[k]}%`, { x: x + 0.15, y, w: 1.8, h: 0.28, fontSize: 12, bold: true, color: hot ? C.accent3 : C.text1 });
      s.addShape(pres.shapes.RECTANGLE, { x: x + 0.15, y: y + 0.3, w: 1.8, h: 0.16, fill: { color: HEX.lt1 }, line: { type: "none" }, objectName: `track ${p}${k}` });
      s.addShape(pres.shapes.RECTANGLE, { x: x + 0.15, y: y + 0.3, w: 1.8 * vals[k] / 100, h: 0.16, fill: { color: hot ? HEX.accent3 : HEX.accent2 }, line: { type: "none" }, objectName: `bar ${p}${k}` });
      s.addShape(pres.shapes.LINE, { x: x + 0.15 + 1.8 * 0.85, y: y + 0.24, w: 0, h: 0.28, line: { color: HEX.dk2, width: 1, dashType: "dash" }, objectName: `limit ${p}${k}` });
    });
    card(s, x + 0.15, 3.4, 1.8, 0.58, p ? HEX.accent1 : HEX.dk2, `pick ${p + 1}`);
    txt(s, `Selects ${pick}`, { x: x + 0.15, y: 3.4, w: 1.8, h: 0.58, align: "center", valign: "middle", bold: true, color: C.background1, fontSize: 15 });
  });
  card(s, 0.5, 4.35, 9, 0.65, HEX.dk2, "placement note");
  txt(s, "Illustration with two feasible hosts; dashed line = 85%. A VM is rejected only if no host has the cores and RAM.",
      { x: 0.7, y: 4.35, w: 8.6, h: 0.65, valign: "middle", fontSize: 13, color: C.background1 });
  s.addNotes("With last-slot input, Host A looks safe and is the fullest, so it wins. The forecast sees A heading to 92% and " +
             "picks B. We use the 90th percentile because underestimating a peak is what creates hotspots. " +
             "Percentile and scale were both chosen on validation.");

  // ------------------------------------------------------------------ 6. migration
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("Migration: move a VM before the host overloads", { placeholder: "title" });
  const mig = [
    [fa.FaExclamationTriangle, HEX.accent3, "Flag the host", "Overload probability P is above 0.15"],
    [fa.FaHandPointer, HEX.accent2, "Choose the VM", "Smallest-RAM VM whose removal brings P back to 0.15 or less"],
    [fa.FaShieldAlt, HEX.accent5, "Check the target", "Its forecast load stays within 85% and its P within 0.3"],
    [fa.FaExchangeAlt, HEX.accent1, "Move it", "One VM per flagged host per slot, then that VM rests 30 minutes"],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.5 + i * 2.3;
    card(s, x, 1.25, 2.1, 2.75, HEX.lt2, `migration ${i + 1}`);
    await badge(s, mig[i][0], x + 0.7, 1.45, 0.7, mig[i][1], `migration ${i + 1}`);
    txt(s, mig[i][2], { x: x + 0.12, y: 2.3, w: 1.86, h: 0.35, bold: true, align: "center", color: C.text2, fontSize: 15 });
    txt(s, mig[i][3], { x: x + 0.15, y: 2.7, w: 1.8, h: 1.2, align: "center", fontSize: 13 });
  }
  for (let i = 0; i < 3; i++) arrow(s, 0.5 + i * 2.3 + 1.5, 1.8, 0.5 + i * 2.3 + 2.9, 1.8, `migration arrow ${i + 1}`);   // above the cards
  card(s, 0.5, 4.2, 9, 0.8, HEX.dk2, "target guard");
  txt(s, [{ text: "Why check the target?  ", options: { bold: true, color: C.accent2 } },
          { text: "Moving a VM should remove a hotspot, not carry it to another host. If no host qualifies, nothing moves.", options: { color: C.background1 } }],
      { x: 0.7, y: 4.2, w: 8.6, h: 0.8, valign: "middle", fontSize: 14 });
  s.addNotes("If no single VM brings the risk down to 0.15, we move the one whose removal lowers the risk most. VMs that arrived " +
             "in this slot are not moved. The 0.15 and 0.3 thresholds were chosen on validation.");

  // ------------------------------------------------------------------ 7. models
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("What the two models learn from", { placeholder: "title" });
  const feat = [
    [fa.FaServer, "VM peak model", "LightGBM quantile regression, 21 features", HEX.accent1,
     [["Input", "One VM's CPU use, last 12 slots"],
      ["Features", "12 raw values; mean, max, min, spread; recent peak; recent changes and jumps"],
      ["Target", "Its highest CPU in the next 12 slots"]]],
    [fa.FaHeartbeat, "Host risk model", "LightGBM classifier, 22 features", HEX.accent5,
     [["Input", "All VMs on the host, last 12 slots"],
      ["Features", "Host load level, trend and headroom; VM peaks and rises; VM count, core use and load correlation"],
      ["Target", "Host CPU above 85% in this slot?"]]],
  ];
  for (let i = 0; i < 2; i++) {
    const x = 0.5 + i * 4.6;
    card(s, x, 1.2, 4.4, 2.95, HEX.lt2, `model ${i + 1}`);
    await badge(s, feat[i][0], x + 0.2, 1.35, 0.6, feat[i][3], `model ${i + 1}`);
    txt(s, feat[i][1], { x: x + 0.95, y: 1.35, w: 3.3, h: 0.32, bold: true, color: C.text2, fontSize: 16 });
    txt(s, feat[i][2], { x: x + 0.95, y: 1.68, w: 3.3, h: 0.3, fontSize: 12, color: C.accent5 });
    [2.2, 2.65, 3.45].forEach((y, j) => {
      txt(s, feat[i][4][j][0], { x: x + 0.2, y, w: 0.95, h: 0.4, bold: true, fontSize: 13, color: C.text2 });
      txt(s, feat[i][4][j][1], { x: x + 1.2, y, w: 3.05, h: j === 1 ? 0.75 : 0.45, fontSize: 13 });
    });
  }
  card(s, 0.5, 4.3, 9, 0.7, HEX.dk2, "training data");
  txt(s, [{ text: "Training the host model  ", options: { bold: true, color: C.accent2 } },
          { text: "4.8 million simulated host states, including what-if moves; only 0.4% are overloads", options: { color: C.background1 } }],
      { x: 0.7, y: 4.3, w: 8.6, h: 0.7, valign: "middle", fontSize: 14 });
  s.addNotes("There is no public log of host states, so we simulate them: four different placement and migration policies on the " +
             "training scenarios, plus random what-if cases where one VM is added to or removed from a host. Those what-if cases " +
             "matter because migration asks exactly that question. Neither model sees VM type or customer data.");

  // ------------------------------------------------------------------ 8. pipeline
  pres.addSection({ title: "Experiment" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Experiment" });
  s.addText("From workload traces to a scored decision", { placeholder: "title" });
  const steps = [
    [fa.FaDatabase, "Azure traces", "Public Dataset V2, 5000 sampled VMs"],
    [fa.FaLayerGroup, "Scenarios", "8 hosts, 60 VMs, 8 workload types"],
    [fa.FaCogs, "Slot simulator", "Place, migrate and score every 5 minutes"],
    [fa.FaCheckDouble, "CloudSim Plus", "Replays main results; identical metrics"],
    [fa.FaChartBar, "Metrics", "High-load, migrations, rejection"],
    [fa.FaPlayCircle, "Dashboard", "Replay one scenario step by step"],
  ];
  for (let i = 0; i < steps.length; i++) {
    const x = 0.5 + i * 1.53;
    await badge(s, steps[i][0], x + 0.33, 1.35, 0.7, i === 2 ? HEX.accent2 : HEX.accent1, `step ${i + 1}`);
    card(s, x, 2.25, 1.35, 1.8, HEX.lt2, `step ${i + 1} card`);
    txt(s, steps[i][1], { x: x + 0.05, y: 2.4, w: 1.25, h: 0.55, bold: true, color: C.text2, align: "center", fontSize: 14 });
    txt(s, steps[i][2], { x: x + 0.1, y: 3.0, w: 1.15, h: 0.95, align: "center", fontSize: 12 });
    if (i < steps.length - 1) arrow(s, x + 1.12, 1.7, x + 1.77, 1.7, `arrow ${i + 1}`);
  }
  txt(s, "Decisions use only the past 12 slots (1 hour); scoring uses the actual CPU of the current slot.",
      { x: 0.5, y: 4.3, w: 9, h: 0.4, fontSize: 13, italic: true, color: C.accent5 });
  s.addNotes("Traces come from the Azure Public Dataset V2. Workloads: scaled Azure, periodic, steady, stress-ramp, stress-sudden, " +
             "bursty, pressure and mixed. A Python slot simulator makes and scores all decisions; the main results were replayed in " +
             "CloudSim Plus with identical metrics (some consolidation thresholds were not replayed).");

  // ------------------------------------------------------------------ 9. setup
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Experiment" });
  s.addText("Trained on the past, tested on unseen days", { placeholder: "title" });
  const days = [["Train", 0, 3, HEX.accent1, "fit both models"], ["Validate", 3, 1, HEX.accent5, "pick settings"], ["Test", 4, 3, HEX.accent2, "report only, never used to choose"]];
  txt(s, "Azure days", { x: 0.5, y: 1.2, w: 2, h: 0.3, fontSize: 12, color: C.accent5, bold: true });
  for (let d = 0; d < 7; d++) {
    const g = days.find(([, a, n]) => d >= a && d < a + n);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5 + d * 1.3, y: 1.5, w: 1.2, h: 0.5, rectRadius: 0.06, fill: { color: g[3] }, line: { type: "none" }, objectName: `day ${d}` });
    txt(s, `Day ${d}`, { x: 0.5 + d * 1.3, y: 1.5, w: 1.2, h: 0.5, align: "center", valign: "middle", bold: true, color: C.background1 });
  }
  days.forEach(([name, a, n, , use]) => {
    txt(s, [{ text: name + ": ", options: { bold: true } }, { text: use }], { x: 0.5 + a * 1.3, y: 2.08, w: n * 1.3 - 0.1, h: 0.5, fontSize: 13 });
  });
  [["5000", "Azure VMs in the pool", "Each scenario runs 60 VMs on 8 hosts"], ["2400", "test scenarios", "8 workload types × 100 scenarios × 3 test days"]].forEach(([big, lab, sub], i) => {
    const x = 0.5 + i * 2.45;
    card(s, x, 2.85, 2.3, 2.15, HEX.lt2, `${big} card`);
    txt(s, big, { x: x + 0.15, y: 2.95, w: 2.0, h: 0.75, bold: true, color: C.accent1, fontSize: 40 });
    txt(s, lab, { x: x + 0.15, y: 3.72, w: 2.05, h: 0.32, bold: true, fontSize: 14, color: C.text2 });
    txt(s, sub, { x: x + 0.15, y: 4.07, w: 2.05, h: 0.8, fontSize: 12 });
  });
  card(s, 5.4, 2.85, 4.1, 2.15, HEX.dk2, "selection rule");
  txt(s, [
    { text: "How we chose the settings", options: { bold: true, color: C.accent2, breakLine: true } },
    { text: "383 candidates, all run on validation", options: { bullet: true, breakLine: true } },
    { text: "Budget: at most 0.96 migrations per scenario and 2.09% rejection", options: { bullet: true, breakLine: true } },
    { text: "Within budget, lowest high-load ratio wins", options: { bullet: true } },
  ], { x: 5.6, y: 2.98, w: 3.75, h: 1.9, color: C.background1, fontSize: 14, paraSpaceAfter: 5 });
  s.addNotes("Splitting by day means the models never see the test days. 5000 is the size of the Azure pool; every " +
             "scenario has 60 VMs on 8 hosts. The budget stops the search from buying a low high-load ratio with endless " +
             "migrations or rejections. Its limits come from the validation result of our earlier ML prototype (rejection plus 0.05 points).");

  // ------------------------------------------------------------------ 10. baselines
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Experiment" });
  s.addText("What we measure against", { placeholder: "title" });
  ["Method", "Load estimate for placement", "Moves a VM when"].forEach((h, i) => {
    txt(s, h, { x: [1.0, 3.5, 6.2][i], y: 1.2, w: 2.8, h: 0.3, bold: true, fontSize: 13, color: C.accent5 });
  });
  [[M.trad, "Reactive baseline", "Load in the last slot", "the host was above 85% last slot"],
   [M.rule, "Rule-based baseline", "Peak of the last hour", "the host was above 85% last slot"],
   [M.ours, "Our method", "Forecast peak of the next hour", "the overload risk is above 0.15"],
   [M.orac, "Oracle (reference)", "True peak of the next hour", "true load is about to pass 85%"]].forEach(([col, name, pl, mg], i) => {
    const y = 1.55 + i * 0.72, our = i === 2;
    card(s, 0.5, y, 9, 0.62, our ? HEX.accent1 : HEX.lt2, `method ${i + 1}`);
    s.addShape(pres.shapes.OVAL, { x: 0.64, y: y + 0.19, w: 0.24, h: 0.24, fill: { color: our ? HEX.lt1 : col }, line: { type: "none" }, objectName: `swatch ${i + 1}` });
    const fg = our ? C.background1 : C.text1;
    txt(s, name, { x: 1.0, y, w: 2.4, h: 0.62, valign: "middle", bold: true, fontSize: 15, color: our ? C.background1 : C.text2 });
    txt(s, pl, { x: 3.5, y, w: 2.6, h: 0.62, valign: "middle", fontSize: 14, color: fg });
    txt(s, mg, { x: 6.2, y, w: 3.2, h: 0.62, valign: "middle", fontSize: 14, color: fg });
  });
  txt(s, "The baselines use no machine learning. The oracle reads the future, so it cannot be built; it shows how much room is left.",
      { x: 0.5, y: 4.5, w: 9, h: 0.5, fontSize: 13, italic: true, color: C.accent5 });
  s.addNotes("All methods share the same 85% placement rule, the same 30-minute rest after a move and one move per flagged host per slot. " +
             "The rule-based baseline is the best of 132 rule-only settings under the same validation budget, so it is a strong opponent.");

  // ------------------------------------------------------------------ 11. headline result
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("71% less high load, with half the migrations", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "High-load %", labels: ["Reactive baseline", "Rule-based baseline", "Our method", "Oracle"], values: [0.221, 0.092, 0.065, 0.028] }], {
    x: 0.5, y: 1.15, w: 5.6, h: 3.9, barDir: "bar", catAxisOrientation: "maxMin", barGapWidthPct: 70,
    chartColors: [M.trad, M.rule, M.ours, M.orac], varyColors: true,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000\"%\"", dataLabelColor: HEX.dk1, dataLabelFontSize: 12,
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 0.26, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showLegend: false, showTitle: true, title: "High-load ratio, all 2400 test scenarios (lower is better)", titleFontSize: 13, titleColor: HEX.dk2, ...chartText,
  });
  [["−71%", "high load vs the reactive baseline", "Better in 1197 scenarios, worse in 170"],
   ["−29%", "high load vs the rule-based baseline", "575 fewer host-slots, 95% CI 444 to 706"],
   ["−55%", "migrations vs the reactive baseline", "0.71 vs 1.58 per scenario"]].forEach(([big, lab, sub], i) => {
    const y = 1.15 + i * 1.32;
    card(s, 6.3, y, 3.2, 1.2, HEX.lt2, `stat ${i + 1}`);
    txt(s, big, { x: 6.45, y: y + 0.08, w: 2.95, h: 0.55, bold: true, fontSize: 30, color: C.accent1 });
    txt(s, lab, { x: 6.45, y: y + 0.62, w: 2.95, h: 0.28, bold: true, fontSize: 13, color: C.text2 });
    txt(s, sub, { x: 6.45, y: y + 0.88, w: 2.95, h: 0.26, fontSize: 12, color: C.accent5 });
  });
  s.addNotes("Our method has 3322 fewer high-load host-slots than the reactive baseline (95% CI 3094 to 3556) and 575 fewer than the " +
             "rule-based baseline. It is the lowest of the three on each of the three test days. The oracle is still 2.4 times lower, so " +
             "better forecasts could help further. The rule-based baseline moves fewer VMs than we do: 0.50 vs 0.71.");

  // ------------------------------------------------------------------ 12. by workload
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Every workload with hotspots improves", { placeholder: "title" });
  const wl = ["Azure", "Periodic", "Ramp", "Sudden", "Bursty", "Pressure", "Mixed"];
  s.addChart(pres.charts.BAR, [
    { name: "Reactive baseline", labels: wl, values: WL.trad }, { name: "Rule-based baseline", labels: wl, values: WL.rule }, { name: "Our method", labels: wl, values: WL.ours },
  ], {
    x: 0.5, y: 1.15, w: 6.0, h: 3.9, barDir: "col", barGapWidthPct: 60, chartColors: [M.trad, M.rule, M.ours], showValue: false,
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, valAxisLabelColor: HEX.dk1, valAxisLabelFontSize: 12,
    valAxisLabelFormatCode: "0.0\"%\"", valGridLine: { color: "DDE3E8", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.dk1,
    showTitle: true, title: "High-load ratio by workload", titleFontSize: 13, titleColor: HEX.dk2, ...chartText,
  });
  const cut = (i) => "−" + Math.round(100 * (1 - WL.ours[i] / WL.trad[i])) + "%";
  [[`Bursty ${cut(4)}`, "Largest cut vs the reactive baseline, and the workload that overloads most"],
   [`Sudden ${cut(3)}`, "Smallest cut: a sudden jump leaves little sign in the past hour"],
   ["Steady: no hotspots", "No method overloads a host, so there is nothing to gain (not shown)"]].forEach(([k, v], i) => {
    const y = 1.2 + i * 1.28;
    card(s, 6.8, y, 2.7, 1.15, HEX.lt2, `insight ${i + 1}`);
    txt(s, k, { x: 6.95, y: y + 0.1, w: 2.45, h: 0.35, bold: true, color: C.accent1, fontSize: 15 });
    txt(s, v, { x: 6.95, y: y + 0.45, w: 2.45, h: 0.65, fontSize: 12 });
  });
  s.addNotes("Percentages compare our method with the reactive baseline. Our method is also below the rule-based baseline on every " +
             "workload shown. A smaller study with a 500-VM pool points the same way: 64% less high load than the reactive baseline. " +
             "The explanation for sudden loads is our reading of the results, not a separate test.");

  // ------------------------------------------------------------------ 13. ablation
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Both forecasts earn their place", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "High-load %", labels: ["Rule-based baseline", "+ predictive migration", "+ placement = ours"], values: [0.092, 0.073, 0.065] }], {
    x: 0.5, y: 1.15, w: 5.6, h: 3.9, barDir: "col", barGapWidthPct: 70, chartColors: [M.rule, HEX.accent5, M.ours], varyColors: true,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000\"%\"", dataLabelColor: HEX.dk1, dataLabelFontSize: 12,
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 0.11, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showLegend: false, showTitle: true, title: "High-load ratio as each forecast is added", titleFontSize: 13, titleColor: HEX.dk2, ...chartText,
  });
  [["−21%", "from predictive migration", "408 fewer high-load host-slots (95% CI 344 to 472)", C.accent5],
   ["−11%", "more from predictive placement", "167 fewer again (95% CI 38 to 296)", C.accent1]].forEach(([big, lab, sub, col], i) => {
    const y = 1.2 + i * 1.98;
    card(s, 6.3, y, 3.2, 1.82, HEX.lt2, `part ${i + 1}`);
    txt(s, big, { x: 6.5, y: y + 0.15, w: 2.8, h: 0.65, bold: true, fontSize: 36, color: col });
    txt(s, lab, { x: 6.5, y: y + 0.82, w: 2.8, h: 0.3, bold: true, fontSize: 14, color: C.text2 });
    txt(s, sub, { x: 6.5, y: y + 1.14, w: 2.8, h: 0.55, fontSize: 12 });
  });
  s.addNotes("We start from the rule-based baseline, replace its migration rule with the host risk model, then replace its placement " +
             "estimate with the VM peak model. Each step lowers the ratio and neither interval includes zero. The last step also adds the " +
             "check on the target host, which had a very small effect on validation.");

  // ------------------------------------------------------------------ 14. costs
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("The price: slightly more rejected VMs", { placeholder: "title" });
  const ch = { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: 13 };
  s.addTable([[{ text: "Average over test scenarios", options: ch }, ...["Reactive", "Rule-based", "Ours"].map((t, i) => ({ text: t, options: { ...ch, align: "right", fill: { color: i === 2 ? HEX.accent1 : HEX.dk2 } } }))],
    ...[["High-load ratio", "0.221%", "0.092%", "0.065%"], ["Migrations per scenario", "1.58", "0.50", "0.71"], ["Memory moved", "6.70 GiB", "2.32 GiB", "3.10 GiB"],
        ["VM rejection", "1.74%", "2.07%", "2.12%"], ["Hosts in use", "5.37", "5.47", "5.50"]].map((r, i) => r.map((c, j) => ({ text: c, options: {
          fontSize: 14, bold: j === 0 || j === 3, align: j ? "right" : "left", color: j === 3 ? HEX.accent1 : HEX.dk1, fill: { color: i % 2 ? "FFFFFF" : HEX.lt2 } } })))],
    { x: 0.5, y: 1.2, w: 5.7, colW: [2.4, 1.1, 1.1, 1.1], rowH: 0.6, valign: "middle", border: { type: "none" }, fontFace: THEME.bodyFontFace, margin: 0.08 });
  [["+0.38 points of rejection", "About 1 more rejected VM in every 260 than the reactive baseline. On test days it lands just above our 2.09% budget."],
   ["Spreading out is not free", "Worst-fit with reactive migration reaches 0.050%, but uses 21% more hosts than we do and rejects 4.1% of VMs."]].forEach(([k, v], i) => {
    const y = 1.2 + i * 1.95;
    card(s, 6.5, y, 3.0, 1.75, HEX.lt2, `caveat ${i + 1}`);
    txt(s, k, { x: 6.65, y: y + 0.12, w: 2.75, h: 0.35, bold: true, fontSize: 15, color: C.accent3 });
    txt(s, v, { x: 6.65, y: y + 0.5, w: 2.75, h: 1.2, fontSize: 13 });
  });
  s.addNotes("Against the rule-based baseline, the extra rejection is 0.05 points. Likely cause: higher load estimates spread VMs a little " +
             "wider, so a few more arrivals find no host with enough free cores. Worst-fit always picks the emptiest host, which avoids " +
             "hotspots by running more hosts.");

  // ------------------------------------------------------------------ 15. dashboard
  pres.addSection({ title: "Wrap-up" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Wrap-up" });
  s.addText("Replay any decision in the dashboard", { placeholder: "title" });
  [["Open", "the dashboard and load a replay file"], ["Pick", "a scenario to replay"], ["Jump", "to the next arrival or migration"],
   ["Compare", "host load estimates and the chosen host"], ["Follow", "actual CPU of each host over the next slots"]].forEach(([k, v], i) => {
    const x = 0.5 + i * 1.85;
    s.addShape(pres.shapes.OVAL, { x: x + 0.5, y: 1.25, w: 0.6, h: 0.6, fill: { color: HEX.accent1 }, line: { type: "none" }, objectName: `replay ${i + 1} circle` });
    txt(s, String(i + 1), { x: x + 0.5, y: 1.25, w: 0.6, h: 0.6, align: "center", valign: "middle", bold: true, fontSize: 18, color: C.background1 });
    txt(s, k, { x, y: 1.95, w: 1.6, h: 0.35, align: "center", bold: true, color: C.text2, fontSize: 15 });
    txt(s, v, { x, y: 2.3, w: 1.6, h: 0.8, align: "center", fontSize: 12 });
    if (i < 4) arrow(s, x + 1.2, 1.55, x + 2.25, 1.55, `replay arrow ${i + 1}`);
  });
  card(s, 0.5, 3.35, 9, 1.65, HEX.lt2, "example");
  txt(s, "One Azure test scenario: host-slots above 85%", { x: 0.7, y: 3.47, w: 8.6, h: 0.35, bold: true, color: C.text2, fontSize: 15 });
  [["Reactive baseline", "7", "2 migrations, 3 rejected VMs"], ["Our method", "1", "3 migrations, 3 rejected VMs"]].forEach(([k, n, v], i) => {
    const x = 0.7 + i * 4.4;
    txt(s, n, { x, y: 3.88, w: 0.7, h: 0.95, valign: "middle", bold: true, fontSize: 44, color: i ? C.accent1 : C.accent3 });
    txt(s, [{ text: k, options: { bold: true, fontSize: 15, color: C.text2, breakLine: true } }, { text: v, options: { fontSize: 13 } }], { x: x + 0.85, y: 3.88, w: 3.2, h: 0.95, valign: "middle" });
  });
  s.addNotes("Scenario test1, Azure, seed 110001. It was picked to show a visible difference, so it is an illustration, not an average. " +
             "The overall result is the 2400-scenario comparison shown earlier.");

  // ------------------------------------------------------------------ 16. takeaways
  s = pres.addSlide({ masterName: "Closing dark", sectionTitle: "Wrap-up" });
  s.addText("Yes: acting on forecasts avoids most overload", { placeholder: "title" });
  [["Predict at both moments", "One forecast guides where a VM goes; another decides when it should move. Each one lowers the high-load ratio."],
   ["71% less high load", "Compared with the reactive baseline, on days the models never saw; still 29% less than the best rule without ML."],
   ["What is still open", "Rejection rises 0.38 points. The simulator does not model slowdown, so 85% CPU stands in for performance risk."]].forEach(([k, v], i) => {
    const y = 1.2 + i * 1.0;
    s.addShape(pres.shapes.OVAL, { x: 0.5, y: y + 0.08, w: 0.55, h: 0.55, fill: { color: HEX.accent2 }, line: { type: "none" }, objectName: `take ${i + 1} circle` });
    txt(s, String(i + 1), { x: 0.5, y: y + 0.08, w: 0.55, h: 0.55, align: "center", valign: "middle", bold: true, fontSize: 18, color: C.text2 });
    txt(s, k, { x: 1.25, y, w: 8.2, h: 0.35, bold: true, fontSize: 17, color: C.background1 });
    txt(s, v, { x: 1.25, y: y + 0.36, w: 8.2, h: 0.55, fontSize: 14, color: C.background2 });
  });
  txt(s, [{ text: "Source  ", options: { bold: true, color: C.accent2 } },
          { text: "github.com/Appledog3572/Machine-Learning-For-VM-Allocation", options: { color: C.background1 } }], { x: 0.5, y: 4.45, w: 9, h: 0.3, fontSize: 12 });
  txt(s, [{ text: "Credit  ", options: { bold: true, color: C.accent2 } }, { text: FOOT, options: { color: C.background1 } }], { x: 0.5, y: 4.8, w: 9, h: 0.3, fontSize: 12 });
  s.addNotes("Our method avoids 71% of the reactive baseline's high-load host-slots using only the past hour of CPU data. A simple last-hour-peak rule already gets part of that; the two forecasts cut a further 29%. Next steps: model the actual " +
             "slowdown of an overloaded host, and add memory, which the Azure V2 traces do not record over time.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
