// Builds LLM_FineTuning_TextToSQL.pptx: title, 1 survey slide, 3 project slides.
// Numbers come from ../outputs/summary.json (summarize.py); app screenshot from ./img/app.png.
// Run: NODE_PATH=<dir with pptxgenjs + image-size> node slides/build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sizeOf = require("image-size").imageSize || require("image-size");

const ROOT = path.join(__dirname, "..");
const S = JSON.parse(fs.readFileSync(path.join(ROOT, "outputs/summary.json")));
const IMG = (f) => path.join(__dirname, "img", f);

const STUDENT = { name: "Shreyash Yadav",
  course: "CSYE7380 20134 Theory & Prac App AI Gen Model SEC 08 Fall 2026 [VTL-1-OL]" };
const C = { ink: "1B2138", text: "2A2F45", muted: "6B7085", tint: "F3F4F8", line: "DDE0EA",
  base: "8A8FA3", ft: "2A9D8F", acc: "E07A3F", white: "FFFFFF", soft: "C9CDE0" };
const HEAD = "Cambria", BODY = "Calibri";
const pct = (x) => `${Math.round(x * 100)}%`, pct1 = (x) => `${(x * 100).toFixed(1)}%`;
const B = S.base, F = S.finetuned, T = S.train;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "LLM Fine-Tuning: Text-to-SQL";
pres.author = STUDENT.name;

const txt = (s, t, o) => s.addText(t, { fontFace: BODY, margin: 0, isTextBox: true, valign: "top", ...o });
function title(s, t, sub) {
  txt(s, t, { x: 0.5, y: 0.28, w: 9, h: 0.55, fontFace: HEAD, fontSize: 24, bold: true, color: C.ink });
  if (sub) txt(s, sub, { x: 0.5, y: 0.83, w: 9, h: 0.3, fontSize: 12.5, color: C.muted });
}
function footer(s, n) {
  txt(s, `${STUDENT.name}  ·  CSYE7380  ·  ${n}`, { x: 0.5, y: 5.28, w: 9, h: 0.22, fontSize: 9,
    color: C.muted, align: "right" });
}
function card(s, x, y, w, h, fill = C.tint) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.07, fill: { color: fill }, line: { color: fill } });
}
// runs: [boldLead, rest] or string
function bullets(s, items, o) {
  const runs = [];
  items.forEach((it, i) => {
    const br = i < items.length - 1;
    if (Array.isArray(it)) {
      runs.push({ text: it[0] + " ", options: { bullet: o.bullet !== false, bold: true, color: o.lead || C.ink } });
      runs.push({ text: it[1], options: { breakLine: br } });
    } else runs.push({ text: it, options: { bullet: o.bullet !== false, breakLine: br } });
  });
  txt(s, runs, { fontSize: 11.5, color: C.text, paraSpaceAfter: 4, ...o });
}

// ------------------------------------------------------------------ 1. Title
{
  const s = pres.addSlide();
  s.background = { color: C.ink };
  txt(s, "Fine-Tuning LLMs", { x: 0.6, y: 0.85, w: 8.8, h: 0.8, fontFace: HEAD, fontSize: 40, bold: true, color: C.white });
  txt(s, "A survey of the major approaches, and a LoRA fine-tune of Qwen2.5-0.5B-Instruct that turns a database " +
    "schema + question into SQL with an explanation (Gretel synthetic_text_to_sql)",
  { x: 0.6, y: 1.8, w: 8.2, h: 1.0, fontSize: 15, color: C.soft });
  txt(s, [
    { text: STUDENT.name, options: { bold: true, fontSize: 16, color: C.white, breakLine: true } },
    { text: STUDENT.course, options: { fontSize: 12, color: C.soft } },
  ], { x: 0.6, y: 4.0, w: 8.8, h: 1.1, paraSpaceAfter: 4 });
}

// ------------------------------------------------------------------ 2. Survey (the one survey slide)
{
  const s = pres.addSlide();
  title(s, "LLM fine-tuning: the major approaches",
    "Adapt a pretrained model by changing what is trained (all weights vs a few) and what signal it learns from");
  // pipeline strip
  const stages = [["Pretraining", "next-token on web-scale text"], ["Supervised fine-tuning", "(prompt, answer) pairs"],
    ["Preference alignment", "chosen vs rejected answers"]];
  stages.forEach(([h, b], i) => {
    const x = 0.5 + i * 3.05;
    card(s, x, 1.25, 2.75, 0.55, i === 0 ? "E7E9F0" : C.tint);
    txt(s, [{ text: h, options: { bold: true, color: C.ink, breakLine: true } }, { text: b, options: { color: C.muted } }],
      { x: x + 0.12, y: 1.29, w: 2.6, h: 0.5, fontSize: 10.5 });
    if (i < 2) s.addShape(pres.shapes.LINE, { x: x + 2.78, y: 1.525, w: 0.24, h: 0,
      line: { color: C.muted, width: 1.25, endArrowType: "triangle" } });
  });
  const cols = [
    { h: "1 · Full fine-tuning", c: C.ink, sub: "update every weight",
      items: [["Instruction tuning:", "FLAN, T0, InstructGPT SFT, many tasks phrased as instructions"],
        ["Continued pretraining:", "domain text first (code, biomed, legal)"],
        ["Cost:", "optimizer state ≈ 3–4× model size; one full copy per task"]] },
    { h: "2 · Parameter-efficient (PEFT)", c: C.ft, sub: "freeze the base, train <2% of weights",
      items: [["Adapters:", "small bottleneck layers inserted per block"],
        ["Prefix / prompt tuning:", "learn soft tokens prepended to the input"],
        ["LoRA:", "ΔW = B·A, low-rank update on attention/MLP; merges back at zero latency"],
        ["QLoRA / DoRA:", "LoRA on a 4-bit base; magnitude/direction split"]] },
    { h: "3 · Alignment from feedback", c: C.acc, sub: "learn from preferences or rewards",
      items: [["RLHF (PPO):", "reward model trained on human rankings, then RL"],
        ["DPO / ORPO / KTO:", "optimise preferences directly, no reward model or RL loop"],
        ["RL with verifiable rewards:", "GRPO on math/code where answers can be checked"]] },
  ];
  cols.forEach((col, i) => {
    const x = 0.5 + i * 3.05, y = 2.0;
    card(s, x, y, 2.85, 2.6);
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 2.85, h: 0.06, fill: { color: col.c }, line: { color: col.c } });
    txt(s, col.h, { x: x + 0.15, y: y + 0.14, w: 2.6, h: 0.3, fontSize: 13, bold: true, color: col.c });
    txt(s, col.sub, { x: x + 0.15, y: y + 0.43, w: 2.6, h: 0.25, fontSize: 10, italic: true, color: C.muted });
    bullets(s, col.items, { x: x + 0.15, y: y + 0.72, w: 2.6, h: 1.85, fontSize: 10.5, lead: C.ink });
  });
  card(s, 0.5, 4.72, 9.0, 0.45, "E8F5F3");
  txt(s, [{ text: "Choosing: ", options: { bold: true, color: C.ink } },
    { text: "new format or skill with labelled pairs → SFT, usually LoRA/QLoRA on a single GPU; new knowledge → continued " +
      "pretraining or RAG; tone, safety, helpfulness → DPO/RLHF. This project: LoRA SFT.", options: { color: C.text } }],
  { x: 0.65, y: 4.78, w: 8.7, h: 0.36, fontSize: 10.5, valign: "middle" });
  footer(s, 2);
  s.addNotes("References: Houlsby et al. 2019 (Adapters, arXiv:1902.00751); Li & Liang 2021 (Prefix-Tuning, 2101.00190); " +
    "Lester et al. 2021 (Prompt Tuning, 2104.08691); Hu et al. 2021 (LoRA, 2106.09685); Wei et al. 2021 (FLAN, 2109.01652); " +
    "Ouyang et al. 2022 (InstructGPT/RLHF, 2203.02155); Dettmers et al. 2023 (QLoRA, 2305.14314); " +
    "Rafailov et al. 2023 (DPO, 2305.18290); Liu et al. 2024 (DoRA, 2402.09353); Shao et al. 2024 (GRPO / DeepSeekMath, 2402.03300); " +
    "Gururangan et al. 2020 (Don't Stop Pretraining, 2004.10964).");
}

// ------------------------------------------------------------------ 3. Approach
{
  const s = pres.addSlide();
  title(s, "Approach: LoRA fine-tune for SQL + explanation",
    `Qwen2.5-0.5B-Instruct · ${T.train_examples.toLocaleString()} Gretel training rows · trained locally on an 8 GB Apple M3`);
  // prompt / target format
  card(s, 0.5, 1.25, 4.6, 2.15);
  txt(s, "One training example", { x: 0.65, y: 1.33, w: 4.3, h: 0.25, fontSize: 11.5, bold: true, color: C.ink });
  txt(s, [
    { text: "system: ", options: { bold: true, color: C.muted } },
    { text: "text-to-SQL assistant; reply as SQL: … / Explanation: …", options: { breakLine: true } },
    { text: "user: ", options: { bold: true, color: C.muted } },
    { text: "Database schema: CREATE TABLE … ; INSERT …\nQuestion: <natural language>", options: { breakLine: true } },
    { text: "assistant (loss here only): ", options: { bold: true, color: C.ft } },
    { text: "SQL: SELECT …\nExplanation: This query …", options: {} },
  ], { x: 0.65, y: 1.62, w: 4.35, h: 1.75, fontFace: "Courier New", fontSize: 9.5, color: C.text, paraSpaceAfter: 5 });
  bullets(s, [
    ["Data:", "sql_context (schema + rows), sql_prompt → sql + sql_explanation; ≤768 tokens"],
    ["LoRA:", `r = ${T.lora_r}, α = ${T.lora_alpha} on q,k,v,o + MLP; ${(T.trainable_params / 1e6).toFixed(1)}M of ` +
      `${(T.total_params / 1e6).toFixed(0)}M params trained (${(100 * T.trainable_params / T.total_params).toFixed(1)}%)`],
    ["Training:", `${T.epochs} epoch, batch ${T.batch * T.accum}, lr ${T.lr.toExponential(0).replace("e-", "e−")}, cosine, bf16 base + fp32 adapters, ` +
      `${Math.round(T.minutes)} min`],
    ["Evaluation:", `${B.n} held-out test rows (stratified by complexity), greedy decoding, same prompt for both models`],
  ], { x: 0.5, y: 3.55, w: 4.6, h: 1.65, fontSize: 11 });
  // loss curve
  s.addChart(pres.charts.LINE, [{ name: "loss", labels: S.loss_curve.step.map(String), values: S.loss_curve.loss }], {
    x: 5.35, y: 1.2, w: 4.2, h: 2.4, chartColors: [C.ft], lineSize: 2, lineDataSymbol: "none",
    showTitle: true, title: "Training loss on the reply tokens (10-step mean)", titleFontSize: 10.5, titleColor: C.muted,
    titleFontFace: BODY, catAxisLabelFontSize: 8, valAxisLabelFontSize: 8, catAxisLabelColor: C.muted,
    valAxisLabelColor: C.muted, valGridLine: { color: "E3E5EC", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: false, catAxisLabelFrequency: Math.ceil(S.loss_curve.step.length / 6), valAxisLabelFormatCode: "0.00",
    catAxisTitle: "optimizer step", showCatAxisTitle: true, catAxisTitleFontSize: 8.5, catAxisTitleColor: C.muted });
  card(s, 5.35, 3.75, 4.2, 1.42);
  txt(s, [{ text: "Scoring", options: { bold: true, color: C.ink, breakLine: true } },
    { text: "Each schema's CREATE + INSERT statements are loaded into a fresh SQLite DB. A prediction counts as correct " +
      "if it returns the same rows as the gold query (or leaves the same table state, for INSERT/UPDATE/DELETE). " +
      "Exact string match and explanation ROUGE-L are reported too.", options: { color: C.text } }],
  { x: 5.5, y: 3.83, w: 3.95, h: 1.3, fontSize: 10.5, paraSpaceAfter: 3 });
  footer(s, 3);
}

// ------------------------------------------------------------------ 4. Results
{
  const s = pres.addSlide();
  title(s, `Results: execution accuracy ${pct1(B.exec_match)} → ${pct1(F.exec_match)}`,
    `Same ${B.n} held-out questions, before vs after fine-tuning`);
  const labels = ["Correct result", "Runs in SQLite", "Follows SQL / Explanation format", "Explanation ROUGE-L (×100)"];
  const keys = ["exec_match", "valid", "format_ok", "rougeL_expl"];
  s.addChart(pres.charts.BAR, [
    { name: "Base", labels, values: keys.map((k) => +(B[k] * 100).toFixed(1)) },
    { name: "Fine-tuned", labels, values: keys.map((k) => +(F[k] * 100).toFixed(1)) }], {
    x: 0.4, y: 1.2, w: 5.3, h: 2.85, barDir: "bar", barGrouping: "clustered", chartColors: [C.base, C.ft],
    valAxisMaxVal: 112, valAxisMinVal: 0, showValue: true, dataLabelFontSize: 10, dataLabelColor: C.text,
    dataLabelFormatCode: "0.0", catAxisLabelFontSize: 11, valAxisHidden: true, catAxisLabelColor: C.text,
    catAxisOrientation: "maxMin", valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "t", legendFontSize: 10.5, barGapWidthPct: 45 });
  const cx = Object.keys(S.by_complexity).filter((c) => S.by_complexity[c].n >= 9);
  const lab = cx.map((c) => `${c} (${S.by_complexity[c].n})`);
  s.addChart(pres.charts.BAR, [
    { name: "Base", labels: lab, values: cx.map((c) => +(S.by_complexity[c].base * 100).toFixed(0)) },
    { name: "Fine-tuned", labels: lab, values: cx.map((c) => +(S.by_complexity[c].finetuned * 100).toFixed(0)) }], {
    x: 5.9, y: 1.2, w: 3.7, h: 2.85, barDir: "bar", barGrouping: "clustered", chartColors: [C.base, C.ft],
    valAxisMaxVal: 100, valAxisMinVal: 0, showValue: true, dataLabelFontSize: 9.5, dataLabelColor: C.text,
    catAxisLabelFontSize: 10, valAxisHidden: true, catAxisOrientation: "maxMin", catAxisLabelColor: C.text,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 45,
    showTitle: true, title: "Correct result by query type (n questions)", titleFontSize: 10.5, titleColor: C.muted, titleFontFace: BODY });
  const stat = (x, big, label, color) => {
    card(s, x, 4.25, 2.9, 0.92);
    txt(s, big, { x: x + 0.15, y: 4.31, w: 2.6, h: 0.42, fontFace: HEAD, fontSize: 20, bold: true, color });
    txt(s, label, { x: x + 0.15, y: 4.73, w: 2.65, h: 0.4, fontSize: 10, color: C.text });
  };
  stat(0.5, `+${S.fixed} / −${S.broke}`, `questions fixed / broken by fine-tuning (of ${B.n})`, C.ft);
  stat(3.55, `${Math.round(B.avg_reply_words)} → ${Math.round(F.avg_reply_words)} words`, "per reply: no preambles or markdown, always the SQL + explanation", C.ft);
  stat(6.6, "Lower bound", "one gold query per question; some misses are valid alternatives", C.acc);
  footer(s, 4);
  const small = Object.keys(S.by_complexity).filter((c) => S.by_complexity[c].n < 9)
    .map((c) => `${c} (n=${S.by_complexity[c].n}): ${pct(S.by_complexity[c].base)} → ${pct(S.by_complexity[c].finetuned)}`).join("; ");
  s.addNotes(`Exact SQL string match: ${pct1(B.exact_match)} → ${pct1(F.exact_match)}. ` +
    `Queries that fail to run: ${Math.round((1 - B.valid) * B.n)} → ${Math.round((1 - F.valid) * F.n)}. ` +
    `Explanation present: ${pct(B.has_explanation)} → ${pct(F.has_explanation)}. Small groups not charted: ${small}. ` +
    "Caveat: the gold SQL is one valid answer; some misses are reasonable alternatives (different columns, or INSERTs with " +
    "invented values), so execution match is a lower bound for both models.");
}

// ------------------------------------------------------------------ 5. Interface + takeaways
{
  const s = pres.addSlide();
  title(s, "Interface: query the fine-tuned model", "Gradio app (app.py): schema + question in; SQL, explanation and the result on your data out");
  let h = 0;
  if (fs.existsSync(IMG("app.png"))) {
    const { width, height } = sizeOf(fs.readFileSync(IMG("app.png")));
    const w = 5.4; h = Math.min(3.9, w * height / width);
    s.addImage({ path: IMG("app.png"), x: 0.5, y: 1.2, w: h < 3.9 ? w : 3.9 * width / height, h });
    s.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.2, w: h < 3.9 ? w : 3.9 * width / height, h,
      fill: { type: "none" }, line: { color: C.line, width: 0.75 } });
  }
  const ex = S.example;
  if (ex) {
    card(s, 6.1, 1.2, 3.45, 2.35);
    txt(s, [{ text: "Held-out example", options: { bold: true, color: C.ink, breakLine: true } },
      { text: ex.question, options: { italic: true, color: C.text, breakLine: true } },
      { text: "Base: ", options: { bold: true, color: C.base } },
      { text: ex.base_sql.replace(/\s+/g, " ") + (ex.base_valid ? "  (runs, wrong result)" : "  (error)"),
        options: { fontFace: "Courier New", fontSize: 8, color: C.text, breakLine: true } },
      { text: "Fine-tuned: ", options: { bold: true, color: C.ft } },
      { text: ex.ft_sql.replace(/\s+/g, " ") + "  ✓", options: { fontFace: "Courier New", fontSize: 8, color: C.text } }],
    { x: 6.22, y: 1.27, w: 3.22, h: 2.25, fontSize: 9.5, paraSpaceAfter: 4 });
  }
  bullets(s, [
    ["Takeaway:", `${(100 * T.trainable_params / T.total_params).toFixed(1)}% of the weights and ${Math.round(T.minutes)} min ` +
      `on a laptop moved execution accuracy by ${((F.exec_match - B.exec_match) * 100).toFixed(1)} points`],
    ["Limits:", "0.5B model, still weak on joins and subqueries; scoring depends on one gold query"],
    ["Next:", "larger base (1.5–7B with QLoRA), all 100k rows, then RL with execution feedback as the reward"],
  ], { x: 6.1, y: 3.65, w: 3.45, h: 1.55, fontSize: 10 });
  footer(s, 5);
}

pres.writeFile({ fileName: path.join(__dirname, "LLM_FineTuning_TextToSQL.pptx") })
  .then((f) => console.log("wrote", f));
