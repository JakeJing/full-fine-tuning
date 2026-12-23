import { LABELS, NAMES, softmax, crossEntropy, logitGradient, readExamples,
         splitByGroup, headLogits, trainHead, metrics } from "./math.js";

const $ = id => document.getElementById(id);
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const pending = new Map();
let nextId = 0, head = null;

worker.onmessage = ({ data }) => {
  if (data.type === "progress") return void ($("status").textContent = data.text);
  const p = pending.get(data.id);
  pending.delete(data.id);
  data.error ? p.reject(new Error(data.error)) : p.resolve(data.result);
};
worker.onerror = () => {
  $("status").textContent = "Could not start the model worker. Check your connection and that the page is served over http(s).";
  pending.forEach(p => p.reject(new Error($("status").textContent)));
  pending.clear();
};
const ask = msg => new Promise((resolve, reject) => {
  pending.set(++nextId, { resolve, reject });
  worker.postMessage({ ...msg, id: nextId });
});

async function run(button, fn) {
  button.disabled = true;
  $("status").textContent = "Working…";
  try { await fn(); $("status").textContent = "Done."; }
  catch (e) { $("status").textContent = "Error: " + e.message; }
  finally { button.disabled = false; }
}

function bars(el, probs) {
  el.replaceChildren(...probs.map((p, k) => {
    const row = document.createElement("div");
    row.className = "bar";
    const name = document.createElement("span"), track = document.createElement("div"),
          fill = document.createElement("i"), pct = document.createElement("span");
    name.textContent = NAMES[k];
    fill.style.width = `${p * 100}%`;
    pct.textContent = `${(p * 100).toFixed(1)}%`;
    track.append(fill);
    row.append(name, track, pct);
    return row;
  }));
}

document.querySelectorAll("nav button").forEach(b => b.onclick = () => {
  document.querySelectorAll("main section").forEach(s => s.hidden = s.id !== b.dataset.tab);
  document.querySelectorAll("nav button").forEach(x => x.setAttribute("aria-pressed", x === b));
});

$("mode").onchange = () => {
  $("repo-row").hidden = $("mode").value !== "full";
  $("result").replaceChildren();
};

$("detect-btn").onclick = e => run(e.target, async () => {
  $("result").replaceChildren();
  const text = $("input").value.trim();
  if (!text) throw new Error("Paste some text first.");
  let probs;
  if ($("mode").value === "full") {
    const model = $("repo").value.trim();
    if (!model) throw new Error("Enter the Hugging Face ID of your fine-tuned model.");
    const { logits, labels } = await ask({ type: "classify", model, text });
    const order = LABELS.map(l => labels.indexOf(l));
    if (logits.length !== 3 || order.includes(-1))
      throw new Error("That model's labels must be human, ai_generated and ai_refined.");
    probs = softmax(order.map(i => logits[i]));
  } else {
    if (!head) throw new Error("No classifier yet. Train one in the Train tab, or load a saved head.");
    const [x] = await ask({ type: "embed", model: head.backbone, texts: [text] });
    probs = softmax(headLogits(head, x));
  }
  bars($("result"), probs);
});

$("csv").onchange = async () => {
  const file = $("csv").files[0];
  if (file) $("data").value = await file.text();
};

function drawCurve(history) {
  const max = Math.max(...history.map(h => Math.max(h.train, h.val)));
  const line = key => history.map((h, i) =>
    `${(i / Math.max(1, history.length - 1)) * 600},${190 - (h[key] / max) * 180}`).join(" ");
  $("train-line").setAttribute("points", line("train"));
  $("val-line").setAttribute("points", line("val"));
}

$("train-btn").onclick = e => run(e.target, async () => {
  const examples = readExamples($("data").value);
  const { train, val } = splitByGroup(examples);
  if (!val.length) throw new Error("No validation examples. Add more rows.");
  const backbone = $("backbone").value.trim();
  const vectors = await ask({ type: "embed", model: backbone, texts: [...train, ...val].map(x => x.text) });
  const X = vectors.slice(0, train.length), V = vectors.slice(train.length);
  const out = trainHead(X, train.map(x => x.y), V, val.map(x => x.y));
  head = { ...out.head, backbone };
  const pred = V.map(x => { const p = softmax(headLogits(head, x)); return p.indexOf(Math.max(...p)); });
  const m = metrics(val.map(x => x.y), pred);
  drawCurve(out.history);
  $("report").textContent = [
    `Train ${train.length}, validation ${val.length}. Best epoch ${out.bestEpoch}.`,
    `Validation accuracy ${(m.accuracy * 100).toFixed(1)}%, macro-F1 ${m.macroF1.toFixed(3)}`,
    "Validation also picked the epoch, so test on separate data before trusting these.",
    examples.length < 300 ? "Very small dataset: treat this as a demo only." : "",
    "", "Confusion matrix (rows: true, columns: predicted; order: " + LABELS.join(", ") + ")",
    ...m.matrix.map((r, k) => LABELS[k].padEnd(14) + r.map(n => String(n).padStart(5)).join("")),
  ].join("\n");
  $("save").hidden = false;
});

$("save").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(head)], { type: "application/json" }));
  a.download = "head.json";
  a.click();
  URL.revokeObjectURL(a.href);
};

$("head-file").onchange = async () => {
  try {
    const h = JSON.parse(await $("head-file").files[0].text());
    if (h.W?.length !== 3 || h.b?.length !== 3 || typeof h.backbone !== "string") throw 0;
    head = h;
    $("backbone").value = h.backbone;
    $("status").textContent = "Classifier head loaded.";
  } catch { $("status").textContent = "Error: that is not a head.json saved by this app."; }
};

// Learn tab: cross-entropy playground
const start = [1.2, 0.3, 0.6];
let z = [...start];
function playground() {
  const y = +$("truth").value;
  z.forEach((v, k) => { $(`z${k}`).value = v; $(`zv${k}`).textContent = v.toFixed(2); });
  bars($("probs"), softmax(z));
  $("loss").textContent = crossEntropy(z, y).toFixed(3);
  $("grad").textContent = logitGradient(z, y).map((g, k) => `${NAMES[k]} ${g >= 0 ? "+" : ""}${g.toFixed(3)}`).join(" · ");
}
[0, 1, 2].forEach(k => $(`z${k}`).oninput = e => { z[k] = +e.target.value; playground(); });
$("truth").onchange = playground;
$("step").onclick = () => { z = logitGradient(z, +$("truth").value).map((g, k) => Math.max(-4, Math.min(6, z[k] - g))); playground(); };
$("reset").onclick = () => { z = [...start]; playground(); };
playground();
