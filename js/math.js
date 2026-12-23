export const LABELS = ["human", "ai_generated", "ai_refined"];
export const NAMES = ["Human-written", "AI-generated", "AI-refined"];

export function softmax(z) {
  const m = Math.max(...z);
  const e = z.map(v => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}

export const crossEntropy = (z, y) => -Math.log(Math.max(softmax(z)[y], 1e-12));

export const logitGradient = (z, y) => softmax(z).map((p, k) => p - (k === y ? 1 : 0));

export function parseCSV(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  text = text.replace(/^\uFEFF/, "");
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"' && field === "") quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field); rows.push(row); row = []; field = "";
    } else field += c;
  }
  if (quoted) throw new Error("The CSV has an unclosed quote.");
  if (field !== "" || row.length) { row.push(field); rows.push(row); }
  return rows.filter(r => r.some(v => v.trim() !== ""));
}

export function readExamples(csv) {
  const [header, ...rows] = parseCSV(csv);
  const cols = (header || []).map(h => h.trim().toLowerCase());
  const t = cols.indexOf("text"), l = cols.indexOf("label"), g = cols.indexOf("group_id");
  if (t < 0 || l < 0) throw new Error("The CSV needs a header row with 'text' and 'label' columns.");
  return rows.map((r, i) => {
    const y = LABELS.indexOf((r[l] || "").trim().toLowerCase());
    if (y < 0) throw new Error(`Row ${i + 2}: label must be one of ${LABELS.join(", ")}.`);
    if (!(r[t] || "").trim()) throw new Error(`Row ${i + 2}: text is empty.`);
    return { text: r[t].trim(), y, group: (g >= 0 && r[g]?.trim()) || `row-${i}` };
  });
}

function seeded(seed) {
  return () => (seed = (seed * 48271) % 2147483647) / 2147483647;
}

// Keeps every version of one source (same group_id) on the same side of the split.
export function splitByGroup(examples, fraction = 0.2, seed = 42) {
  const rand = seeded(seed);
  const groups = [...new Set(examples.map(e => e.group))];
  for (let i = groups.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [groups[i], groups[j]] = [groups[j], groups[i]];
  }
  const held = new Set(groups.slice(0, Math.max(1, Math.round(groups.length * fraction))));
  const train = examples.filter(e => !held.has(e.group));
  const val = examples.filter(e => held.has(e.group));
  for (let k = 0; k < 3; k++)
    if (!train.some(e => e.y === k))
      throw new Error(`No '${LABELS[k]}' examples left for training. Add more examples of each class.`);
  return { train, val };
}

export const headLogits = (head, x) =>
  head.W.map((w, k) => w.reduce((s, v, i) => s + v * x[i], head.b[k]));

export function meanLoss(head, X, y) {
  return X.reduce((s, x, i) => s + crossEntropy(headLogits(head, x), y[i]), 0) / X.length;
}

// Full-batch Adam on a linear softmax head. The encoder stays frozen.
export function trainHead(X, y, valX, valY, { epochs = 200, lr = 0.05, decay = 0.001 } = {}) {
  const d = X[0].length, n = 3 * (d + 1);
  const p = new Float64Array(n), m = new Float64Array(n), v = new Float64Array(n);
  const unpack = () => ({
    W: [0, 1, 2].map(k => Array.from(p.subarray(k * (d + 1), k * (d + 1) + d))),
    b: [0, 1, 2].map(k => p[k * (d + 1) + d]),
  });
  const history = [];
  let best = null;
  for (let t = 1; t <= epochs; t++) {
    const head = unpack(), grad = new Float64Array(n);
    X.forEach((x, i) => {
      logitGradient(headLogits(head, x), y[i]).forEach((g, k) => {
        const o = k * (d + 1);
        for (let j = 0; j < d; j++) grad[o + j] += (g * x[j]) / X.length;
        grad[o + d] += g / X.length;
      });
    });
    for (let j = 0; j < n; j++) {
      const g = grad[j] + (j % (d + 1) === d ? 0 : decay * p[j]);
      m[j] = 0.9 * m[j] + 0.1 * g;
      v[j] = 0.999 * v[j] + 0.001 * g * g;
      p[j] -= (lr * (m[j] / (1 - 0.9 ** t))) / (Math.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8);
    }
    const now = unpack();
    const point = { epoch: t, train: meanLoss(now, X, y), val: meanLoss(now, valX, valY) };
    history.push(point);
    if (!best || point.val < best.val) best = { ...point, head: now };
  }
  return { head: best.head, bestEpoch: best.epoch, history };
}

export function metrics(truth, pred) {
  const matrix = [0, 1, 2].map(() => [0, 0, 0]);
  truth.forEach((t, i) => matrix[t][pred[i]]++);
  const f1 = [0, 1, 2].map(k => {
    const tp = matrix[k][k];
    const total = matrix[k].reduce((a, b) => a + b, 0) + matrix.reduce((a, r) => a + r[k], 0);
    return total ? (2 * tp) / total : 0;
  });
  return {
    matrix,
    accuracy: truth.filter((t, i) => t === pred[i]).length / truth.length,
    macroF1: f1.reduce((a, b) => a + b) / 3,
  };
}
