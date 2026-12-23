import { AutoTokenizer, AutoModel, AutoModelForSequenceClassification, env }
  from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";

env.allowLocalModels = false;
const cache = {};

async function load(kind, id) {
  const key = `${kind}:${id}`;
  cache[key] ??= (async () => {
    const progress_callback = p => {
      if (p.status === "progress" && p.file.endsWith(".onnx"))
        postMessage({ type: "progress", text: `Downloading model: ${Math.round(p.progress)}%` });
    };
    const Model = kind === "classifier" ? AutoModelForSequenceClassification : AutoModel;
    const tokenizer = await AutoTokenizer.from_pretrained(id);
    const model = await Model.from_pretrained(id, { dtype: "q8", device: "wasm", progress_callback });
    return { tokenizer, model };
  })().catch(e => { delete cache[key]; throw e; });
  return cache[key];
}

// Mean-pooled, L2-normalised sentence vector (the pooling E5 models are trained with).
async function embed({ tokenizer, model }, text) {
  const inputs = await tokenizer("query: " + text, { truncation: true, max_length: 512 });
  const out = await model(inputs);
  const h = out.last_hidden_state ?? out.token_embeddings;
  if (!h) throw new Error("This model does not return hidden states. Use a feature-extraction export.");
  const [, len, dim] = h.dims;
  const v = new Array(dim).fill(0);
  for (let t = 0; t < len; t++)
    for (let j = 0; j < dim; j++) v[j] += h.data[t * dim + j] / len;
  const norm = Math.hypot(...v) || 1;
  return v.map(x => x / norm);
}

onmessage = async ({ data: { id, type, model, text, texts } }) => {
  try {
    let result;
    if (type === "embed") {
      const m = await load("backbone", model);
      result = [];
      for (let i = 0; i < texts.length; i++) {
        postMessage({ type: "progress", text: `Encoding text ${i + 1} of ${texts.length}` });
        result.push(await embed(m, texts[i]));
      }
    } else {
      const { tokenizer, model: net } = await load("classifier", model);
      const inputs = await tokenizer(text, { truncation: true, max_length: 512 });
      const { logits } = await net(inputs);
      const id2label = net.config.id2label ?? {};
      result = { logits: Array.from(logits.data), labels: Object.keys(id2label).map(k => id2label[k]) };
    }
    postMessage({ id, result });
  } catch (e) {
    postMessage({ id, error: String(e.message || e) });
  }
};
