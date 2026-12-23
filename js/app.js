import { NAMES, softmax, crossEntropy, logitGradient } from "./math.js";

const $ = id => document.getElementById(id);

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
