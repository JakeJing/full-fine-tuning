import test from "node:test";
import assert from "node:assert/strict";
import { softmax, crossEntropy, logitGradient, readExamples, splitByGroup, trainHead, metrics } from "../js/math.js";

test("softmax and cross-entropy match the worked example", () => {
  assert.ok(Math.abs(softmax([1.2, 0.3, 0.6]).reduce((a, b) => a + b) - 1) < 1e-9);
  assert.equal(crossEntropy([1.2, 0.3, 0.6], 2).toFixed(2), "1.27");
});

test("gradient matches finite differences", () => {
  const z = [1.2, 0.3, 0.6], h = 1e-5;
  logitGradient(z, 2).forEach((g, k) => {
    const up = z.map((v, i) => v + (i === k ? h : 0)), down = z.map((v, i) => v - (i === k ? h : 0));
    assert.ok(Math.abs(g - (crossEntropy(up, 2) - crossEntropy(down, 2)) / (2 * h)) < 1e-6);
  });
});

test("CSV quoting and group-safe split", () => {
  const rows = ["text,label,group_id"];
  for (let g = 0; g < 10; g++)
    for (const l of ["human", "ai_generated", "ai_refined"]) rows.push(`"a, ""b""\nc",${l},g${g}`);
  const examples = readExamples(rows.join("\r\n"));
  assert.equal(examples[0].text, 'a, "b"\nc');
  const { train, val } = splitByGroup(examples);
  assert.ok(val.length && !val.some(v => train.some(t => t.group === v.group)));
});

test("head training learns a separable problem", () => {
  const X = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], y = [0, 1, 2];
  const { history } = trainHead(X, y, X, y);
  assert.ok(history.at(-1).train < 0.1);
  assert.equal(metrics(y, y).macroF1, 1);
});
