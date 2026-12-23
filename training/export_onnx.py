"""Export the fine-tuned model to the folder layout Transformers.js expects."""
import argparse, os
import torch
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/model")
    ap.add_argument("--out", default="outputs/web")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, attn_implementation="eager").eval()
    os.makedirs(f"{a.out}/onnx", exist_ok=True)
    tok.save_pretrained(a.out)
    model.config.save_pretrained(a.out)

    enc = tok(["example text", "another, somewhat longer example text"], padding=True, return_tensors="pt")
    full, small = f"{a.out}/onnx/model.onnx", f"{a.out}/onnx/model_quantized.onnx"
    torch.onnx.export(
        Logits(model), (enc["input_ids"], enc["attention_mask"]), full,
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17, dynamo=False)
    quantize_dynamic(full, small, weight_type=QuantType.QInt8)
    print(f"Done. Upload the contents of {a.out} to a public Hugging Face model repo.")


if __name__ == "__main__":
    main()
