# Fine-tuning with cross-entropy, step by step

## What fine-tuning is
XLM-R (XLM-RoBERTa) is a Transformer encoder pretrained on text in 100 languages by
predicting masked words. It knows a lot about language but nothing about your classes.
Supervised fine-tuning adds a small classification head and continues training on
labelled examples.

## Forward pass
```mermaid
flowchart TD
  A[Text] --> B[SentencePiece tokens] --> C[XLM-R encoder] --> D[Pooled vector, 768]
  D --> E[Classification head] --> F[3 logits] --> G[Softmax] --> H[Cross-entropy loss]
  Y[True label] --> H
  H -. gradients .-> E
  E -. gradients .-> C
```

## Softmax
The head outputs three raw scores (logits) z. Softmax makes them probabilities:

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

## Cross-entropy
With one true class y, the loss is the negative log of its probability:

$$L = -\log p_y$$

| p(true class) | loss |
|---|---|
| 0.99 | 0.01 |
| 0.50 | 0.69 |
| 0.33 | 1.10 (uniform guess) |
| 0.05 | 3.00 |

Confident mistakes cost far more than hesitant ones.

## Gradient
$$\frac{\partial L}{\partial z_k} = p_k - \mathbb{1}[k = y]$$

Example: logits (1.2, 0.3, 0.6), true class AI-refined.
Probabilities are (0.511, 0.208, 0.281), loss is 1.27, gradient is (+0.511, +0.208, -0.719).
Gradient descent therefore raises the AI-refined logit and lowers the other two.
Backpropagation carries this signal into the weights, and AdamW updates them.

## Two ways to train in this repository
| | Browser (Train tab) | `training/train.py` |
|---|---|---|
| Encoder | `multilingual-e5-base` (XLM-R based), frozen | `xlm-roberta-base`, updated |
| Trained | new linear head | encoder and head |
| Pooling | mean of token vectors | first token `<s>` |
| Name | linear probing | full fine-tuning |
| Needs | a modern browser | Python, ideally a GPU |

Both use cross-entropy. Only the second is full fine-tuning.

## Evaluation and pitfalls
- Report macro-F1 and a confusion matrix, on data that played no part in training or selection.
- Give all versions of one source the same `group_id`, so they stay in one split.
- Balance topic, length, language and formatting across classes to avoid shortcuts.
- Test on generators, domains and languages absent from training.
- Only the first 512 tokens are read.
- Detectors make false accusations. Never use a score as proof of authorship.
