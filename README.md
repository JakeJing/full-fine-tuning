# Text origin lab

Three-class text detection (**human-written**, **AI-generated**, **AI-refined**) with XLM-R
and cross-entropy. A static web app that runs on GitHub Pages, plus a Python fine-tuning script.

**No trained detector and no dataset are included.** Until you train on your own labelled
data, the app cannot classify anything. The Learn tab works immediately.

## Deploy to GitHub Pages
Create a repository on GitHub, then push this project to its `main` branch. The included
GitHub Actions workflow deploys the static site whenever `main` is updated. In the repository,
open **Settings → Pages** and set the build and deployment source to **GitHub Actions**.
The published URL is `https://YOUR_NAME.github.io/YOUR_REPO/`.

For example, to publish as `JakeJing/full-fine-tuning`:
```bash
git remote add origin https://github.com/JakeJing/full-fine-tuning.git
git add .
git commit -m "Prepare static site deployment"
git push -u origin main
```

## Run locally
```bash
python -m http.server 8000     # then open http://localhost:8000
```
Opening `index.html` directly from disk will not work.

## Use the app
**Route 1, in the browser.** In *Train*, load a CSV (see `data/template.csv`), press
*Train head*, then classify in *Detect*. Download `head.json` to reuse it later.
This trains only a linear head on a frozen encoder. Aim for hundreds of examples per class
or more. Encoding runs on your CPU, so large files are slow.

**Route 2, full fine-tuning.**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt
python training/train.py --data data/my_data.csv
python training/export_onnx.py
```
Upload the contents of `outputs/web/` to a public Hugging Face model repository, then pick
*My fine-tuned model* in *Detect* and enter its ID. The model is too large for a normal
GitHub file (100 MB limit).

## Data format
CSV with `text,label,group_id`. Labels: `human`, `ai_generated`, `ai_refined`.
`group_id` (optional) ties together versions of the same source.

## How it works
See [docs/how-it-works.md](docs/how-it-works.md) for fine-tuning, softmax, cross-entropy
and gradients, with a worked example.

## Files
| Path | Purpose |
|---|---|
| `index.html`, `style.css`, `js/` | web app |
| `training/` | fine-tune and export |
| `docs/` | explanation |
| `data/template.csv` | data format (placeholder rows only) |
| `tests/` | `npm test` |

## Privacy and limits
Text is processed in your browser. The page downloads the Transformers.js library from
jsDelivr and model files from Hugging Face. A model ID you enter must be public.
Scores are not proof of authorship.

## License
MIT for this code. Models and data have their own terms.
