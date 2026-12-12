# Results dashboard (LightningChart JS)

Interactive charts of Team 6's results: experiments, rotation test, per-class F1, confusion matrix and class distribution.

## Run

1. LightningChart JS needs a license key. Get a free community license at <https://lightningchart.com/community-license/>.
2. Copy `license.local.example.js` to `license.local.js` and paste the key. `license.local.js` is git-ignored – never push it.
3. Serve the folder and open it in a browser (needs internet for the LightningChart library from jsDelivr):

```bash
cd dashboard && python3 -m http.server 8765
```

Then open <http://127.0.0.1:8765/>.

## Update the data

After new `preds/<name>_holdout.csv` files are pushed, regenerate `data.js` from the repo root:

```bash
.venv/bin/python dashboard/export_data.py
```

Model names and labels are listed at the top of `export_data.py`.
