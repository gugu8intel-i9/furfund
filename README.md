# FurFund: sponsors for the pets who wait longest

![FurFund](furfund-cover.png)

FurFund turns a rescue pet's details into a sponsorship page and flags pets likely to wait 100+ days, so shelters can promote them first.

> **Status:** `site/model.json` is a practice model trained on random data. Its scores are meaningless until it is replaced with one trained on the real data. Payments are simulated.

## Layout
| Path | What it is |
|---|---|
| `site/` | Static website; the model runs in the browser |
| `train.py` | Training, validation and export |
| `furfund_notebook.ipynb` | Kaggle notebook built from `train.py` by `make_notebook.py` |
| `WRITEUP.md` | Hackathon write-up draft |

## Run the site
```
cd site && python3 -m http.server
```
Open http://localhost:8000

## Train the real model
1. Create a Kaggle notebook and add the PetFinder.my Adoption Prediction data (accept its rules).
2. Import `furfund_notebook.ipynb` and Run All. Check that it does not warn about practice data.
3. Download `model.json` and replace `site/model.json`.

No competition data is stored in this repo.

## Limitations
The data records adoption speed, not donations. Profile suggestions are associations, not proven causes.

## License
Code: MIT. Written documentation: CC BY 4.0.
