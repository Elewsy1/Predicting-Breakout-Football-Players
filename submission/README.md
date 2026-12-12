# Predicting Breakout Football Players

Final project report and code. Team: Shiyan Wang, Junius, Noah Feng, Xianghe Meng · IDSC-GH 5010 Introduction to Data Science, Fall 2026

Every 1 August we rank the football players who started a league match in the season that just
ended. A scout who can only follow 10% of them should find as many "breakouts" as possible: players
whose FIFA overall rating rises by at least the year's median change plus 3 points in the next year.
We compare our models with EA's own potential-minus-overall ranking and with a random list.

**Result:** on the 2014 test year our list of 362 players found 169 breakouts, against 135 for EA's
ranking and about 49 for a random list.

## Files

```
report.pdf                      the group report (all six parts), ready to read
report.md                       the same report as Markdown (source of the PDF)
slides.pptx                     presentation slides (23 slides, talking points in the speaker notes)
individual_reflections/         one-page reflection from each team member (PDF)
01_data_cleaning.ipynb          cleaning and the checks we ran
02_exploration_features.ipynb   plots, correlations, new features
03_modelling.ipynb              choosing the model on 2011-2013
04_evaluation.ipynb             final test on 2014, explanations, robustness checks
src/                            the code the notebooks call
  common.py                     paths, splits and the Precision@10% metric
  cleaning.py                   step 1: cleaning
  features.py, eda.py           step 2: features and exploration
  modelling.py                  step 3: model selection
  evaluation.py                 step 4: final test and explanations
data/                           cleaned data, feature table and data checks (outputs)
tables/ figures/                result tables and figures (outputs)
predictions/                    validation and 2014 test scores (outputs)
requirements.txt                Python packages
```

All outputs and the executed notebooks are included, so you can read every result (and the report)
without running anything. Running the notebooks rebuilds the same files. The database itself is
not included because of its size; see below.

## Getting the data

The data is the European Soccer Database by Hugo Mathien on Kaggle:
https://www.kaggle.com/datasets/hugomathien/soccer (a free Kaggle account is needed).

1. Download the dataset from that page and unzip it. You get one file, `database.sqlite` (313 MB).
2. Put `database.sqlite` in the `data/` folder of this project, so the path is
   `data/database.sqlite`.
3. Or keep it anywhere and set the environment variable `SOCCER_DB` to its full path before you
   start Jupyter:
   * Windows (PowerShell): `$env:SOCCER_DB = "C:\Users\you\Downloads\database.sqlite"`
   * Mac / Linux (Terminal): `export SOCCER_DB=/path/to/database.sqlite`

The code only reads the database; it never changes it.

## Running the code

We used Python 3.13 with pandas 3.0 and scikit-learn 1.9; any Python from 3.11 should work. Open a
terminal in this folder and create a virtual environment:

Windows (PowerShell; if activation is blocked, first run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Mac / Linux (Terminal):

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then, in the same terminal (with the virtual environment still active), run the four notebooks in
order (the same commands work on Windows and Mac):

```sh
jupyter nbconvert --to notebook --execute --inplace 01_data_cleaning.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_exploration_features.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_modelling.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_evaluation.ipynb
```

You can also open them with `jupyter notebook` and use "Run All" in each one, in this order. Each
notebook reads the outputs of the one before, and the run rewrites everything in `data/`, `tables/`,
`figures/` and `predictions/`. The whole run takes about 10–30 minutes on a laptop, depending on the
machine (notebook 03 about 2–12 minutes, notebook 04 about 7–20). All random steps use a fixed seed, so the numbers come out the same
every time.

On Windows, running notebook 03 with `nbconvert` may print a few joblib `KeyError` tracebacks in the
terminal while it shuts down its worker processes. They are harmless: the notebook itself finishes
without errors and its outputs are complete.

## Sources

Mathien, H. (2016). *European Soccer Database*, version 10. Kaggle.
https://www.kaggle.com/datasets/hugomathien/soccer. The code uses pandas, NumPy, SciPy, scikit-learn,
matplotlib and seaborn; full references are at the end of `report.md`.
