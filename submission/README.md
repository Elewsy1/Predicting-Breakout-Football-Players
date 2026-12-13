# Predicting Breakout Football Players

IDSC-GH 5010 Introduction to Data Science, Fall 2026 · Shiyan Wang, Junius, Noah Feng, Xianghe Meng

Every 1 August we rank last season's starters so that a scout who follows the top 10% finds as many
players as possible whose FIFA rating will rise by 3 or more points in the next year.
Start with `report.pdf`.

## Folder layout

```
report.pdf, report.md           group report (PDF, and its Markdown source)
slides.pptx                     presentation; the speaker notes are our script
individual_reflections/         one-page reflection per team member
01_data_cleaning.ipynb          1. cleaning and data checks
02_exploration_features.ipynb   2. exploration, correlations, new features
03_modelling.ipynb              3. model selection on 2011-2013
04_evaluation.ipynb             4. 2014 test, explanations, robustness checks
src/                            Python code used by the notebooks (one file per step, plus common.py)
data/                           output: cleaned data, feature table, cleaning audit
tables/, figures/               output: every result table and figure in the report and slides
predictions/                    output: model scores for the validation years and 2014
requirements.txt                Python packages
```

The notebooks are saved with their outputs, and all output folders are included, so nothing has to
be run to check the results.

## How to run

1. **Get the data.** Download the European Soccer Database from
   https://www.kaggle.com/datasets/hugomathien/soccer (free Kaggle account), unzip it and put
   `database.sqlite` (313 MB) in `data/`, or set the environment variable `SOCCER_DB` to its path.
   It is not included because of its size.
2. **Install the packages** (Python 3.11 or newer; we used 3.13), in a terminal in this folder:

   ```sh
   python -m venv .venv
   .venv\Scripts\activate          # Windows;  on Mac/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run the four notebooks in order**, either with "Run All" in Jupyter or with:

   ```sh
   jupyter nbconvert --to notebook --execute --inplace 01_data_cleaning.ipynb
   jupyter nbconvert --to notebook --execute --inplace 02_exploration_features.ipynb
   jupyter nbconvert --to notebook --execute --inplace 03_modelling.ipynb
   jupyter nbconvert --to notebook --execute --inplace 04_evaluation.ipynb
   ```

Each notebook reads the output of the one before. A full run takes 10–30 minutes on a laptop and
rewrites `data/`, `tables/`, `figures/` and `predictions/`. Random seeds are fixed, so the numbers
come out the same. On Windows, notebook 03 may print some joblib `KeyError` messages when it shuts
down; they are harmless.
