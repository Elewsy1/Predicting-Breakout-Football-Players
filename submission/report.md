# Predicting Breakout Football Players

Final project report · IDSC-GH 5010 Introduction to Data Science, Fall 2026

**Team:** Shiyan Wang, Junius, Noah Feng, Xianghe Meng

## 1. Problem and data

A club's scouts cannot watch every player, so they need a short list. Our question: using only what
is known on 1 August, can we pick the players whose FIFA overall rating will jump over the next year?
We call such a jump a **breakout**: the player's latest rating in the 12 months after 1 August is at
least 3 points above his latest rating in the 12 months before, after subtracting that year's median
change. The median change is 0 in every year from 2009 to 2014, so in practice it means a rise of 3
points or more.

The action: every 1 August the scouts take the top 10% of our ranking and follow those players. We
score a ranking by **Precision@10%**, the share of watched players who really break out. We do
everything twice, for all players and for young players (24 or younger on 1 August), since young
players are the usual target of scouting.

**One data point** is one player in one year, for players who started at least one league match in
the season that just ended. On 1 August 2011, for example, Mark Davies had started 9 matches, his
latest rating was 72 and his potential 78. A year later he was rated 75. The change of +3 equals the
median (0) plus 3, so the row is a breakout.

**Size.** The European Soccer Database (Mathien, 2016, Kaggle) has 25,979 matches from 11 European top
leagues (2008/09 to 2015/16), 11,060 players and 183,978 dated FIFA rating records. Line-ups come
from enetscores and ratings from sofifa.com. We get 25,502 player-years (8,903 players) with a rating
both before and after 1 August, 3,317 to 3,871 per year. Between 11% and 26% break out, depending on
the year. We drop 2015 because the ratings stop in July 2016, which leaves 21,631 rows for 2009–2014
(8,180 young). We split by time: 2009–2010 for training only, 2011–2013 for validation, and 2014
(3,629 rows) as the test year, used once.

**Useful variables.** Overall rating, EA's potential and 33 skills; age, height, weight, foot and
work rates; last season's starts, position, club points per game and rating compared with teammates;
and the league. Because the label is itself an EA rating, we also test models without potential.

## 2. Data cleaning and preparation

The cleaning code is in `src/cleaning.py` and `01_data_cleaning.ipynb`; each check and its count is
saved in `data/cleaning_audit.csv`.

**Missing values.** 836 rating records (0.5%) are completely empty, and each has a valid record for
the same player and date, so we drop them. Seven skills did not exist in older FIFA games; we fill
them with the training median inside each fold. The bigger gap is in the line-ups: 29,257 of 571,538
line-up slots have no player ID, mostly 2008/09 in five smaller leagues, and Poland has no pitch
positions until 2012/13. Dropping these clubs would remove most of 2009 in five leagues, so we keep
them and add two flags, `club_lineup_coverage` and `position_missing`.

**Duplicates.** No match or player ID is duplicated. 375 players share a name with someone else, so
we always join on IDs. In 13 matches one home player also appears in an away slot; we count him once.

**Inconsistent entries, types and units.** We read positions from the pitch coordinates (Y = 1
goalkeeper up to 10–11 attack; Y = 0 is a placeholder, set to missing). Work-rate codes like "None"
and "norm" are set to missing. Dates are parsed as dates, IDs as integers, ratings checked to lie in
0–100, and weight converted from pounds to kilograms. Belgium 2013/14 has only 12 play-off matches,
so 2014 has just 69 Belgian players.

**Unusual values.** We remove 21 isolated rating spikes, records at least 8 points away from both
neighbours while the neighbours agree (for example 53, 53, 44, 54). They are almost surely typing
errors. One 2013 row uses a later record in this check; no 2014 row does. We keep real large moves
(385 rows change by 10 or more) because they are EA's own decisions.

**What we cannot fix.** Of 28,810 player-years with a rating on 1 August, 3,308 (11.5%) have no rating
a year later and cannot be labelled. They are older (27.6 vs 26.1), rated lower (64.8 vs 70.3) and
started fewer matches (10.7 vs 16.9), so our results describe players who stay in EA's database. Also,
the two ratings are 7 to 696 days apart (median 365). We keep all rows and test dropping short gaps
in Section 5.

## 3. Exploration and features

This section uses 2009–2013 only (18,002 rows); we did not look at the 2014 labels. Code:
`src/features.py`, `src/eda.py` and `02_exploration_features.ipynb`. Everything here is a correlation
and says nothing about what causes a breakout.

The breakout rate falls from 26% in 2009 to 11% in 2013, so we always compare methods within the same
year. **Age and current rating matter most** (Figure 1). Players aged 20 or under broke out 48% of
the time, against 6% at 30–34; players rated below 60 broke out 61% of the time, against 3% for
those rated 80 or more. League rates range from 11% (England) to 32% (Poland). Known positions
are all at 17–18%; the 32% for "Unknown" is really Poland, which has no pitch positions before 2012/13.

![Figure 1](figures/02_breakout_rate_by_group.png)
*Figure 1. Breakout rate by age, current rating, league and position (2009–2013).*

**EA's potential gap is closely tied to age** (Figure 2). Age explains 41% of the variation in
potential minus overall. For all players, ranking by age alone works slightly better than ranking by
the gap (AUC 0.72 vs 0.70), and the gap with age taken out reaches only 0.58. Within an age group the
gap still helps up to about 29, but hardly after that. This is why we also try a model with no
potential.

![Figure 2](figures/03_potential_gap_vs_age.png)
*Figure 2. EA's potential gap against age (left) and breakout rate by gap within age groups (right).*

**Correlations** (`figures/04_feature_correlation_heatmap.png`). The strongest single features are
overall rating (−0.32), age (−0.30) and rating compared with teammates (−0.29). The 33 skills overlap
heavily: 24 pairs correlate above 0.8, and six principal components explain 82% of their variance.

**New features** (`figures/06_new_features_vs_breakout.png`), all built from data before 1 August:
the rating change over the last year (small positive effect); whether there was a rating a year
earlier (new players break out 40% of the time, others 15%); starts the season before and the change
in starts (more starts than before goes with more breakouts); the team's average rating and the
player's rank in it (a low rank in a weaker team goes with more breakouts); and the share of the
club's line-up slots with an ID, as a data-quality flag.

A quick check with untuned models on 2011–2013 (`figures/08_feature_group_screening.png`) gave about
43% for EA's gap alone, 44–47% for rating features without potential, no gain from adding potential,
and 52–54% once match history was added. Match history looked like the useful new information.

**Feature sets.** We compare four: EA's gap alone (1 column), ratings without potential (44), ratings
with potential (47), and ratings plus match history (58).

**Encoding and scaling.** Missing numbers get the training median, plus a flag where missing means
something (`has_prev_rating`). League and position have no order, so they are one-hot encoded; work
rate has one, so low/medium/high become 0/1/2. We standardise only for logistic regression, whose
penalty needs all coefficients on one scale. Everything is fitted inside a scikit-learn pipeline on
the training years of each fold only.

## 4. Methods, model selection and explainability

**Baselines.** Every model is compared with two rules at the same budget (top 10% each year). A
random list has an expected precision equal to the breakout rate (16.6% for all players, 28.1% for
young players, 2011–2013 average). EA's potential gap is what a scout could do with FIFA data alone,
and it is already strong: 42.7% and 54.0%. The gap is a whole number, so many players tie at the cut-
off. We break ties with a fixed scramble of the player id. Using the raw id would favour older
players (lower ids are older) and cost EA about 1.4 points.

**Models.** We use three methods from class, each on all four feature sets, with and without class
weights:

* **Logistic regression**, our explainable model: `C` = 0.01, 0.1 or 1, with the skills optionally
  replaced by 3, 5 or 10 principal components.
* **Random forest**, 300 trees: minimum leaf size 5 or 25, √p or 0.33p features per split.
* **Gradient boosting** (`HistGradientBoostingClassifier`), 300 rounds: learning rate 0.01, 0.03 or
  0.1, and 3, 7 or 31 leaves.

We kept the grids small on purpose. With 140–380 watched players a year, precision moves by 2.5–4
points by chance alone, so a finer search would mostly fit noise.

**How we choose.** Rolling validation: train on 2009–2010 and test on 2011, then 2009–2011 → 2012,
then 2009–2012 → 2013. A player can appear in several years, but his training rows always come from
earlier years, so no fold sees the future. We pick the setting with the highest mean Precision@10%
over the three years.

| Mean Precision@10%, 2011–2013 | EA gap | Ratings, no potential | Ratings + potential | Ratings + match history |
|---|---:|---:|---:|---:|
| All players | 42.7% | 52.8% | 53.0% | **57.9%** |
| Young players | 54.0% | 64.3% | 64.8% | **70.2%** |

Models with match history beat EA's ranking in all 27 model-year comparisons. Adding EA's potential
changes precision by only 0–1.4 points, while adding match history adds 3.5–7 points for every model.
The lead over EA is smaller in 2013, the year with the lowest breakout rate (all players: 22.2 points
in 2011, 5.5 in 2013).

**Chosen models.** For all players, logistic regression on ratings + match history (`C` = 0.1, no
class weights, skills reduced to 3 components). For young players, gradient boosting trained on
young players only, same features (learning rate 0.03, 3 leaves, balanced weights). The best
candidates are within about 2 points of each other, so the choice of model family is close to a tie.
The choice of features is what matters.

**Which features matter.** We shuffle one group of related columns at a time and measure the drop in
average precision over the three validation years (Figure 3). Team context comes first for both
groups, followed by overall rating and playing time. Potential, age and league matter for all
players but almost not at all for the young-player model. The 33 skills add little.

![Figure 3](figures/permutation_importance_groups.png)
*Figure 3. Permutation importance of feature groups (drop in average precision, validation years).*

**Direction of the effects.** Logistic regression coefficients per standard deviation (trained on
2009–2013; `figures/logistic_coefficients.png`), holding the other features fixed:

| A player is more likely to break out if he… | All players | Young players |
|---|---:|---:|
| started more matches | +1.02 | +0.40 |
| has a lower current rating | −0.58 | −0.37 |
| is younger | −0.51 | −0.17 |
| is rated below his teammates | −0.39 | −0.50 |
| plays for a club with more points per game | +0.48 | +0.21 |
| has a bigger potential gap | +0.44 | +0.32 |

So the model looks for young, lower-rated players who start more often than others of their age and
rating, at clubs that win points, and who are still rated below their teammates. Their rating has not
caught up with their role yet. These are associations, and correlated features should be read
together.

## 5. Validation and final evaluation

The chosen models were trained on 2009–2013 and scored on 2014 once. Intervals are 95% bootstrap
intervals from 1,000 resamples of players (not rows, since players repeat across years). Differences
to EA are paired: both lists are scored on the same resampled players.

| 2014 | List | Precision@10% | Recall@10% | Average precision |
|---|---|---:|---:|---:|
| All players (3,629; 489 breakouts; watch 362) | Our model | **46.7%** [41.2, 51.7] | 34.6% | 0.406 |
| | EA's gap | 37.3% [32.0, 42.0] | 27.6% | 0.294 |
| | Random | 13.5% | 10.0% | 0.135 |
| Young players (1,380; 332 breakouts; watch 138) | Our model | **55.1%** [47.1, 64.5] | 22.9% | 0.486 |
| | EA's gap | 46.4% [38.4, 54.3] | 19.3% | 0.349 |
| | Random | 24.1% | 10.0% | 0.241 |

Our model beats EA's list by **+9.4 points** [4.1, 14.4] for all players and **+8.7** [0.7, 18.1]
for young players. In validation the lead was larger (+15.2 and +16.2), but that average is pulled up
by 2011 and 2012. In 2013 the lead was +5.5, so 2014 fits the recent trend. The model was ahead of EA
in every year (Figure 4) and at every budget from 1% to 30% (`figures/precision_by_budget_2014.png`).

![Figure 4](figures/precision_by_year.png)
*Figure 4. Precision@10% by year: our model, EA's gap and a random list (2014 shaded = test).*

**Type I errors.** A Type I error here is a false alarm: a player on the list who does not break out.
The list size is fixed, so every extra hit is one false alarm fewer. For all players our list has 193
false alarms, EA's has 227 and a random list about 313. As a share of all players who did not break
out, that is 6.1%, 7.2% and 10.0%. For young players: 62, 74 and about 105 (5.9%, 7.1%, 10.0%).

**Does the model just copy EA's potential?** If our lead came only from potential, a model without it
should lose the lead. It does not. Paired differences in Precision@10%
(`figures/feature_set_comparison.png`):

| | All: validation | All: 2014 | Young: validation | Young: 2014 |
|---|---:|---:|---:|---:|
| Ratings without potential, minus EA's gap | +10.1 [7.0, 13.1] | +5.0 [0.3, 10.5] | +8.9 [3.0, 14.2] | +2.9 [−7.2, 13.0] |
| Adding potential | +0.2 [−1.5, 1.3] | +1.7 [−1.4, 3.0] | +0.5 [−2.8, 3.5] | 0.0 [−6.5, 5.1] |
| Adding match history | +5.0 [2.9, 7.4] | +2.8 [−1.1, 6.9] | +6.8 [2.5, 10.8] | +5.8 [−0.7, 13.8] |

Without potential, the rating features already beat EA in validation and for all players in 2014;
for young players in 2014 the interval includes 0. Adding potential changes almost nothing, probably
because age and current rating carry most of it. Match history is what adds the most in validation.

A check EA does not control: after adjusting for last season's starts, age and rating, our picks
started about as many league matches in 2014/15 as similar players (+0.1 [−1.1, +1.4]), while EA's
started a bit fewer (−1.4 [−2.6, −0.2]). This is weak evidence that we are not just copying EA's
re-rating habits.

**Sensitivity checks.** We rebuilt the label four other ways and reran the whole pipeline
(`figures/sensitivity.png`). Model minus EA in 2014:

| Label | Breakout rate 2014 | All players | Young |
|---|---:|---:|---:|
| Main analysis | 13.5% | +9.4 [4.1, 14.4] | +8.7 [0.7, 18.1] |
| Highest rating in the next year | 14.9% | +7.5 [3.0, 13.3] | +6.5 [−1.4, 16.7] |
| Drop ratings less than 180 days apart | 14.1% | +9.2 [4.2, 14.6] | +10.9 [0.8, 19.4] |
| Median + 2 instead of + 3 | 21.8% | +7.7 [3.0, 13.3] | +10.1 [2.2, 20.3] |
| Median + 4 instead of + 3 | 8.0% | +7.2 [2.5, 11.9] | +8.7 [0.7, 18.1] |

The lead stays positive in every case; only one interval (young players, highest-rating label)
includes 0.

## 6. Results and conclusions

On 1 August 2014 a scout following 362 players (10% of starters) would have found **169**
breakouts [149, 187] with our list, 135 [116, 152] with EA's gap and about 49 with a random list
(Figure 5). That is 34 more than EA for the same effort. For young players (138 watched): 76, 64 and
33.

![Figure 5](figures/headline_scouting_2014.png)
*Figure 5. The 2014 scouting test: breakouts found by each list.*

The two lists share 185 of their 362 players (`figures/watchlist_overlap_2014.png`). The 177 players
only we pick break out 42% of the time; the 177 only EA picks, 23%. So the model mostly replaces EA's
weakest picks. EA's list is very young (77% aged 21 or under) with big gaps. Ours is a little older
(65%), with more starts last season (12.4 vs 10.7) and lower current ratings (61.7 vs 64.4). It also
picks more players from Poland (59 against EA's 16), where EA raises ratings more often.

**What a scout should do.**

1. Rank players with the model rather than EA's potential gap. At a 10% budget, expect about 47% of
   the list to break out (55% for young players), against 37% (46%) for EA's list.
2. Look for young players who start more than others of their age and rating, at clubs that win
   points, and who are still rated below their teammates. Use the potential gap as one input only.
3. Use the list to decide whom to watch, not whom to sign: about half of it will not break out.
4. Retrain every summer on all finished seasons.

**Assumptions and limitations.**

* **EA ratings are subjective.** A breakout means EA raised the rating, not that the player got
  better. The model without potential and the starts check reduce this worry but do not remove it.
* **Missing follow-up.** 11.5% of player-years have no later rating and are left out, so real
  precision is probably a bit lower.
* **Data gaps.** Line-ups are missing in 2008/09 in five leagues, Poland has no positions until
  2012/13, and Belgium 2013/14 has only 12 matches. Our list leans towards Poland, and we did not
  test leaving these leagues out. Height and weight come from an undated table.
* **One test year.** Breakout rates range from 11% to 26% between years, so exact numbers will
  differ. Our model beat EA in every year we have, by 5.5–22 points.
* **Correlation, not causation.** Importance scores and coefficients show what the model uses, not
  what makes players improve.
* **Fixed budget.** We assume a scout follows 10% of players and every breakout is worth the same;
  the 1–30% budget curve shows the result does not depend on the 10% choice.

## References

* Mathien, H. (2016). *European Soccer Database*, version 10. Kaggle. https://www.kaggle.com/datasets/hugomathien/soccer (Open Database Licence; non-commercial use)
* Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
* McKinney, W. (2010). pandas. *Proc. 9th Python in Science Conf.*, 56–61. Harris, C. R. et al.
  (2020). NumPy. *Nature* 585, 357–362. Virtanen, P. et al. (2020). SciPy 1.0. *Nature Methods* 17,
  261–272. Hunter, J. D. (2007). Matplotlib. *CiSE* 9(3), 90–95. Waskom, M. (2021). seaborn. *JOSS*
  6(60), 3021.
* Code: our own, in `src/` and the four notebooks; `README.md` explains how to get the data and run it.

## Use of AI tools

We used an AI assistant (Claude) to help write and debug code and to tidy the wording of this report.
The question, the breakout label, the time split, the 10% budget and the choice of models were our
own decisions. We checked the results ourselves and can explain every step.
