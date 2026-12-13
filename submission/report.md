# Predicting Breakout Football Players

Final project report · IDSC-GH 5010 Introduction to Data Science, Fall 2026

**Team:** Shiyan Wang, Junius, Noah Feng, Xianghe Meng

## 1. Problem and data

### The question

A club's scouts cannot watch every player, so they need a short list. We ask: using what is known
on 1 August, can we pick the players whose FIFA overall rating will jump over the next year? We call
such a jump a **breakout**. A player breaks out if his latest rating in the 12 months after 1 August
is at least 3 points higher than his latest rating in the 12 months before, after taking away the
median change of all players that year. The median change is 0 in every year from 2009 to 2014, so in
practice a breakout means a rise of 3 points or more.

The action is simple. Every 1 August the scouts take the top 10% of our ranking and follow those
players. We judge a ranking by **Precision@10%**: the share of the watched players who really break
out. We run everything twice, for all players and for young players (24 or younger on 1 August),
because young players are the usual target of scouting.

### One data point

One row is one player in one year, for players who started at least one league match in the season
that just ended. For example, on 1 August 2011 Mark Davies had started 9 matches. His latest rating
was 72 and his potential was 78. His latest rating in the next 12 months was 75. The change of +3
equals the median (0) plus 3, so this row is a breakout. Everything except the later rating is known
on 1 August (height and weight come from an undated table; see Section 3).

### How much data

The European Soccer Database has 25,979 matches from 11 European top leagues (2008/09 to 2015/16),
11,060 players and 183,978 dated FIFA rating records. From 29,149 player-years of starters
(2009–2015) we get 25,502 rows for 8,903 players who have a rating both before and after 1 August.
That is 3,317 to 3,871 rows per year, and between 11% and 26% of them break out depending on the
year. 9,687 rows (4,724 players) are young players. Because 2015 is dropped (see below), the
models use 21,631 rows from 2009–2014 (8,180 of them young players).

We split by time. 2009–2010 are only used for training, 2011–2013 for validation, and 2014 (3,629
rows) is the final test, used once. We drop 2015 because the ratings stop on 7 July 2016, before
its follow-up year ends.

### Useful variables

* From the rating on 1 August: overall rating, EA's potential, the gap between them, and 33 skills.
* From the player: age, height, weight, preferred foot, work rates.
* From last season's line-ups: number of starts, share of the club's matches started, position,
  the club's points per game, and how his rating compares with his teammates.
* The league.

Because our label is an EA rating, we also test models that do not use EA's potential at all.

### Source

Mathien, H. (2016). *European Soccer Database*, version 10. Kaggle.
https://www.kaggle.com/datasets/hugomathien/soccer. The matches and line-ups come from
football-data.mx-api.enetscores.com and the ratings from sofifa.com (EA Sports FIFA). The database
is under the Open Database Licence and the author asks for non-commercial use only. We use it for
coursework.

## 2. Data cleaning and preparation

All cleaning is in `src/cleaning.py` and is shown in `01_data_cleaning.ipynb`. Every check and its
count is saved in `data/cleaning_audit.csv`.

**Missing values.** 836 rating records (0.5%) are completely empty. Each one sits next to a valid
record for the same player and date, so we drop them. Seven skills (such as volleys and curve) did
not exist in older FIFA games, so they are missing for 199 of our 2009 rows. We leave them missing and
fill them with the median inside each training fold. The bigger problem is the line-ups: 29,257 of
571,538 line-up slots have no player ID. All 1,516 completely missing team line-ups are from 2008/09
in Belgium, the Netherlands, Poland, Portugal and Switzerland. Poland also has no pitch positions
from 2008/09 to 2012/13, so 801 of the 808 rows without a position are Polish. We keep the rows from
clubs with missing line-ups, because dropping them would remove most of 2009 in five leagues. Instead we add
`club_lineup_coverage` (the share of the club's line-up slots that have an ID) and `position_missing`.

**Duplicates.** There are no duplicate matches and no duplicate player IDs. 375 players share their
name with another player (163 names), but never the birthday as well, so we always join on IDs. In 13 matches a home player is
also listed in an away slot (usually the goalkeeper copied into slot 11); we count him once, for the
home team.

**Inconsistent entries.** We read positions from the pitch coordinates in the line-ups. Looking at
the formations, Y = 1 is the goalkeeper, 3 is the back line, 5–9 are midfield lines and 10–11 are
strikers. Y = 0 only appears with X = 0 and is a placeholder, so we treat it as missing. The work-rate
fields contain odd codes such as "None", "norm" and "_0"; we set those to missing. Belgium 2013/14
only has 12 play-off matches between 4 clubs, so the 2014 test year has only 69 Belgian players
instead of 238–298 in the other years. We flag this with `league_match_coverage`.

**Types and units.** Dates are read as dates, IDs as integers, and all ratings are checked to be
numbers between 0 and 100. Height is in centimetres (157–208) and weight in pounds (117–243); we
convert weight to kilograms. Age is in completed years on 1 August.

**Unusual values.** Goals range from 0 to 10 and BMI from 17.6 to 30.9, which are normal, so we do
not remove any players. We do remove 21 rating records that are isolated spikes: at least 8 points
away from both neighbouring records while the neighbours agree (for example 53, 53, 44, 54). These
are almost certainly data-entry errors. A spike is judged against the records on both sides, so for a record just before
1 August the neighbour after it is a later record. Only one row uses a later record in this way (in
2013, a validation year): it changes that row's current rating and its label. No 2014 row is affected. We keep 1,071 records where potential is
below overall and 385 rows where the rating changed by 10 or more points, because those are EA's own
decisions, not errors.

**Building the rows.** For each 1 August we take the latest rating in the 12 months before and the
latest rating in the 12 months after. Two problems remain, and we report both as limitations:

* **Missing follow-up.** Of the 28,810 player-years with a rating on 1 August (2009–2015 together),
  3,308 (11.5%) have no rating in the following year, so we cannot label them. Per year this is
  9–13%. These players are older (27.6 vs 26.1), rated lower (64.8 vs 70.3), started fewer matches
  (10.7 vs 16.9) and come more often from small leagues (19–23% dropped in Portugal, Switzerland,
  Scotland, Belgium and Poland, 3% in England). So our results are about players who stay in EA's
  database.
* **Uneven time gaps.** The two ratings are between 7 and 696 days apart (median 365). Rows with a
  gap under 180 days break out only 5% of the time, against 18% for the rest. We keep these rows in
  the main analysis and save the gap as `horizon_days` for a sensitivity check. It uses the future rating date,
  so it is never a feature.

## 3. Exploration and features

This part only uses 2009–2013 (18,002 rows). We did not look at the 2014 labels. The code is in
`src/features.py` and `src/eda.py`, and everything is shown in `02_exploration_features.ipynb`. All of
these are correlations; they help rank players but do not show what causes a breakout.

**The outcome.** Most ratings barely move. The breakout rate falls from 26% in 2009 to 11% in 2013,
and young players break out about 1.7 times as often as all players together (Figure 1). Because the rate changes so much, we
always compare methods within the same year.

![Figure 1](figures/01_change_distribution_and_rate_by_year.png)
*Figure 1. Rating changes and the breakout rate by year, 2009–2013.*

**Age and current rating matter most** (Figure 2). Players aged 20 or younger broke out 48% of the
time, against 13% at 25–29 and 6% at 30–34. Players rated below 60 broke out 61% of the time,
against 3% for players rated 80 or more. Leagues range from 11% (England) to 32% (Poland). Known
positions are all around 17–18%; the 32% for "Unknown" is really Poland.

![Figure 2](figures/02_breakout_rate_by_group.png)
*Figure 2. Breakout rate by age, current rating, league and position.*

**EA's potential gap is closely tied to age** (Figure 3). Age explains 41% of the variation in potential minus
overall (25% for young players). For all players, ranking by age alone (youngest first) works slightly better than ranking by the gap
(AUC 0.72 vs 0.70; for young players the two are about equal, 0.64 each), and the gap with age taken out only reaches 0.58. Within an age group the gap
still ranks players clearly up to age 29 (rank correlation 0.14–0.20), but hardly for older
players (0.02–0.05). This is why we test a model without potential.

![Figure 3](figures/03_potential_gap_vs_age.png)
*Figure 3. EA's potential gap against age (left) and the breakout rate by gap within age groups (right).*

**Correlations** (Figure 4). The features most related to breakouts are overall rating (−0.32), age
(−0.30), rating compared with teammates (−0.29), rank within the team (−0.28) and the potential gap
(+0.28). Some features carry the same information: starts and start share (0.98), rating vs teammates
and team rank (0.97), overall and potential (0.82).

![Figure 4](figures/04_feature_correlation_heatmap.png)
*Figure 4. Spearman correlations between features and with breakout.*

**The 33 skills overlap a lot** (`figures/05_skill_correlation_clustermap.png` and
`figures/07_skill_pca.png`). 24 pairs of skills have a correlation above 0.8. Six principal
components explain 82% of their variation.

**New features** (Figure 5). All of them only use data from before 1 August, except height and
weight, which come from the undated Player table.

![Figure 5](figures/06_new_features_vs_breakout.png)
*Figure 5. Breakout rate for the new features.*

| Feature | Meaning | What we found |
|---|---|---|
| `rating_change_prev_year` | rating now minus the rating a year earlier | small positive effect |
| `has_prev_rating` | is there a rating a year earlier | new players: 40% break out vs 15% |
| `rating_change_in_window` | change within the last 12 months | small positive effect |
| `potential_change_prev_year` | the same for potential | weak |
| `prev_starts`, `starts_change` | starts the season before (0 if he did not start in our 11 leagues), and the change | more starts than before → more breakouts |
| `team_mean_rating`, `team_rating_rank_pct` | team's average rating, player's rank in it | low rank in his own team, and a weaker team → more breakouts |
| height, weight, foot, work rates | player table and EA tags | no effect on their own |
| `club_lineup_coverage` | share of the club's line-up slots with an ID | data quality |

We built two more features, the number of rating updates in the last year and the days since the
last update, but dropped them. EA switched from about two updates a year to many more (a median of 4 in 2013 and 5 in 2014),
so these columns mostly tell you the year, not anything about the player.

**A quick check of the groups** (Figure 6). With two simple, untuned models on 2011–2013, EA's gap
alone gives about 43% Precision@10% (54% for young players). Rating features without potential give
44–47%. Adding potential does not help: it changes this by 0 to −2.3 points (±1.4 for young
players). Adding match history brings it to 52–54% (65% for young players). So match history looks like the useful new information. Removing
rating history or body/foot/work rate moves the result by about 2 points or less. We kept
`club_lineup_coverage` and dropped `league_match_coverage`, which is close to 1 for almost every row
(only 716 of 25,502 rows are below 0.95).

![Figure 6](figures/08_feature_group_screening.png)
*Figure 6. Quick check of the feature groups (untuned models, 2011–2013). Labels use the code names:
`ea_gap_only` = EA's gap, `rating_no_potential` = ratings without potential, `rating_only` = ratings
with potential, `combined` = ratings + match history, `gap_plus_age` = EA's gap plus age; "−" and "+"
remove or add one group.*

**Feature sets.** We compare four sets: EA's gap alone (1 column), ratings without potential (44),
ratings with potential (47), and ratings plus match history (58).

**Encoding and scaling.** Missing numbers are filled with the median, and where missing means
something we add a flag (`has_prev_rating`). A second flag, `has_prev_season`, is 0 only for 2009 rows,
because the data have no earlier season, so in practice it marks the year 2009. Numbers are standardised for logistic
regression only, because its penalty treats all coefficients the same and needs them on one scale;
trees only use the order of values, so they do not need it. League and position have no order, so
they are one-hot encoded, with "Unknown" for a missing position and unseen levels ignored. Work rate
has a natural order, so low/medium/high become 0/1/2. The logistic regression may replace the
skills with a few principal components. All of this is fitted on the training years only, inside
each fold (it is part of the scikit-learn pipeline).

## 4. Methods, model selection and explainability

### Baselines

We compare every model with two simple rules at the same budget (top 10% of each year):

* **Random list.** Its expected precision is just the breakout rate: 16.6% for all players and
  28.1% for young players on average over 2011–2013.
* **EA's potential gap.** This is what a scout could do with the FIFA data alone, and it is already
  strong: 42.7% for all players and 54.0% for young players. The gap is a whole number, so many
  players tie at the 10% cut-off. We break ties with a fixed scramble of the player id that is
  unrelated to age. Breaking them by the raw id would put older players first (lower ids are older
  players) and make EA's all-player validation score about 1.4 points lower.

### Models

We use three models from class, each on the four feature sets:

* **Logistic regression** is our simple, explainable model. We try `C` = 0.01, 0.1 and 1, and
  optionally replace the 33 skills with 3, 5 or 10 principal components.
* **Random forest** with 300 trees. We try a minimum leaf size of 5 or 25 and √p or 0.33p features
  per split.
* **Gradient boosting** (`HistGradientBoostingClassifier`) with 300 rounds. We try learning rates of
  0.01, 0.03 and 0.1 and 3, 7 or 31 leaves.

Each model is tried with and without class weights, because only 11–26% of all players (21–42% of young players) break out. A
few settings are fixed instead of tuned: 300 trees for the forest and 300 boosting rounds (more
trees only make the result more stable), and for boosting a minimum leaf size of 40 and a small L2
penalty of 1.0, so that each leaf rests on enough players to avoid fitting noise. We keep the grids
small on purpose. With 140–380 watched players per year, precision moves by 2.5–4
points just by chance, so a finer search would mostly fit noise. Class weights changed the precision of the best
settings by about one point or less, which makes sense because our metric only depends on the order of players.

### How we choose

We use rolling validation: train on 2009–2010 and test on 2011, train on 2009–2011 and test on
2012, train on 2009–2012 and test on 2013. A year's labels are only known a year later, so no fold
uses future information. The same player can appear in several years, but his training rows are
always from earlier years. We pick the setting with the highest mean Precision@10% over the three
years (Figure 7). For young players we also compared training on everyone with training on young players only,
and we tried training on the last two years only. Training on two years only lost about 1 point, so we use all earlier
years.

![Figure 7](figures/validation_precision_by_year.png)
*Figure 7. Rolling validation: Precision@10% by year and feature set.*

Mean Precision@10% over 2011–2013 (best model for each feature set; the EA gap column is EA's own
ranking):

| | EA gap | Ratings, no potential | Ratings + potential | Ratings + match history |
|---|---:|---:|---:|---:|
| All players | 42.7% | 52.8% | 53.0% | **57.9%** |
| Young players | 54.0% | 64.3% | 64.8% | **70.2%** |

* Models on ratings + match history beat EA's ranking in every validation year (27 of 27
  model-year comparisons). Models on the rating features (with or without potential) each beat it in 24 of 27; in the other three
  (young players in 2013) they tie or trail by at most 1.4 points.
* Adding EA's potential changes precision by only 0–1.4 points.
* Adding match history adds 3.5–7 points for every model and both groups.
* The gap to EA shrinks in 2013, when the breakout rate is lowest (for all players: 22.2 points in 2011, 5.5 in 2013).

**Chosen models.** For all players: logistic regression on ratings + match history (`C` = 0.1, no
class weights, skills reduced to 3 principal components). For young players: gradient boosting
trained on young players only, on the same features (learning rate 0.03, 3 leaves, balanced
weights). The top candidates are within about 2 points of each other, so the choice of model
family is close to a tie. The choice of features is the clear result.

### Which features matter

![Figure 8](figures/permutation_importance_groups.png)
*Figure 8. Permutation importance of feature groups (drop in average precision).*

**Permutation importance** (Figure 8). We shuffle one group of related columns at a time and measure how much
average precision drops, averaged over the three validation years. Measured as the drop in
Precision@10% instead, team context costs 17 points and overall rating 10 (all players).

| Feature group | All players | Young players |
|---|---:|---:|
| Team context (rating vs teammates, team rating, rank in team, points per game) | 0.164 | 0.183 |
| Overall rating | 0.096 | 0.068 |
| Playing time (starts, start share, change in starts) | 0.093 | 0.074 |
| EA potential (potential, gap, change) | 0.079 | 0.003 |
| Age | 0.069 | 0.010 |
| League | 0.056 | 0.002 |
| 33 skills | 0.015 | 0.015 |

Body, EA tags, position, rating history and line-up coverage each add less than 0.01.

**Direction of the effects** (`figures/logistic_coefficients.png`). These are logistic regression coefficients per standard deviation,
trained on 2009–2013 (for young players we use the best logistic regression as a stand-in for the
boosting model). Holding the other features fixed, a player is more likely to break out if he:

| | All players | Young players |
|---|---:|---:|
| started more matches | +1.02 | +0.40 |
| has a lower current rating | −0.58 | −0.37 |
| is younger | −0.51 | −0.17 |
| is rated below his teammates | −0.39 | −0.50 |
| plays in a weaker team (lower team rating) | −0.35 | −0.02 (interval includes 0) |
| plays for a club with more points per game | +0.48 | +0.21 |
| has a bigger potential gap (read with rating and potential) | +0.44 | +0.32 |

In short, the model looks for young, lower-rated players who get more starts than players of the same age and rating,
at clubs that win many points (for all players: more than their squad rating suggests), and who are still rated below the
players around them, so their rating has not caught up with their role yet. (They are not
necessarily regular starters: on the 2014 list the median player started 9 matches.) The skills enter as
three principal components and all have small coefficients. These are associations, not causes, and
correlated features should be read together.

## 5. Validation and final evaluation

The chosen models were trained on 2009–2013 and scored on 2014 once. All intervals are 95% intervals
from 1,000 bootstrap samples of players (not rows, because players repeat across years). Figure 9
shows every year. The
difference to EA is paired: both lists are scored on the same resampled players.

![Figure 9](figures/precision_by_year.png)
*Figure 9. Precision@10% by year: our model, EA's gap and a random list (2014 shaded = test).*

| 2014 | List | Precision@10% | Recall@10% | Average precision |
|---|---|---:|---:|---:|
| All players (3,629; 489 breakouts; watch 362) | Our model | **46.7%** [41.2, 51.7] | 34.6% | 0.406 |
| | EA's gap | 37.3% [32.0, 42.0] | 27.6% | 0.294 |
| | Random | 13.5% | 10.0% | 0.135 |
| Young players (1,380; 332 breakouts; watch 138) | Our model | **55.1%** [47.1, 64.5] | 22.9% | 0.486 |
| | EA's gap | 46.4% [38.4, 54.3] | 19.3% | 0.349 |
| | Random | 24.1% | 10.0% | 0.241 |

Our model beats EA's list by **+9.4 points** [4.1, 14.4] for all players and **+8.7 points**
[0.7, 18.1] for young players. On validation the gap was bigger (+15.2 and +16.2 points). The 2014
gap is smaller mainly because the validation mean is pulled up by 2011 and 2012 (+22.2 and +17.9
points for all players). In 2013 the gap was already only +5.5, so 2014 (+9.4) is in line with the
latest validation year. We also chose the models on the validation years, so those scores are a
bit optimistic, and 2014 is only one season. The model beat EA in every year and at every budget from 1% to 30%,
so 10% is not a lucky choice (`figures/precision_by_budget_2014.png`).

**Type I errors.** Here a Type I error is a false alarm: a player on the list who does not break out.
Because the list size is fixed, every extra hit is one false alarm fewer. For all players our list
has 193 false alarms, against 227 for EA's list and about 313 for a random list. As a share of all
players who did not break out (the false positive rate), that is 6.1%, 7.2% and 10.0%. For young
players the numbers are 62, 74 and about 105 (5.9%, 7.1% and 10.0%).

### Does the model just copy EA's potential?

EA's potential is EA's own guess about growth, and our label is also an EA rating. If our advantage
came only from potential, removing it should remove the advantage. Paired differences in
Precision@10% for the chosen model (Figure 10):

![Figure 10](figures/feature_set_comparison.png)
*Figure 10. Precision@10% by feature set, validation and 2014, with 95% intervals.*

| | All: validation | All: 2014 | Young: validation | Young: 2014 |
|---|---:|---:|---:|---:|
| Ratings without potential, minus EA's gap | +10.1 [7.0, 13.1] | +5.0 [0.3, 10.5] | +8.9 [3.0, 14.2] | +2.9 [−7.2, 13.0] |
| Adding potential | +0.2 [−1.5, 1.3] | +1.7 [−1.4, 3.0] | +0.5 [−2.8, 3.5] | 0.0 [−6.5, 5.1] |
| Adding match history | +5.0 [2.9, 7.4] | +2.8 [−1.1, 6.9] | +6.8 [2.5, 10.8] | +5.8 [−0.7, 13.8] |

Without potential, the rating features alone (overall rating, skills, rating history, age, body, foot,
work rates and league) already beat EA's list in validation and for all players in 2014; for young players in 2014
the interval includes 0. Adding
potential changes almost nothing, probably because age and current rating already carry much of its
information. Match history (starts, points per game, and how the player's rating compares with his teammates')
adds what EA's own potential misses in validation (in 2014 the precision intervals include 0).

As a check that does not use EA at all, we counted league starts in 2014/15 (players who left these leagues count as 0). After adjusting for last
season's starts, age and rating, the players on our list started about as many matches as similar
players (+0.1 [−1.1, +1.4]; young +1.1 [−0.9, +3.2]), while EA's picks started a bit fewer (−1.4
[−2.6, −0.2]; young −0.5 [−2.5, +1.4]). This is weak evidence. It suggests the model is not just
following EA's own re-rating habits, but it does not show that our players really got better on the pitch.

### Sensitivity checks

We rebuilt the labels in other ways and reran the chosen models through all folds and the 2014 test
(Figure 11).

![Figure 11](figures/sensitivity.png)
*Figure 11. Model minus EA's gap under other breakout definitions.*

| Label | Breakout rate 2014 | Model minus EA, all players | Model minus EA, young |
|---|---:|---:|---:|
| Main analysis | 13.5% | +9.4 [4.1, 14.4] | +8.7 [0.7, 18.1] |
| Highest rating in the next year instead of the last | 14.9% | +7.5 [3.0, 13.3] | +6.5 [−1.4, 16.7] |
| Drop rows with ratings less than 180 days apart | 14.1% | +9.2 [4.2, 14.6] | +10.9 [0.8, 19.4] |
| Median + 2 instead of + 3 | 21.8% | +7.7 [3.0, 13.3] | +10.1 [2.2, 20.3] |
| Median + 4 instead of + 3 | 8.0% | +7.2 [2.5, 11.9] | +8.7 [0.7, 18.1] |

The model beats EA in every case. Only one interval includes 0 (young players with the highest-rating
label). So the model's lead stays positive under all four other definitions we tried.

## 6. Results and conclusions

### What the scouting list would have found

![Figure 12](figures/headline_scouting_2014.png)
*Figure 12. The 2014 scouting test: breakouts found by each list.*

On 1 August 2014 a scout follows 362 players (10% of all starters; Figure 12):

| List | Breakouts found |
|---|---|
| Our model | **169** [149, 187] |
| EA's potential gap | 135 [116, 152] |
| Random list | about 49 (95% of random lists find 37–61) |

That is 34 more breakouts than EA's list for the same effort, and about 3.5 times a random list. For
young players (138 watched) the numbers are 76, 64 and 33.

The two lists share 185 of their 362 players (`figures/watchlist_overlap_2014.png`), and half of those shared players break out. The 177
players only our model picks break out 42% of the time, while the 177 only EA picks break out 23% of
the time. So our model mainly replaces EA's weakest picks. EA's list is very young (77% aged 21 or
under) with big potential gaps. Ours is a little older (65% aged 21 or under), with smaller gaps,
more starts last season (12.4 vs 10.7) and lower current ratings (61.7 vs 64.4). It also leans
towards leagues where EA raises ratings more often; for example it picks 59 players from Poland, of
whom 23 break out, while EA's list has 16.

### What a scout should do

1. Rank players with the model instead of EA's potential gap. At the same 10% budget, expect about
   47% of the list to break out (55% for young players), against 37% (46%) for EA's list.
2. Look for young players who get more starts than others of the same age and rating, at clubs that
   win many points, and who are still rated below their teammates. Treat the potential gap as one input, not the main one (for young
   players it adds almost nothing).
3. Use the list to decide whom to watch, not whom to sign. About half of the players on it will not
   break out.
4. Retrain the model every summer on all finished seasons.

### Assumptions and limitations

* **EA ratings are subjective.** A breakout means EA raised the rating; it does not prove the player
  improved. The model without potential and the starts check make this less of a concern, but do not
  remove it. Part of the model's edge comes from predicting how EA re-rates players.
* **Missing follow-up.** 11.5% of player-years have no rating a year later and are left out. A real
  list would include some of them, so real precision is probably a bit lower.
* **Uneven time gaps** between the two ratings. Dropping short gaps does not change the result.
* **Small data issues.** Height and weight come from an undated table, so they may have been
  recorded after some cohort years (they add almost nothing to precision). The spike cleaning
  looks at the next record for one 2013 row, as explained in Section 2.
* **Missing line-ups and positions.** Line-ups are missing in 2008/09 in five leagues, Poland has no
  pitch positions until 2012/13, and Belgium's 2013/14 season has only 12 matches (69 players in
  2014). This makes the starts and team features weaker there. Our list also leans towards Poland, and we did not test
  leaving these leagues out.
* **One test year.** 2014 is a single season and the breakout rate changes from 11% to 26% between
  years, so the exact precision will differ in other seasons. Our model beat EA in every year, by 5.5–22 points.
* **Correlation, not causation.** The importance scores and coefficients show what the model uses,
  not what makes players improve.
* **The budget is fixed.** We assume a scout can follow 10% of players and that every breakout is
  worth the same. The 1–30% budget curve shows the ranking is not tuned to 10%.

## References

* Mathien, H. (2016). *European Soccer Database*, version 10. Kaggle. https://www.kaggle.com/datasets/hugomathien/soccer
* Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
* McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proc. 9th Python in
  Science Conference*, 56–61 (pandas).
* Harris, C. R. et al. (2020). Array programming with NumPy. *Nature* 585, 357–362.
* Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python.
  *Nature Methods* 17, 261–272.
* Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*
  9(3), 90–95; Waskom, M. (2021). seaborn: statistical data visualization. *JOSS* 6(60), 3021.
* Code: written for this project and included in this folder (`src/` and the four notebooks); see
  `README.md` for how to get the data and run it.

## Use of AI tools

We used an AI assistant (Claude) to help us write and debug our code and to improve the wording of
this report. The research question, the breakout label, the time split, the 10% budget and the
choice of models were our own decisions. We checked the results ourselves and can explain every step.
