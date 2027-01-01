# Protocol

Written on 26 December 2026, before any score was computed.

## Question

How much money can the investors of a fund take out during the next 5 trading days?
Which method gives an honest 95 % and 99 % limit on days it has never seen?
And is it better to look at one fund alone, or to learn from similar funds together?

## Data

Daily reports of Brazilian funds, published by the CVM under the Open Database License, from 2018.
I use Brazil because I found no free daily redemptions, fund by fund, for Luxembourg or France.
So the numbers are not a calibration for a European fund. Only the comparison of methods can travel, and this has to be tested.

## What is forecast

Redemptions of the next 5 trading days divided by the net assets of today.
One forecast per fund every 5 trading days, so the periods never overlap.

## Funds kept

Known on the day of the forecast only: at least 50 investors, at least 10 million reais, at least 250 trading days of history.
Every fund removed and every impossible value is counted in the data report. No fund is named in the results.

## Periods

- 2018 to 2019: first history.
- 2020 to 2023: development. I can look at it and choose the settings.
- 2024 to 2026: final test. Computed once, after the settings are frozen in a commit.

## Methods

1. History of the fund alone.
2. History of all the funds of the same class.
3. History of the class, scaled by the recent redemptions of the fund. This is the rule to beat.
4. Machine learning: gradient boosting on quantiles, with a correction made on past data only.

## Scores

- Quantile loss, the main score, at 95 % first and 99 % second.
- Share of periods above the limit: it must be near 5 % and 1 %, also in March 2020.
- Funds move together, so the uncertainty comes from a bootstrap on blocks of dates, not on funds.

## When I stop

- Data: more than 20 % of the net assets must be dropped to get believable numbers.
- Machine learning: it must reduce the 95 % loss by at least 3 % against the best simple method, with an interval that excludes zero. If not, I write that the simple rule is enough.

## Known limits

- The report gives the day when the redemption is booked. In a fund with a long notice period, the manager already knows part of it.
- Closest work: github.com/abqgabrielde-maker/fund-redemption-stress-test, on the same data, by class of funds and with extreme value models. This project compares forecasts fund by fund.

## Changes

- 26 December 2026, after the first development scores and before the final test: I added mixes of the simple methods, with the same correction as machine learning. Without them the comparison was too easy for machine learning. I also added tables by group of funds, and one machine learning model that sees only the past redemptions.
- 27 December 2026, after two reviews of the code and still before the final test:
  - A limit can never be above 100 % of the assets. Before, the simple rules could do it, and this helped machine learning.
  - A fund that closes during the 5 days is now kept, with the money really taken out. Before, it disappeared.
  - If a fund has subclasses, only the subclasses are added, not the total line.
  - New simple rules: groups by how often the fund has no redemption, faster scales, money already gone from the assets but not yet paid, and a straight line on the simple forecasts. Settings are chosen for each level.
  - Machine learning does not see the class of the fund any more, because the register gives the class of today.
  - Rehearsal: settings chosen on 2020 and 2021 only, scored on 2022 and 2023.
  - One main test: 95 % loss, one machine learning model against one simple rule, both named before. Success is a gain of at least 3 % and an interval by blocks of 8 dates that stays above zero. All the rest is description.
  - The rule of 20 % of the net assets is about lines dropped because they are wrong, not about funds outside the question.
  - The CVM describes the redemptions as paid on the day. A part can be known by the manager before. So this is a forecast of money going out, not of the decision of the investors.
- 27 December 2026, frozen before the final test. Main test: at 95 %, "Machine learning, big" against "Mix, 30% fund alone" on 2024 to 2026. The settings are in `FROZEN` in `bench/run.py`. On 2020 to 2023 the gain was 4.5 % (3.6 to 5.4). In the rehearsal on 2022 and 2023 it was 3.8 % (3.2 to 4.4). The final test runs once.
- 27 December 2026, final test. It ran one time, on commit 7265a09. At 95 % the gain is 6.6 % (5.8 to 7.4), so the main test passes. At 99 % it is 3.6 % (2.2 to 4.8), which I only describe. The numbers are in `results/final.json`. Nothing was changed in the methods after this run.
- 31 December 2026, after the final test, written before the first run: a second table with pretrained forecasting models, used as they are.
  - Models: Chronos-3 (tiny, mini, small), Chronos-2, Timestral (5M, 28M, 123M, 209M). They give a 95 % and a 99 % limit themselves. They run on a free machine without a graphics card, so the two biggest Chronos-3 are not in the table. TimesFM 3.0 stops at 90 % and its licence is non commercial, so it is not in the table either.
  - Each model reads the past redemptions of the fund, all of them, and nothing else. Default options. No setting is chosen on the data.
  - Two lines for each model: the limit as it comes, and the limit with the same correction as the other methods (the last 26 forecast days before each year).
  - Same forecasts, same score and same base as the main test: "Mix, 30% fund alone". The code is tried on a few days of 2021 first. Then 2024 to 2026 runs once.
  - This is description. The main test and its result do not change.
- 31 December 2026, the pretrained models ran one time on 2024 to 2026, on commit 4cc6649. No forecast and no score was changed after the run. After it I only moved the loop of `bench/zero_shot.py` into a function, to test that a model never sees the future, and I pinned the weights that were used. At 95 % they remove 6.1 to 7.5 % of the loss of the base as they come, and 5.7 to 7.4 % with the correction, against 6.6 % for machine learning. The numbers are in `results/zero_shot.json`. They are scored on 546 168 forecasts, against 546 169 in the main test: the panel is not built exactly the same each time, by 1 or 2 forecasts.
- 1 January 2027, written before the run: the pretrained models on the weeks of March 2020.
  - Dates: 20 February to 15 April 2020, the group that is already in the development tables. On these weeks machine learning did not beat the base (gain of -0.4 % at 95 % and -8.6 % at 99 %, in `results/development.json`).
  - Same 8 models, same weights, same options, same base. Only the limit as it comes: the correction needs 26 forecast days that are not computed here.
  - It runs once. The numbers go to `results/zero_shot_2020.json`.
  - This is description, on 9 dates or so. 2020 is before the end of the training data of these models, so a model may have seen these weeks. The 2024 to 2026 tables do not change.
- 1 January 2027, the pretrained models ran one time on the weeks of March 2020, on commit 40e6635. 17 640 forecasts on 7 dates, the same as in the development table. At 95 % the three Chronos-3 models remove 3.9 to 4.7 % of the loss of the base, the others -0.5 to 2.7 %. At 99 % none is clearly better than the base. All of them break the limit too often. With 7 dates the interval by blocks of 8 dates says nothing, so I give the interval by funds. The numbers are in `results/zero_shot_2020.json`.
