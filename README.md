# Fund redemption benchmark

How much money can leave a fund in the next 5 trading days?

A liquidity risk team needs a limit for this. A limit at 95 % should be broken about 1 time out of 20, also on days nobody has seen yet.
I compare simple rules and machine learning on this question, on public data, with a test that was written before the scores.

By Sitraka FORLER.

## Result

The final test ran one time, on 2024 to 2026, after the settings were frozen in a commit.

- 546 169 forecasts, 5 275 funds, 149 dates.
- At 95 %, machine learning removes 6.6 % of the loss of the best simple rule (interval 5.8 to 7.4). The protocol asked for 3 % with an interval above zero. So it passes.
- At 99 %, the gain is 3.6 % (2.2 to 4.8). It is positive, but the low end is under 3 %. I do not claim it.
- The limits are honest: 5.06 % of the periods are above the 95 % limit, and 0.97 % above the 99 % limit.

![Figure 1](results/final.png)

**Figure 1.** Loss removed against the rule to beat, final test 2024 to 2026. The bar is a 95 % interval from a bootstrap on blocks of 8 dates. "Class alone" is not drawn: its loss is more than 3 times higher.

**Table 1.** Final test, 2024 to 2026. Loss is the quantile loss times 10 000. Lower is better.

| Method | Loss at 95 % | Above the limit | Loss at 99 % | Above the limit |
|---|---:|---:|---:|---:|
| Class alone | 134.96 | 5.07 % | 49.09 | 0.69 % |
| Fund alone | 41.14 | 5.39 % | 22.24 | 1.33 % |
| Class, scaled by the fund | 40.13 | 4.99 % | 21.23 | 1.05 % |
| Mix of the two (rule to beat) | 40.29 | 4.92 % | 20.55 | 0.88 % |
| Straight line on the simple rules | 38.84 | 5.19 % | 20.53 | 1.00 % |
| Machine learning, past redemptions only | 38.62 | 5.37 % | 20.01 | 0.98 % |
| Machine learning, all the columns | 37.61 | 5.06 % | 19.81 | 0.97 % |

## What the gain is not

I looked at where the 6.6 % comes from. It is not everywhere.

- It comes mostly from fixed income funds (13.0 %) and from large funds (9.9 %). For equity funds it is 2.2 %, for small funds 2.4 %.
- If every fund has the same weight, the gain at 95 % is about zero (-0.2 %). Machine learning helps where the money is, not for the usual fund. 60 % of the funds have a lower loss.
- Without the 1 % heaviest funds, the gain is 3.6 %.
- A straight line on the simple rules already gives 3.6 %. So more than half of the gain needs no trees.
- In 2024 the machine learning limit was broken too often: 6.15 % of the periods, against 5.43 % for the simple rule.
- Looking at the class alone is very bad. A fund must be compared to its own past.

All the groups are in `results/final.json`.

## Pretrained forecasting models

After the main test I added 8 pretrained forecasting models: Chronos-3 and Chronos-2 from Amazon, Timestral from Mistral AI.
They read the past redemptions of the fund and nothing else. I did not train them on these funds. I use them as they come, with the default options. Their limit is only kept between 0 and 100 % of the assets, as for every method.
The rules were written in the protocol before their first run, and 2024 to 2026 ran one time.
Gradient boosting is the machine learning of Table 1.

- At 95 %, the 8 models are at the level of gradient boosting, which was trained on these funds. The best one, Timestral 123M, removes 7.5 % of the loss of the rule to beat (6.5 to 8.5). Gradient boosting removes 6.6 % (5.8 to 7.4). The intervals overlap, so I do not say that one is better.
- With past redemptions only, gradient boosting gets 7 summaries of them, for the fund and for its class, and removes 4.1 % (3.3 to 5.0). The pretrained models read the whole series of the fund and remove 6.1 to 7.5 %.
- At 99 %, the three Chronos-3 and the two big Timestral are level with gradient boosting (3.2 to 3.6 %, against 3.6 %). Chronos-2 and Timestral 5M are not clearly better than the simple rule.
- Without any correction, 4.5 to 5.9 % of the periods are above the 95 % limit, so their limits are close to honest. At 99 % less so: 1.0 to 1.8 % for a target of 1 %. With the correction that the other methods get, it is 4.9 to 5.1 % and 1.0 %. The loss does not change much, except for Chronos-3 small at 95 %: it goes from 6.8 % to 5.7 %.
- Bigger is not always better. Chronos-3 small is not ahead of Chronos-3 tiny (6.8 against 7.3 %, the intervals overlap) and it needed 55 hours of a free machine against 6. For Timestral the order follows the size up to 123M. Timestral 5M needed 20 minutes.
- The gain is in the same place as for gradient boosting: 12.6 to 14.3 % for fixed income funds (13.0 % for gradient boosting), 1.5 to 2.9 % for equity funds (2.2 %).

![Figure 2](results/zero_shot.png)

**Figure 2.** Pretrained models as they come, not trained here, next to the methods of the main test. Final test 2024 to 2026, 95 % intervals from a bootstrap on blocks of 8 dates.

**Table 2.** Pretrained models as they come, final test 2024 to 2026. "Removed" is the loss removed against the rule to beat. "Hours" is the time for 659 000 forecasts on a machine with 4 processors and no graphics card.

| Method | Size | Loss at 95 % | Removed | Above | Loss at 99 % | Removed | Above | Hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Timestral 123M | 123M | 37.26 | 7.5 % (6.5 to 8.5) | 5.41 % | 19.88 | 3.3 % (1.3 to 5.1) | 1.43 % | 7.6 |
| Timestral 209M | 209M | 37.32 | 7.4 % (6.3 to 8.3) | 5.13 % | 19.89 | 3.2 % (1.1 to 5.3) | 1.27 % | 12.0 |
| Chronos-3 mini | 46M | 37.33 | 7.3 % (6.3 to 8.3) | 4.76 % | 19.85 | 3.4 % (1.4 to 5.4) | 1.00 % | 13.0 |
| Chronos-3 tiny | 25M | 37.34 | 7.3 % (6.3 to 8.3) | 5.21 % | 19.81 | 3.6 % (1.5 to 5.6) | 1.22 % | 6.1 |
| Timestral 28M | 28M | 37.40 | 7.2 % (6.1 to 8.1) | 5.62 % | 20.07 | 2.3 % (0.2 to 4.3) | 1.56 % | 1.3 |
| Chronos-3 small | 156M | 37.55 | 6.8 % (5.7 to 7.8) | 4.54 % | 19.86 | 3.3 % (1.4 to 5.2) | 1.01 % | 55.2 |
| Timestral 5M | 5M | 37.56 | 6.8 % (5.7 to 7.8) | 5.88 % | 20.22 | 1.6 % (-0.6 to 3.6) | 1.79 % | 0.3 |
| Chronos-2 | 120M | 37.81 | 6.1 % (5.1 to 7.1) | 5.58 % | 20.35 | 1.0 % (-1.1 to 2.8) | 1.50 % | 5.5 |
| Gradient boosting, all the columns | | 37.61 | 6.6 % (5.8 to 7.4) | 5.06 % | 19.81 | 3.6 % (2.2 to 4.8) | 0.97 % | |
| Gradient boosting, past redemptions only | | 38.62 | 4.1 % (3.3 to 5.0) | 5.37 % | 20.01 | 2.6 % (1.8 to 3.4) | 0.98 % | |
| Mix of the two (rule to beat) | | 40.29 | 0 | 4.92 % | 20.55 | 0 | 0.88 % | |

What this does not say:

- I have no test of a pretrained model directly against gradient boosting, or between two pretrained models. Each one is compared with the simple rule.
- The models are scored on 546 168 forecasts, against 546 169 in the main test. The panel is not built exactly the same each time: from the same files, the number of forecasts made differs by 1 or 2 out of 659 000 between two machines. I have not found the line of code yet. The losses of the simple rules differ by less than 0.0001 from the main test.
- The models came out in 2025 and 2026, and the data of the CVM is public. So a model may have seen these funds, also in the test years. I did not find the CVM in the list of sources of Chronos-3, which stops on 15 January 2025. The card of Timestral gives no list. I cannot check what a model has really seen.
- The two biggest Chronos-3 need a graphics card and are not here. TimesFM 3.0 stops at 90 % and its license is non-commercial.

The lines with the correction and the gain by class of funds are in `results/zero_shot.json`. The same table, with the corrected lines, is on Hugging Face: [SitrakaForler/fund-redemption-benchmark](https://huggingface.co/spaces/SitrakaForler/fund-redemption-benchmark).

To add a model, open a pull request that adds it to `bench/zero_shot.py`. Every model runs on the same machine with the same code.

### The weeks of March 2020

I wrote this test in the protocol before the run. 20 February to 15 April 2020: 17 640 forecasts, 2 597 funds, only 7 dates. On these weeks gradient boosting did not beat the rule.

**Table 3.** Loss removed against the rule to beat, and how often the limit was broken. The interval comes from drawing the funds again, because 7 dates are too few for blocks of dates.

| Method | Loss removed at 95 % | Above, target 5 % | Loss removed at 99 % | Above, target 1 % |
|---|---:|---:|---:|---:|
| Chronos-3 mini | +4.7 % (+2.8 to +6.7) | 6.9 % | +2.2 % (-3.1 to +7.4) | 1.6 % |
| Chronos-3 tiny | +4.2 % (+2.4 to +6.0) | 7.6 % | +2.9 % (-1.5 to +7.6) | 1.7 % |
| Chronos-3 small | +3.9 % (+2.0 to +6.2) | 6.9 % | +1.1 % (-4.0 to +6.2) | 1.9 % |
| Timestral 209M | +2.7 % (+0.7 to +4.8) | 8.9 % | -2.4 % (-8.2 to +3.8) | 2.9 % |
| Timestral 28M | +1.8 % (-0.1 to +3.9) | 9.6 % | -6.0 % (-12.5 to +0.0) | 3.4 % |
| Timestral 123M | +1.7 % (-0.2 to +3.7) | 9.4 % | -4.6 % (-10.2 to +0.9) | 3.2 % |
| Chronos-2 | +1.3 % (-0.6 to +3.3) | 9.3 % | -4.0 % (-9.7 to +1.6) | 2.9 % |
| Rule to beat | 0 | 7.9 % | 0 | 1.5 % |
| Gradient boosting, all columns | -0.4 % | 8.4 % | -8.6 % | 1.5 % |
| Timestral 5M | -0.5 % (-2.1 to +1.3) | 10.6 % | -11.0 % (-16.7 to -5.9) | 4.1 % |

- Every method breaks its limit too often in these weeks. Nothing here gives a safe limit in a crisis.
- At 95 % the three Chronos-3 models still remove about 4 % of the loss. The Timestral models lose most of their lead.
- At 99 % no model is clearly better than the simple rule, and the smallest one is clearly worse.
- 7 dates is very little. And 2020 is before the end of the training data of these models, so a model may have seen these weeks. I read this table as a warning, not as a ranking.

The numbers are in `results/zero_shot_2020.json`.

## Data

Daily reports of Brazilian funds, published by the CVM (the Brazilian securities regulator) on dados.cvm.gov.br under the Open Database License. From 2018 to December 2026.

I use Brazil because I found no free daily redemptions, fund by fund, for Luxembourg or France.
So these numbers are not a calibration for a European fund. Only the comparison of methods can travel, and this has to be tested.

The table behind the scores is on Hugging Face: [SitrakaForler/fund-redemptions-5-days](https://huggingface.co/datasets/SitrakaForler/fund-redemptions-5-days), 1.3 million lines, funds numbered and not named.

This repository holds no data. `bench/data.py` downloads it and writes the size and the SHA-256 of each file in `results/manifest.json`.
No fund is named in the results.

## Method in short

- Target: redemptions of the next 5 trading days divided by the net assets of today. One forecast per fund every 5 trading days, so the periods never overlap.
- Funds kept: at least 50 investors, 10 million reais and 250 trading days of history, known on the day of the forecast.
- Simple rules: history of the fund, history of the class, class scaled by the recent redemptions of the fund, and mixes of them.
- Machine learning: gradient boosting on quantiles (LightGBM), with a correction made on past data only.
- Score: quantile loss. The uncertainty comes from a bootstrap on blocks of dates, because funds move together.
- A test checks that no method can see the future.

The full text, with every change and its date, is in [PROTOCOL.md](PROTOCOL.md). It was written before any score.

## Run it

```
pip install -r requirements.txt
python -m pytest -q
python -m bench.data data
python -m bench.run data development
pip install matplotlib
python -m bench.figure
```

The pretrained models:

```
pip install -r requirements-zero-shot.txt
python -m bench.zero_shot data amazon/chronos-3-tiny 2023-06-01 2026-12-31 0 1
python -m bench.leaderboard data
```

One model on all the days takes hours (Table 2). The weights are pinned in `bench/zero_shot.py`. The scores go to `data/zero_shot.json`.

The download is about 1 GB. The development run takes about 15 minutes on 4 cores.
`rehearsal` chooses the settings on 2020 and 2021 and scores 2022 and 2023. `final` uses the frozen settings on 2024 to 2026.

## Limits

- The CVM gives the day when the redemption is paid. With a long notice period, the manager already knows a part of it. So this is a forecast of money going out, not of the decision of the investors.
- The class of a fund is the class of today, not the one of the past. Machine learning does not see it.
- Brazil has its own rules, for example the tax days at the end of May and November.
- One country, one period, one final test.

Closest work I know: [fund-redemption-stress-test](https://github.com/abqgabrielde-maker/fund-redemption-stress-test), on the same data, by class of funds and with extreme value models. Here the forecasts are fund by fund.

## License

Code: MIT. Data: the CVM, Open Database License. If you publish a table built from it, keep the same license and name the CVM.
