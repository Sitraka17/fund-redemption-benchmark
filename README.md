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
