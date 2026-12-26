"""From the daily reports to one line per fund and per forecast day (every 5 trading days)."""
import re
import zipfile

import duckdb
import numpy as np
import pandas as pd

STEP = 5
CLASSES = ["Fixed income", "Multimarket", "Equity", "Currency", "Other"]

SQL = """
create table cal as select day, row_number() over (order by day) - 1 as n
    from (select day from d group by day having count(*) > {lines} and dayofweek(day) between 1 and 5);
-- the same line sent twice: keep the biggest
create table u as select *, sub is not null and sub <> '' as has_sub from d
    where fund in (select fund from d group by fund having max(assets) >= 1e6)
    qualify row_number() over (partition by fund, day, sub order by assets desc, reds desc) = 1;
-- a fund with subclasses: add the subclasses and ignore the line of the total, if there is one
create table f as
    select fund, n, sum(assets) as assets, sum(subs) as subs, sum(reds) as reds, sum(holders) as holders, arg_max(price, assets) as price
    from (select * from u qualify has_sub or not bool_or(has_sub) over (partition by fund, day)) join cal using (day)
    where fund in (select fund from u group by fund, day having sum(holders) >= 50 and sum(assets) >= 1e7)
    group by fund, n;
create table p as select * from (
    select fund, n, assets, holders,
        sum(reds) over (w range between 1 following and 5 following) as next_reds,
        count(*) over (w range between 1 following and 5 following) as next_days,
        min(assets) over (w range between 1 following and 5 following) as next_low,
        sum(subs) over (w range between 4 preceding and current row) / nullif(assets, 0) as subs_5,
        sum(subs) over (w range between 19 preceding and current row) / nullif(assets, 0) as subs_20,
        reds / nullif(assets, 0) as reds_1,
        price / nullif(first_value(price) over (w range between 5 preceding and 5 preceding), 0) - 1 as return_5,
        price / nullif(first_value(price) over (w range between 60 preceding and 60 preceding), 0) - 1 as return_60,
        assets / nullif(first_value(assets) over (w range between 20 preceding and 20 preceding), 0) - 1 as growth_20,
        -- money that left the assets in 5 days but is not yet in the redemptions paid
        greatest(0, first_value(assets) over (w range between 5 preceding and 5 preceding) * price / nullif(first_value(price) over (w range between 5 preceding and 5 preceding), 0)
            + sum(subs - reds) over (w range between 4 preceding and current row) - assets) / nullif(assets, 0) as pending,
        count(*) filter (assets > 0) over (w range between unbounded preceding and current row) as age
    from f window w as (partition by fund order by n))
    where n % 5 = 0 and assets > 0;
"""
STRUCTURE = """select count(*) as fund_days_with_total_and_subclasses, count(distinct fund) as funds, round(median(total / parts), 3) as total_over_subclasses
    from (select fund, day, sum(assets) filter (not has_sub) as total, sum(assets) filter (has_sub) as parts from u group by fund, day having bool_or(has_sub) and not bool_and(has_sub)) where parts > 0"""
FEATURES = ["subs_5", "subs_20", "reds_1", "return_5", "return_60", "growth_20", "pending"]


def fund_class(folder):
    """Class of each fund, from the two public registers. It is the class of today, not the one of the past."""
    old = pd.read_csv(f"{folder}/cad_fi.csv", sep=";", encoding="latin1", dtype=str, quoting=3, usecols=["CNPJ_FUNDO", "CLASSE"]).dropna()
    with zipfile.ZipFile(f"{folder}/registro_fundo_classe.zip") as z:
        new = pd.read_csv(z.open("registro_classe.csv"), sep=";", encoding="latin1", dtype=str, quoting=3, usecols=["CNPJ_Classe", "Classificacao"]).dropna()
    both = pd.concat([old.set_axis(["fund", "name"], axis=1), new.set_axis(["fund", "name"], axis=1)])
    both["fund"] = both["fund"].str.replace(r"\D", "", regex=True).str.zfill(14)
    names = both.drop_duplicates("fund", keep="last").set_index("fund")["name"].str.lower()
    rules = [("renda fixa|curto prazo|referenciado", 0), ("multimercado", 1), ("aç|acoes", 2), ("cambial", 3)]
    out = pd.Series(4, index=names.index)
    for words, k in reversed(rules):
        out[names.str.contains(words)] = k
    return out


def build(folder, lines=1000):
    db = duckdb.connect()
    db.execute(f"create view d as select * from '{folder}/daily/*.parquet'")
    for statement in SQL.format(lines=lines).split(";"):
        if statement.strip():
            db.execute(statement)
    p = db.execute("select * from p order by fund, n").df()
    days = db.execute("select n, day from cal where n % 5 = 0 order by n").df()
    last = db.execute("select max(n) from cal").fetchone()[0]
    funds, row = np.unique(p["fund"], return_inverse=True)
    col = (p["n"] // STEP).to_numpy()
    shape = (len(funds), len(days))

    def grid(values):
        m = np.full(shape, np.nan, dtype="float32")
        m[row, col] = values
        return m

    closed = p["next_low"] <= 0
    complete = (p["next_days"] == STEP) | closed
    raw = (p["next_reds"] / p["assets"]).where(complete)
    keep = (p["holders"] >= 50) & (p["assets"] >= 1e7) & (p["age"] >= 250)
    inside = p["n"] + STEP <= last
    register = fund_class(folder).reindex([re.sub(r"\D", "", f).zfill(14) for f in funds])
    klass = register.fillna(4).astype(int).to_numpy()
    used = np.unique(row[keep & complete])
    counts = {"forecasts possible": int((keep & inside).sum()), "closed during the 5 days, kept": int((keep & closed & inside).sum()),
              "dropped, reports missing in the 5 days": int((keep & ~complete & inside).sum()), "redemptions above the assets, set to 100 %": int((keep & (raw > 1)).sum()),
              "funds": len(used), "funds not in the registers": int(register.isna().to_numpy()[used].sum()), "funds by class": {c: int(n) for c, n in zip(CLASSES, np.bincount(klass[used], minlength=5))},
              "structure": db.execute(STRUCTURE).df().iloc[0].to_dict()}
    x = {c: grid(p[c].replace([np.inf, -np.inf], np.nan)) for c in FEATURES}
    x["log_assets"], x["log_holders"], x["age"] = grid(np.log(p["assets"])), grid(np.log1p(p["holders"])), grid(p["age"])
    return {"y": grid(raw.clip(0, 1)), "keep": grid(keep.astype(float)) == 1, "missing": grid((keep & ~complete & inside).astype(float)) == 1, "x": x, "klass": klass,
            "days": pd.DatetimeIndex(days["day"]), "counts": counts}
