"""python -m bench.data <folder> : download the CVM daily reports, one Parquet file per ZIP, then a data report."""
import hashlib
import io
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import duckdb
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

BASE = "https://dados.cvm.gov.br/dados/FI"
DAILY = f"{BASE}/DOC/INF_DIARIO/DADOS"
FIRST = 2018
NUMBERS = ["VL_PATRIM_LIQ", "CAPTC_DIA", "RESG_DIA", "NR_COTST"]


def get(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise


def files():
    old = re.findall(r"inf_diario_fi_(\d{4})\.zip", get(f"{DAILY}/HIST/").decode("latin1"))
    new = re.findall(r"inf_diario_fi_(\d{6})\.zip", get(f"{DAILY}/").decode("latin1"))
    return [f"{DAILY}/HIST/inf_diario_fi_{y}.zip" for y in sorted(set(old)) if int(y) >= FIRST] + [f"{DAILY}/inf_diario_fi_{m}.zip" for m in sorted(set(new))]


def table(raw):
    t = pc.read_csv(io.BytesIO(raw), read_options=pc.ReadOptions(encoding="latin1"), parse_options=pc.ParseOptions(delimiter=";", quote_char=False),
                    convert_options=pc.ConvertOptions(column_types={"ID_SUBCLASSE": pa.string(), "CNPJ_FUNDO": pa.string(), "CNPJ_FUNDO_CLASSE": pa.string(), **{n: pa.float64() for n in NUMBERS}}))
    names = t.column_names
    fund = "CNPJ_FUNDO_CLASSE" if "CNPJ_FUNDO_CLASSE" in names else "CNPJ_FUNDO"
    sub = t["ID_SUBCLASSE"] if "ID_SUBCLASSE" in names else pa.nulls(len(t), pa.string())
    return pa.table({"fund": t[fund], "sub": sub, "day": t["DT_COMPTC"].cast(pa.date32()), "assets": t["VL_PATRIM_LIQ"], "subs": t["CAPTC_DIA"], "reds": t["RESG_DIA"], "holders": t["NR_COTST"]})


def fetch(url, folder):
    raw = get(url)
    name = url.rsplit("/", 1)[1]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        parts = [table(z.read(n)) for n in z.namelist() if n.endswith(".csv")]
    pq.write_table(pa.concat_tables(parts), folder / name.replace(".zip", ".parquet"))
    return {"file": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "rows": sum(map(len, parts))}


REPORT = {
    "rows, funds, days": "select count(*) as n_rows, count(distinct fund) as funds, count(distinct day) as days, min(day) as first_day, max(day) as last_day from d",
    "one line": "select * from d using sample 3",
    "subclass lines": "select sub is not null and sub <> '' as has_sub, count(*) as n, count(distinct fund) as funds, min(day) as first_day from d group by 1",
    "same fund, day, subclass more than once": "select count(*) as groups, sum(c) as lines from (select count(*) c from d group by fund, day, sub having c > 1)",
    "impossible values": "select count(*) filter (assets <= 0) as assets_zero_or_less, count(*) filter (reds < 0) as redemptions_below_zero, count(*) filter (reds > assets and assets > 0) as redemptions_above_assets, count(*) filter (assets is null or reds is null) as missing from d",
    "by year": """select year(day) as year, count(*) as lines, count(distinct fund) as funds, round(100 * avg((reds > 0)::int), 1) as pct_days_with_redemptions,
        round(100 * avg((holders >= 50)::int), 1) as pct_lines_50_holders, round(100 * sum(assets) filter (holders >= 50 and assets >= 1e7) / sum(assets), 1) as pct_assets_kept from d where assets > 0 group by 1 order by 1""",
}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    (folder / "daily").mkdir(parents=True, exist_ok=True)
    if not (folder / "manifest.json").exists():
        with ThreadPoolExecutor(4) as pool:
            manifest = list(pool.map(lambda u: fetch(u, folder / "daily"), files()))
        for name in ("cad_fi.csv", "registro_fundo_classe.zip"):
            (folder / name).write_bytes(get(f"{BASE}/CAD/DADOS/{name}"))
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    db = duckdb.connect()
    db.execute(f"create view d as select * from '{folder}/daily/*.parquet'")
    for title, sql in REPORT.items():
        print(f"\n## {title}\n{db.execute(sql).df().to_string(index=False)}")
    print("\n## registers")
    print((folder / "cad_fi.csv").read_bytes()[:900].decode("latin1"))
    with zipfile.ZipFile(folder / "registro_fundo_classe.zip") as z:
        for n in z.namelist():
            print(n, z.open(n).read(900).decode("latin1"))
