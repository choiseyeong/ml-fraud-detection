import pandas as pd
from common import PROCESSED_DIR, load_split

df = pd.read_parquet(PROCESSED_DIR / "transfer_raw.parquet", columns=["이상거래여부", "이상거래유형"])
for s in ["official", "customer", "time", "customer_time"]:
    d = df.loc[load_split("transfer", s, "dev")]
    f = d[d["이상거래여부"] == 1]
    print(f"{s:14s} 이상거래 {len(f):5,}건", f["이상거래유형"].value_counts(normalize=True).round(3).sort_index().to_dict())