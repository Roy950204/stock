"""歷史新聞情緒:GDELT 免費資料(全球多語新聞的每日平均語氣)。"""
import time
from functools import lru_cache

import pandas as pd
import requests

THEMES = {
    "台灣": "Taiwan", "半導體": "semiconductor", "AI": '"artificial intelligence"',
    "聯準會": '"Federal Reserve"', "貿易管制": '("export controls" OR tariffs)',
}


def one(query):
    for attempt in range(3):
        time.sleep(6 * (attempt + 1))  # GDELT 限制約 5 秒一次
        try:
            r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", timeout=40, params={
                "query": query, "mode": "timelinetone", "format": "json", "timespan": "60months"})
            r.raise_for_status()
            x = pd.DataFrame(r.json()["timeline"][0]["data"])
            s = pd.Series(x["value"].astype(float).values,
                          index=pd.to_datetime(pd.to_datetime(x["date"]).dt.date))
            return s.groupby(level=0).mean()
        except Exception as err:
            last = err
    raise last


@lru_cache(maxsize=None)
def features():
    cols = {}
    for name, query in THEMES.items():
        try:
            s = one(query)
        except Exception as err:
            print(f"[新聞歷史] {name} 取不到: {err}")
            continue
        cols[f"新聞_{name}偏離"] = s - s.rolling(60, min_periods=20).mean()
        cols[f"新聞_{name}5日變化"] = s.rolling(5).mean().diff(5)
    return pd.DataFrame(cols)
