"""把波動模型接到網頁:先驗收,通過才顯示。"""
from functools import lru_cache

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import compare as c


@lru_cache(maxsize=None)
def run():
    data = c.dataset()
    cols = [x for x in data.columns if not x.startswith("_")]
    known = data[data["_波動"].notna()]
    make = c.MODELS["邏輯迴歸"]
    _, final = c.walk(known, cols, "_波動", make)
    y = final["_波動"]
    stats = {"acc": float(((final.p > .5) == y).mean()), "naive": float((final["_naive"] == y).mean()),
             "base": float(max(y.mean(), 1 - y.mean())), "low": float(c.interval(final, "_波動")[0])}
    stats["ok"] = stats["low"] > .52 and stats["acc"] > max(stats["naive"], stats["base"])
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), make())
    model.fit(known[cols], known["_波動"])
    latest = data.groupby("_code").tail(1)
    probs = dict(zip(latest["_code"], model.predict_proba(latest[cols])[:, 1]))
    return stats, probs


def line(code):
    try:
        stats, probs = run()
    except Exception as err:
        print(f"[波動] 失敗: {err}")
        return ""
    if not stats["ok"] or code not in probs:
        return ""
    p = probs[code]
    tip = ("偏大:部位減半、停損放寬或不做" if p > .6 else "偏小:當沖空間有限" if p < .4 else "一般")
    return f"<p><b>下一交易日大波動機率 {p:.0%}</b>　<span class='sub'>{tip}(不代表漲跌方向)</span></p>"


def report():
    try:
        s = run()[0]
    except Exception as err:
        return f"<div class='card'><p>波動模型無法使用: {err}</p></div>"
    verdict = "通過驗收,個股頁面會顯示大波動機率。" if s["ok"] else "未通過驗收,個股頁面不顯示。"
    return (f"<div class='card'><b>波動模型驗收(最後 {c.FINAL_DAYS} 天)</b>"
            f"<p>命中 {s['acc']:.1%}｜照今天猜明天 {s['naive']:.1%}｜猜多數 {s['base']:.1%}</p><p>{verdict}</p></div>")
