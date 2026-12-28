"""下一交易日逐時走勢:加權相似日模型(僅用歷史上實際發生過的走勢)。"""
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
import pandas as pd

import stock_pro as sp

TIMES = ["09:00", "10:00", "11:00", "12:00", "13:00", "13:30"]
US = {"費半": "^SOX", "台積ADR": "TSM", "VIX": "^VIX"}


def features(code):
    d = sp.indicators(sp.load_price(code))
    now = datetime.now(timezone(timedelta(hours=8)))
    if d.index[-1].date() == now.date() and (now.hour, now.minute) < (13, 45):
        d = d.iloc[:-1]  # 盤中未收盤的資料不用
    f = pd.DataFrame({
        "當日漲跌": d.Close.pct_change(), "5日漲跌": d.Close.pct_change(5),
        "月線乖離": d.Close / d.MA20 - 1, "RSI": d.RSI, "量比": d.VR,
        "波動": d.ATR / d.Close, "布林位置": d.PCT_B,
    })
    f.index = pd.to_datetime(f.index.date)
    for name, symbol in US.items():  # 同一日期的美股在台股下次開盤前收盤
        c = sp.history(symbol).Close.dropna()
        r = c.pct_change()
        r.index = pd.to_datetime(r.index.date)
        if r.index[-1] >= f.index[-1]:  # 今晚美股還沒收盤就不用,避免錯位
            f[name] = r.reindex(f.index, method="ffill")
    return f


@lru_cache(maxsize=None)
def hourly(code):
    """每天的逐時路徑(相對前一日收盤)與盤中高低(相對開盤)。"""
    for suffix in (".TW", ".TWO"):
        h = sp.yf.Ticker(code + suffix).history(period="730d", interval="60m")
        if len(h) > 100:
            break
    else:
        raise RuntimeError("沒有小時線資料")
    rows, prev = {}, None
    for day, g in h.groupby(h.index.date):
        if len(g) >= 5 and prev:
            g = g.iloc[:5]
            open_ = g.Open.iloc[0]
            path = np.array([open_, *g.Close]) / prev - 1
            if np.abs(path).max() < .105:  # 濾掉分割等異常值
                rows[pd.Timestamp(day)] = (path, g.High.max() / open_ - 1, g.Low.min() / open_ - 1)
        prev = g.Close.iloc[-1]
    return rows


def neighbors(f, next_ret, train, today, k):
    """以訓練期相關性決定權重,找出最像 today 的 k 天。"""
    x, y = f.loc[train], next_ret.loc[train]
    w = x.corrwith(y).abs().fillna(0) + .02
    mean, std = x.mean(), x.std().replace(0, 1)
    dist = ((((x - mean) / std - (f.loc[today] - mean) / std) ** 2) * w).sum(axis=1) ** .5
    near = dist.nsmallest(k)
    age = pd.Series((today - near.index).days, index=near.index)
    return near.index, 1 / (near + .2) * 0.5 ** (age / 365), w / w.sum()  # 越近期權重越高


def predict(code, move_pct):
    f = features(code).dropna()
    paths = hourly(code)
    days = list(f.index)
    # 每個特徵日對應「下一個交易日」的走勢
    nxt = {a: paths[b] for a, b in zip(days, days[1:]) if b in paths}
    train = pd.DatetimeIndex(list(nxt))
    if len(train) < 80:
        raise RuntimeError(f"歷史樣本只有 {len(train)} 天,不足以推估")
    ret = pd.Series({d: nxt[d][0][-1] for d in train})
    k = max(20, min(60, len(train) // 5))
    idx, weight, importance = neighbors(f, ret, train, days[-1], k)
    band = max(float(ret.std()) * .35, .003)
    scenes = []
    for name, mask in (("上漲", ret[idx] > band), ("盤整", ret[idx].abs() <= band), ("下跌", ret[idx] < -band)):
        members = idx[mask.values]
        if len(members):
            path = np.median(np.array([nxt[d][0] for d in members]), axis=0)
            scenes.append({"name": name, "prob": float(weight[members].sum() / weight.sum()),
                           "path": path, "n": len(members)})
    hit_long = sum(weight[d] for d in idx if nxt[d][1] >= move_pct) / weight.sum()
    hit_short = sum(weight[d] for d in idx if nxt[d][2] <= -move_pct) / weight.sum()

    # 滾動回測:每一天只用它之前的資料
    hit = total = ups = 0
    for i in range(max(60, len(train) - 100), len(train)):
        past, day = train[:i], train[i]
        j, wt, _ = neighbors(f, ret, past, day, min(k, len(past) // 3))
        guess = (ret[j] * wt).sum() / wt.sum()
        if abs(ret[day]) > 0:
            total += 1
            hit += (guess > 0) == (ret[day] > 0)
            ups += ret[day] > 0
    base = max(ups, total - ups) / total if total else 0
    top = importance.sort_values(ascending=False).head(3)
    return {"scenes": scenes, "long": float(hit_long), "short": float(hit_short),
            "acc": hit / total if total else 0, "base": base, "tests": total, "k": k,
            "top": "、".join(f"{n} {v:.0%}" for n, v in top.items())}
