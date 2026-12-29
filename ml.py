"""機器學習模型:預測下一交易日「開盤到收盤」上漲/盤整/下跌(當沖用)。
三個模型投票,多檔股票合併訓練,依時間向前滾動回測。"""
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import stock_pro as sp

NAMES = ["下跌", "盤整", "上漲"]
US = {"sox": "^SOX", "tsm": "TSM", "nvda": "NVDA", "ixic": "^IXIC", "vix": "^VIX"}


def cost(code):
    return .00385 if code.startswith("00") else .00435  # 當沖來回成本(未折扣)


def finmind(dataset, code):
    try:
        r = requests.get("https://api.finmindtrade.com/api/v4/data", timeout=20, params={
            "dataset": dataset, "data_id": code, "start_date": str(date.today() - timedelta(days=1830))})
        r.raise_for_status()
        return pd.DataFrame(r.json()["data"])
    except Exception as err:
        print(f"[ML] {code} {dataset} 取不到: {err}")
        return pd.DataFrame()


def stock_frame(code):
    for suffix in (".TW", ".TWO"):
        raw = sp.history(code + suffix, "5y")
        if len(raw) >= 70:
            break
    d = sp.indicators(raw.dropna(subset=["Close"]))
    now = datetime.now(timezone(timedelta(hours=8)))
    if d.index[-1].date() == now.date() and (now.hour, now.minute) < (13, 45):
        d = d.iloc[:-1]
    d.index = pd.to_datetime(d.index.date)
    c = d.Close
    f = pd.DataFrame({
        "漲跌1日": c.pct_change(), "漲跌5日": c.pct_change(5), "漲跌20日": c.pct_change(20),
        "開收幅": c / d.Open - 1, "跳空": d.Open / c.shift() - 1, "振幅": (d.High - d.Low) / c,
        "乖離5": c / d.MA5 - 1, "乖離20": c / d.MA20 - 1, "乖離60": c / d.MA60 - 1,
        "RSI": d.RSI, "ADX": d.ADX, "DI": d.DI, "MACD柱": d.OSC / c,
        "布林": d.PCT_B, "量比": d.VR, "波動": d.ATR / c,
    })
    flow = finmind("TaiwanStockInstitutionalInvestorsBuySell", code)
    for name, key in (("外資", "Foreign_Investor"), ("投信", "Investment_Trust")):
        f[name + "1日"] = f[name + "5日"] = np.nan
        if len(flow):
            x = flow[flow["name"] == key]
            net = pd.Series((x.buy - x.sell).values, index=pd.to_datetime(x.date)).reindex(d.index)
            f[name + "1日"] = net / d.Volume
            f[name + "5日"] = net.rolling(5).sum() / d.Volume.rolling(5).sum()
    margin = finmind("TaiwanStockMarginPurchaseShortSale", code)
    f["融資5日"] = np.nan
    if len(margin):
        bal = pd.Series(margin.MarginPurchaseTodayBalance.values, index=pd.to_datetime(margin.date))
        f["融資5日"] = bal.reindex(d.index).pct_change(5, fill_method=None)
    oc = (d.Close / d.Open - 1).shift(-1)  # 下一交易日開盤到收盤
    f["_oc"] = oc
    f["_y"] = np.where(oc > cost(code), 2, np.where(oc < -cost(code), 0, 1))
    return f.replace([np.inf, -np.inf], np.nan)


def model():
    vote = VotingClassifier([
        ("gb", HistGradientBoostingClassifier(max_depth=3, learning_rate=.03, max_iter=200,
                                              min_samples_leaf=100, l2_regularization=1.0, random_state=1)),
        ("rf", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=80,
                                      n_jobs=-1, random_state=1)),
        ("lr", make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000))),
    ], voting="soft")
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), vote)


@lru_cache(maxsize=None)
def train():
    frames = {}
    for code in sp.DEFAULT + sp.WATCHLIST:
        try:
            frames[code] = stock_frame(code)
        except Exception as err:
            print(f"[ML] {code} 略過: {err}")
    data = pd.concat([f.assign(_code=c) for c, f in frames.items()])
    last = data.index.max()
    for key, symbol in US.items():
        r = sp.history(symbol, "5y").Close.dropna().pct_change()
        r.index = pd.to_datetime(r.index.date)
        if r.index[-1] >= last:  # 美股還沒收盤就不用,避免時間錯位
            data["美股_" + key] = r.reindex(data.index, method="ffill").values
    cols = [c for c in data.columns if not c.startswith("_")]
    latest = {c: g.iloc[[-1]] for c, g in data.groupby("_code")}
    known = data[data["_oc"].notna()].sort_index()
    days = known.index.unique()

    # 向前滾動回測:用過去訓練,預測下一段
    results = []
    edges = np.linspace(len(days) * .5, len(days), 5).astype(int)
    for start, end in zip(edges, edges[1:]):
        past = known[known.index < days[start]]
        test = known[(known.index >= days[start]) & (known.index <= days[end - 1])]
        p = model().fit(past[cols], past["_y"]).predict_proba(test[cols])
        results.append(pd.DataFrame({
            "y": test["_y"], "oc": test["_oc"], "code": test["_code"], "pred": p.argmax(axis=1),
            "down": p[:, 0], "up": p[:, 2], "base": past["_y"].mode()[0]}))
    res = pd.concat(results)
    fees = res.code.map(cost)
    # 只有方向機率明顯領先才進場
    long, short = (res.up > .42) & (res.up > res.down + .08), (res.down > .42) & (res.down > res.up + .08)
    pnl = pd.concat([res.oc[long] - fees[long], -res.oc[short] - fees[short]])
    stats = {
        "acc": float((res.pred == res.y).mean()), "base": float((res.base == res.y).mean()),
        "n": len(res), "trades": len(pnl), "win": float((pnl > 0).mean()) if len(pnl) else 0,
        "avg": float(pnl.mean()) if len(pnl) else 0, "from": f"{res.index.min():%Y/%m}",
    }
    final = model().fit(known[cols], known["_y"])
    forest = final[-1].named_estimators_["rf"]
    stats["top"] = sorted(zip(cols, forest.feature_importances_), key=lambda x: -x[1])[:8]
    return final, cols, latest, stats


def predict(code):
    final, cols, latest, stats = train()
    p = final.predict_proba(latest[code][cols])[0]
    probs = {n: float(v) for n, v in zip(NAMES, p)}
    down, _, up = p
    action = "做多" if up > .42 and up > down + .08 else "做空" if down > .42 and down > up + .08 else "不進場"
    if stats["avg"] <= 0:
        action = "不進場"
    return {"probs": probs, "action": action}


def card(code):
    try:
        r = predict(code)
    except Exception as err:
        return None, f"<p class='sub'>機器學習模型無法使用: {err}</p>"
    text = "　".join(f"{k} {v:.0%}" for k, v in reversed(list(r["probs"].items())))
    return r, (f"<p><b>機器學習(開盤→收盤):{r['action']}</b><br>{text}</p>")


def report():
    try:
        s = train()[3]
    except Exception as err:
        return f"<div class='card'><p>機器學習模型無法使用: {err}</p></div>"
    verdict = "扣成本後平均為正,仍需用實際紀錄確認" if s["avg"] > 0 else "扣成本後不賺錢,所以一律顯示「不進場」"
    top = "".join(f"<tr><td>{k}</td><td>{v:.0%}</td></tr>" for k, v in s["top"])
    return (f"<div class='card'><b>機器學習回測({s['from']} 起)</b><div class='grid'>"
            f"<div><span class='sub'>命中率</span><b>{s['acc']:.1%}</b></div>"
            f"<div><span class='sub'>基準</span><b>{s['base']:.1%}</b></div>"
            f"<div><span class='sub'>樣本</span><b>{s['n']:,}</b></div>"
            f"<div><span class='sub'>進場次數</span><b>{s['trades']:,}</b></div>"
            f"<div><span class='sub'>勝率</span><b>{s['win']:.1%}</b></div>"
            f"<div><span class='sub'>每次平均(扣成本)</span><b>{s['avg']:+.2%}</b></div></div>"
            f"<p>{verdict}。</p><p class='sub'>模型最常用的指標</p><table>{top}</table></div>")
