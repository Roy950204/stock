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


HORIZONS = [1, 3, 5]


def cost(code, h=1):
    """來回成本(手續費未折扣)。當沖證交稅減半,隔日以上全額。"""
    if code.startswith("00"):
        return .00385
    return .00435 if h == 1 else .00585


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
    for h in HORIZONS:  # 隔天開盤進場,第 h 個交易日收盤出場
        f[f"_r{h}"] = d.Close.shift(-h) / d.Open.shift(-1) - 1
    return f.replace([np.inf, -np.inf], np.nan)


def model():
    vote = VotingClassifier([
        ("gb", HistGradientBoostingClassifier(max_depth=3, learning_rate=.03, max_iter=200,
                                              min_samples_leaf=100, l2_regularization=1.0, random_state=1)),
        ("rf", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=80,
                                      n_jobs=-1, random_state=1)),
        ("lr", LogisticRegression(C=.1, max_iter=2000)),
    ], voting="soft")
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), vote)


STEP = 20                      # 每 20 個交易日重新學習一次
THRESHOLDS = [.40, .42, .45]   # 進場機率門檻


def replay(known, cols, h, start):
    """逐段往前走:只用當時已經知道答案的資料學習,再預測之後幾天。"""
    days = known.index.unique()
    out = []
    for i in range(max(100, days.searchsorted(start)), len(days), STEP):
        past = known[known.index < days[i - h]]  # 排除當時還沒有結果的資料
        test = known[known.index.isin(days[i:i + STEP])]
        p = model().fit(past[cols], past["_y"]).predict_proba(test[cols])
        out.append(pd.DataFrame({
            "y": test["_y"], "ret": test[f"_r{h}"], "code": test["_code"], "pred": p.argmax(axis=1),
            "down": p[:, 0], "up": p[:, 2], "base": past["_y"].mode()[0]}))
    return pd.concat(out)


def trades(res, thr, h):
    long = (res.up > thr) & (res.up > res.down + .08)
    short = (res.down > thr) & (res.down > res.up + .08)
    fees = res.code.map(lambda c: cost(c, h))
    return pd.concat([res.ret[long] - fees[long], -res.ret[short] - fees[short]])


def summarize(res, thr, h):
    pnl = trades(res, thr, h)
    return {"acc": float((res.pred == res.y).mean()), "base": float((res.base == res.y).mean()),
            "trades": len(pnl), "win": float((pnl > 0).mean()) if len(pnl) else 0,
            "avg": float(pnl.mean()) if len(pnl) else 0}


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
    test_from = last - pd.Timedelta(days=365)     # 近一年:驗收期
    pick_from = test_from - pd.Timedelta(days=180)  # 再往前半年:只用來挑門檻

    models = {}
    for h in HORIZONS:
        known = data[data[f"_r{h}"].notna()].sort_index()
        fees = known["_code"].map(lambda c: cost(c, h))
        ret = known[f"_r{h}"]
        known = known.assign(_y=np.where(ret > fees, 2, np.where(ret < -fees, 0, 1)))
        res = replay(known, cols, h, pick_from)
        early = res[res.index < test_from - pd.Timedelta(days=10)]
        test = res[res.index >= test_from]
        def early_score(t):
            pnl = trades(early, t, h)
            return pnl.mean() if len(pnl) >= 50 else -1
        thr = max(THRESHOLDS, key=early_score)
        models[h] = {"model": model().fit(known[cols], known["_y"]), "thr": thr,
                     "stats": summarize(test, thr, h), "test": test}
    return models, cols, latest


def next_day(day):
    return pd.Timestamp(np.busday_offset(day.date(), 1, roll="backward", holidays=["2027-01-01"]))


def predict(code):
    models, cols, latest = train()
    row = latest[code]
    out = {}
    for h, m in models.items():
        down, flat, up = m["model"].predict_proba(row[cols])[0]
        thr = m["thr"]
        action = "做多" if up > thr and up > down + .08 else "做空" if down > thr and down > up + .08 else "不進場"
        if m["stats"]["avg"] <= 0:
            action = "不進場"
        out[h] = {"action": action, "probs": (up, flat, down)}
    day = next_day(row.index[0])
    return {"action": out[1]["action"], "all": out, "data": f"{row.index[0]:%m/%d}", "target": f"{day:%m/%d}"}


def card(code):
    try:
        r = predict(code)
    except Exception as err:
        return None, f"<p class='sub'>機器學習模型無法使用: {err}</p>"
    up, flat, down = r["all"][1]["probs"]
    longer = "、".join(f"持有{h}天:{r['all'][h]['action']}" for h in HORIZONS[1:])
    return r, (f"<p><b>{r['target']} 當沖:{r['action']}</b><br>上漲 {up:.0%}　盤整 {flat:.0%}　下跌 {down:.0%}<br>"
               f"<span class='sub'>用 {r['data']} 收盤資料判斷;{r['target']} 開盤進場。{longer}</span></p>")


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{x}</th>" for x in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows) + "</table>")


def report():
    try:
        models = train()[0]
    except Exception as err:
        return f"<div class='card'><p>機器學習模型無法使用: {err}</p></div>"
    rows = []
    for h, m in models.items():
        s = m["stats"]
        rows.append((f"{h} 天", f"{s['acc']:.1%} / {s['base']:.1%}", s["trades"], f"{s['win']:.1%}", f"{s['avg']:+.2%}"))
    m = models[1]
    test, thr = m["test"], m["thr"]

    def line(label, g):
        t = trades(g, thr, 1)
        return (label, f"{(g.pred == g.y).mean():.0%}", len(t), f"{t.mean():+.2%}" if len(t) else "—")

    months = [line(k, g) for k, g in test.groupby(test.index.strftime("%Y/%m"))]
    days = [line(f"{k:%Y/%m/%d}", g) for k, g in test.groupby(level=0)]
    good = [f"{h} 天" for h, m in models.items() if m["stats"]["avg"] > 0]
    verdict = (f"扣成本後平均為正:持有 {'、'.join(good)}。仍需紙上模擬確認。" if good
               else "三種持有天數扣成本後都不賺錢,所以一律不進場。")
    return (f"<div class='card'><b>近一年驗收(手續費未折扣)</b>"
            f"{table(['持有', '命中/基準', '進場', '勝率', '平均'], rows)}<p>{verdict}</p>"
            f"<p class='sub'>未計滑價與借券費。重疊持有的交易並非獨立。</p></div>"
            f"<div class='card'><b>當沖:逐月</b>{table(['月份', '命中', '進場', '平均'], months)}"
            f"<details><summary>逐日明細(共 {len(days)} 天)</summary>"
            f"{table(['日期', '命中', '進場', '平均'], days[::-1])}</details></div>")
