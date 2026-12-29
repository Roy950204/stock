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

import gdelt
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
        ("lr", LogisticRegression(C=.1, max_iter=2000)),
    ], voting="soft")
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), vote)


REPLAY, HOLDOUT, STEP = 300, 100, 20  # 重演天數、最後驗收天數、每幾天重新學習
HALF_LIVES = [None, 365]                 # 舊資料權重減半的天數(None=一視同仁)
THRESHOLDS = [.40, .42, .45]             # 進場機率門檻


def fit(data, cols, half_life):
    age = (data.index.max() - data.index).days.to_numpy()
    w = np.ones(len(data)) if half_life is None else 0.5 ** (age / half_life)
    return model().fit(data[cols], data["_y"], votingclassifier__sample_weight=w)


def replay(known, cols, half_life):
    """逐段往前走:只用當時看得到的資料學習,預測之後幾天,再公布答案。"""
    days = known.index.unique()
    out = []
    for i in range(max(100, len(days) - REPLAY), len(days), STEP):
        past = known[known.index < days[i]]
        test = known[known.index.isin(days[i:i + STEP])]
        p = fit(past, cols, half_life).predict_proba(test[cols])
        out.append(pd.DataFrame({
            "y": test["_y"], "oc": test["_oc"], "code": test["_code"], "pred": p.argmax(axis=1),
            "down": p[:, 0], "up": p[:, 2], "base": past["_y"].mode()[0]}))
    return pd.concat(out)


def trades(res, thr):
    long = (res.up > thr) & (res.up > res.down + .08)
    short = (res.down > thr) & (res.down > res.up + .08)
    fees = res.code.map(cost)
    return pd.concat([res.oc[long] - fees[long], -res.oc[short] - fees[short]])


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
    past_news = gdelt.features()
    if len(past_news):
        aligned = past_news.reindex(data.index.unique().sort_values(), method="ffill", limit=3)
        for col in aligned:
            data[col] = aligned[col].reindex(data.index).values
    cols = [c for c in data.columns if not c.startswith("_")]
    plain = [c for c in cols if not c.startswith("新聞_")]
    choices = [plain] if len(plain) == len(cols) else [plain, cols]
    latest = {c: g.iloc[[-1]] for c, g in data.groupby("_code")}
    known = data[data["_oc"].notna()].sort_index()
    days = known.index.unique()

    # 在前段挑設定,最後 HOLDOUT 天只用來驗收(避免背答案)
    split = days[-HOLDOUT] if len(days) > HOLDOUT * 2 else days[int(len(days) * .75)]
    tried = []
    by_news = {}  # 有/無新聞在驗收期的表現(只供比較)
    for use in choices:
        for half_life in HALF_LIVES:
            res = replay(known, use, half_life)
            late = res[res.index >= split]
            by_news.setdefault(len(use) > len(plain), float((late.pred == late.y).mean()))
            for thr in THRESHOLDS:
                pnl = trades(res[res.index < split], thr)
                tried.append((pnl.mean() if len(pnl) >= 50 else -1, half_life, thr, res, use))
    _, half_life, thr, res, cols = max(tried, key=lambda t: t[0])
    news_note = ("本次取不到歷史新聞。" if True not in by_news else
                 f"驗收期命中率:加歷史新聞 {by_news[True]:.1%}、不加 {by_news[False]:.1%};"
                 + ("本版採用新聞。" if len(cols) > len(plain) else "本版未採用新聞。"))
    test = res[res.index >= split]
    pnl = trades(test, thr)
    daily = []
    for day, g in list(test.groupby(level=0))[-10:]:
        t = trades(g, thr)
        daily.append((f"{day:%m/%d}", float((g.pred == g.y).mean()), len(t), float(t.mean()) if len(t) else 0))
    stats = {
        "acc": float((test.pred == test.y).mean()), "base": float((test.base == test.y).mean()),
        "n": len(test), "trades": len(pnl), "win": float((pnl > 0).mean()) if len(pnl) else 0,
        "avg": float(pnl.mean()) if len(pnl) else 0, "from": f"{test.index.min():%Y/%m}",
        "half": "全部資料同權重" if half_life is None else f"{half_life} 天減半", "thr": thr, "daily": daily, "news": news_note,
    }
    final = fit(known, cols, half_life)
    forest = final[-1].named_estimators_["rf"]
    stats["top"] = sorted(zip(cols, forest.feature_importances_), key=lambda x: -x[1])[:8]
    return final, cols, latest, stats


def predict(code):
    final, cols, latest, stats = train()
    thr = stats["thr"]
    p = final.predict_proba(latest[code][cols])[0]
    probs = {n: float(v) for n, v in zip(NAMES, p)}
    down, _, up = p
    action = "做多" if up > thr and up > down + .08 else "做空" if down > thr and down > up + .08 else "不進場"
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
    days = "".join(f"<tr><td>{d}</td><td>{a:.0%}</td><td>{n}</td><td>{m:+.2%}</td></tr>" for d, a, n, m in s["daily"])
    replayed = (f"<div class='card'><b>逐日重演(最近 10 天)</b><table><tr><th>日期</th><th>命中</th><th>進場</th>"
                f"<th>平均損益</th></tr>{days}</table><p class='sub'>自動選出的設定:{s['half']}、門檻 {s['thr']:.0%}。"
                f"下方成績是沒參與挑設定的驗收期。{s['news']}</p></div>")
    return replayed + (f"<div class='card'><b>機器學習回測({s['from']} 起)</b><div class='grid'>"
            f"<div><span class='sub'>命中率</span><b>{s['acc']:.1%}</b></div>"
            f"<div><span class='sub'>基準</span><b>{s['base']:.1%}</b></div>"
            f"<div><span class='sub'>樣本</span><b>{s['n']:,}</b></div>"
            f"<div><span class='sub'>進場次數</span><b>{s['trades']:,}</b></div>"
            f"<div><span class='sub'>勝率</span><b>{s['win']:.1%}</b></div>"
            f"<div><span class='sub'>每次平均(扣成本)</span><b>{s['avg']:+.2%}</b></div></div>"
            f"<p>{verdict}。</p><p class='sub'>模型最常用的指標</p><table>{top}</table></div>")
