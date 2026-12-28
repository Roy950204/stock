"""用「現在」的條件調整歷史模型的情境機率:指標、法人、融資、期貨、個股新聞。"""
import calendar
import math
import re
import time
from datetime import date, timedelta
from functools import lru_cache
from urllib.parse import quote

import feedparser
import pandas as pd
import requests

import market
import stock_pro as sp

LAMBDA = 1.2
DIR = {"上漲": 1, "盤整": 0, "下跌": -1}
WEIGHT = {"台股夜盤": .15, "技術指標": .20, "法人籌碼": .30, "融資": .05, "台指期外資": .10, "國際": .15, "個股新聞": .15, "國際新聞": .05}
GOOD = "創高|新高|大漲|漲停|看好|調升|上修|成長|利多|大單|接單|買超|回溫"
BAD = "重挫|大跌|跌停|看淡|調降|下修|衰退|利空|賣超|裁罰|資安|虧損|管制|砍單"


@lru_cache(maxsize=None)
def finmind(dataset, code):
    r = requests.get("https://api.finmindtrade.com/api/v4/data", timeout=15, params={
        "dataset": dataset, "data_id": code, "start_date": str(date.today() - timedelta(days=20))})
    r.raise_for_status()
    data = pd.DataFrame(r.json()["data"])
    if data.empty:
        raise RuntimeError("沒有資料")
    return data


def technical(r):
    d = sp.indicators(sp.load_price(r["code"]))
    x = d.iloc[-1]
    low9, high9 = d.Low.rolling(9).min(), d.High.rolling(9).max()
    k = ((d.Close - low9) / (high9 - low9) * 100).ewm(alpha=1 / 3, adjust=False).mean()
    kd = k - k.ewm(alpha=1 / 3, adjust=False).mean()
    votes = [1 if x.Close > x.MA5 else -1, 1 if x.Close > x.MA20 else -1, 1 if kd.iloc[-1] > 0 else -1,
             1 if x.OSC > d.OSC.iloc[-2] else -1, 1 if x.DI > 0 else -1]
    text = (f"RSI {x.RSI:.0f}、K {k.iloc[-1]:.0f}、ADX {x.ADX:.0f}、布林位置 {x.PCT_B:.0%},"
            f"5 項中 {votes.count(1)} 項偏多")
    return sum(votes) / len(votes), text


def chips(r):
    d = finmind("TaiwanStockInstitutionalInvestorsBuySell", r["code"])
    d["net"] = (d.buy - d.sell) / 1000
    t = d.pivot_table(index="date", columns="name", values="net", aggfunc="sum").tail(5)
    score, parts = 0, []
    for name, key, w in (("外資", "Foreign_Investor", .6), ("投信", "Investment_Trust", .4)):
        if key in t:
            s = t[key].fillna(0)
            score += w * ((s > 0).sum() - (s < 0).sum()) / len(s)
            parts.append(f"{name}5日 {s.sum():+,.0f} 張(最新 {s.iloc[-1]:+,.0f})")
    return score, "、".join(parts) + f",至 {t.index[-1]}"


def margin(r):
    d = finmind("TaiwanStockMarginPurchaseShortSale", r["code"]).tail(6)
    bal = d.MarginPurchaseTodayBalance
    chg = bal.iloc[-1] / bal.iloc[0] - 1
    return sp.clip(-chg / .05), f"融資餘額5日 {chg:+.1%}(增加視為籌碼轉亂)"


def futures(r):
    d = finmind("TaiwanFuturesInstitutionalInvestors", "TX")
    d = d[d.institutional_investors.str.contains("外資|Foreign")]
    net = (d.long_open_interest_balance_volume - d.short_open_interest_balance_volume).groupby(d.date).sum().tail(6)
    chg = net.iloc[-1] - net.iloc[0]
    return sp.clip(chg / 10000), f"外資台指期淨部位 {net.iloc[-1]:+,.0f} 口,5日變化 {chg:+,.0f}"


def stock_news(r):
    url = ("https://news.google.com/rss/search?hl=zh-TW&gl=TW&ceid=TW:zh-Hant&q="
           + quote(f"{r['name']} 股 when:3d"))
    res = requests.get(url, timeout=15, headers=sp.UA)
    res.raise_for_status()
    items = [e for e in feedparser.parse(res.content).entries
             if r["name"] in e.title and e.get("published_parsed")
             and calendar.timegm(e.published_parsed) > time.time() - 72 * 3600]
    if not items:
        raise RuntimeError("近 3 天沒有相關新聞")
    tones = [len(re.findall(GOOD, e.title)) - len(re.findall(BAD, e.title)) for e in items]
    pos, neg = sum(t > 0 for t in tones), sum(t < 0 for t in tones)
    heads = [e for e, t in zip(items, tones) if t][:3]
    return (pos - neg) / max(pos + neg, 5), f"{len(items)} 則,偏多 {pos}、偏空 {neg}", heads


def calibrate(log):
    """依已對答案的紀錄自動修正各因子權重與調整強度。回傳 (權重, 強度, 說明)。"""
    done = [v for v in log.values() if "actual" in v and v.get("factors")]
    weights, notes = dict(WEIGHT), []
    for name in WEIGHT:
        pairs = [(v["factors"][name], v["actual"][-1]) for v in done if name in v["factors"]]
        pairs = [(a, b) for a, b in pairs if abs(a) > .15 and b != 0]
        n = len(pairs)
        acc = sum((a > 0) == (b > 0) for a, b in pairs) / n if n else 0
        if n >= 30:  # 樣本越少,修正越保守
            weights[name] *= min(2, max(.25, 1 + 4 * (acc - .5) * n / (n + 60)))
        notes.append((name, n, acc, weights[name]))
    strength = LAMBDA
    if len(done) >= 60 and len({v["day"] for v in done}) >= 10:
        def loss(lam):
            total = 0
            for v in done:
                t = score(v["factors"], weights)
                p = {k: q * math.exp(lam * t * DIR[k]) for k, q in v["analog_probs"].items()}
                real = "上漲" if v["actual"][-1] > v["band"] else "下跌" if v["actual"][-1] < -v["band"] else "盤整"
                total -= math.log(max(p.get(real, 0) / sum(p.values()), .02))
            return total
        strength = min((0, .4, .8, 1.2, 1.8), key=loss)
    return weights, strength, notes


def score(factors, weights):
    return sum(weights[k] * v for k, v in factors.items()) / (sum(weights[k] for k in factors) or 1)


def adjust(r, model, log):
    """回傳證據清單,並就地調整 model 的情境機率。"""
    rows, scores, heads = [], {}, []
    for name, func in (("技術指標", technical), ("法人籌碼", chips), ("融資", margin),
                       ("台指期外資", futures), ("個股新聞", stock_news)):
        try:
            out = func(r)
            scores[name] = out[0]
            rows.append((name, out[1], out[0]))
            if len(out) > 2:
                heads = out[2]
        except Exception as err:
            print(f"{r['code']} {name} 取得失敗: {err}")
            rows.append((name, "本次取不到,不計分", None))
    if "法人籌碼" not in scores and "法人" in r["factors"]:
        scores["法人籌碼"] = r["factors"]["法人"]
        rows.append(("法人(備援)", "三大法人合計", r["factors"]["法人"]))
    for name, key in (("國際", "國際"), ("國際新聞", "新聞")):
        if key in r["factors"]:
            scores[name] = r["factors"][key]
            rows.append((name, "美股與 VIX" if key == "國際" else "外電標題多空", r["factors"][key]))
    try:
        day, _, chg = market.night()
        if day > r["date"]:  # 只有比股價資料新的夜盤才計分
            scores["台股夜盤"] = sp.clip(chg / 1.5)
            rows.append(("台股夜盤", f"台指期 {chg:+.2f}%", scores["台股夜盤"]))
    except Exception as err:
        print(f"夜盤取得失敗: {err}")
    weights, strength, _ = calibrate(log)
    total = score(scores, weights)
    model["factors"] = scores
    model["analog_probs"] = {s["name"]: s["prob"] for s in model["scenes"]}

    model["analog"] = max(model["scenes"], key=lambda s: s["prob"])["name"]
    for s in model["scenes"]:
        s["prob"] *= math.exp(strength * total * DIR[s["name"]])
    norm = sum(s["prob"] for s in model["scenes"])
    for s in model["scenes"]:
        s["prob"] /= norm
    return total, rows, heads
