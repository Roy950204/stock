#!/usr/bin/env python3
"""短線多因子分析。

python stock_pro.py              分析 0050、2327(國巨)、009816
python stock_pro.py 2330 2454    分析指定股票
python stock_pro.py --scan       掃描觀察名單,找偏多/偏空候選
需要: pip install yfinance pandas requests feedparser
輸出: 終端機報告 + report.json(供網頁版讀取)。僅供研究,非投資建議。
"""
import calendar
import json
import re
import sys
import time
from datetime import date, datetime, timedelta
from functools import lru_cache
from urllib.parse import quote

import feedparser
import pandas as pd
import requests
import yfinance as yf

DEFAULT = ["0050", "2327", "009816"]
NAMES = {"0050": "元大台灣50", "2327": "國巨", "009816": "凱基台灣TOP50", "2330": "台積電",
         "2454": "聯發科", "2308": "台達電", "2317": "鴻海", "3702": "大聯大", "3036": "文曄",
         "2382": "廣達", "2356": "英業達", "2344": "華邦電", "2887": "台新新光金", "2882": "國泰金",
         "2303": "聯電", "3037": "欣興", "2408": "南亞科", "2603": "長榮"}
WATCHLIST = [c for c in NAMES if c not in ("0050", "009816")]
WEIGHTS = {"趨勢": .25, "動能": .15, "量能": .10, "相對強弱": .10, "法人": .20, "國際": .12, "新聞": .08}
UA = {"User-Agent": "Mozilla/5.0"}
FAILED = []  # 抓取失敗的新聞來源

GN = "https://news.google.com/rss/search?hl=en-US&gl=US&ceid=US:en&q="
FEEDS = {
    "CNBC": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "BBC": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "Reuters": GN + quote("(semiconductor OR Taiwan OR Fed OR tariff) site:reuters.com when:2d"),
}
TOPICS = r"taiwan|tsmc|semiconductors?|chips?|ai|nvidia|apple|fed|inflation|tariffs?|rates?|stocks?|markets?|china"
POS = r"surges?|soars?|rall(y|ies)|jumps?|gains?|beats?|record high|upgrades?|rate cuts?|strong demand|rebounds?|truce"
NEG = (r"plunges?|slumps?|falls?|drops?|sinks?|slides?|falters?|worr(y|ies)|weighs?|miss(es)?|downgrades?|"
       r"sell-?off|war|sanctions?|recession|rate[- ]hikes?|curbs?|restrict\w*|retaliat\w*|countermeasures|fears?")
MAJOR = r"export control|chip (bill|curbs?|ban)|ai chips?|sanctions?|tariffs?|retaliat\w*|countermeasures|taiwan"


def clip(x):
    return max(-1.0, min(1.0, float(x)))


@lru_cache(maxsize=None)
def history(symbol, period="2y"):
    return yf.Ticker(symbol).history(period=period, auto_adjust=True)


def load_price(code):
    for suffix in (".TW", ".TWO"):
        df = history(code + suffix)
        if len(df) >= 70:
            return df.dropna(subset=["Close"])
    raise RuntimeError("抓不到足夠的股價資料")


def indicators(df):
    d = df.copy()
    c, h, low, v = d.Close, d.High, d.Low, d.Volume
    for n in (5, 10, 20, 60):
        d[f"MA{n}"] = c.rolling(n).mean()
    smooth = lambda s: s.ewm(alpha=1 / 14, adjust=False).mean()
    diff = c.diff()
    d["RSI"] = 100 - 100 / (1 + smooth(diff.clip(lower=0)) / smooth((-diff).clip(lower=0)))
    tr = pd.concat([h - low, (h - c.shift()).abs(), (low - c.shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = smooth(tr)
    up, down = h.diff(), -low.diff()
    pdi = smooth(up.where((up > down) & (up > 0), 0)) / d.ATR
    mdi = smooth(down.where((down > up) & (down > 0), 0)) / d.ATR
    d["ADX"] = smooth(((pdi - mdi).abs() / (pdi + mdi)).fillna(0) * 100)
    d["DI"] = pdi - mdi
    dif = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["OSC"] = dif - dif.ewm(span=9, adjust=False).mean()
    d["PCT_B"] = (c - (d.MA20 - 2 * c.rolling(20).std())) / (4 * c.rolling(20).std())
    d["VR"] = v / v.rolling(20).mean().shift()
    obv = (diff.apply(lambda x: (x > 0) - (x < 0)) * v).cumsum()
    d["OBV_UP"] = (obv > obv.rolling(20).mean()).astype(int) * 2 - 1
    d["HIGH20"], d["LOW20"] = h.rolling(20).max().shift(), low.rolling(20).min().shift()
    return d


def tech_factors(d):
    """回傳每天的技術因子分數(-1 ~ +1)。"""
    sign = lambda s: (s > 0).astype(int) - (s < 0).astype(int)
    f = pd.DataFrame(index=d.index)
    strength = (d.ADX > 20).map({True: 1.0, False: 0.5})
    f["趨勢"] = (sign(d.Close - d.MA20) + sign(d.MA5 - d.MA20) + sign(d.MA20 - d.MA60)) / 3 * strength
    f["動能"] = (sign(d.RSI - 50) + sign(d.OSC.diff()) + sign(d.Close.pct_change(5))) / 3
    f["量能"] = (d.OBV_UP + sign(d.Close.diff()) * (d.VR > 1.5)) / 2
    return f


@lru_cache(maxsize=None)
def t86(day):
    r = requests.get("https://www.twse.com.tw/rwd/zh/fund/T86", headers=UA, timeout=20,
                     params={"date": day, "selectType": "ALLBUT0999", "response": "json"})
    r.raise_for_status()
    time.sleep(1.5)  # 避免被證交所限流
    j = r.json()
    if j.get("stat") != "OK":
        return {}
    i = j["fields"].index("三大法人買賣超股數")
    return {row[0].strip(): float(row[i].replace(",", "")) / 1000 for row in j["data"]}


def institutional(code):
    """近 5 日三大法人合計買賣超(張)。FinMind 失敗時改用證交所(僅上市)。"""
    try:
        r = requests.get("https://api.finmindtrade.com/api/v4/data", timeout=10, params={
            "dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": code,
            "start_date": str(date.today() - timedelta(days=20))})
        r.raise_for_status()
        x = pd.DataFrame(r.json()["data"])
        daily = ((x.buy - x.sell) / 1000).groupby(x.date).sum().tail(5)
        return daily.tolist(), str(daily.index[-1])
    except Exception:
        values, latest = [], ""
        for back in range(15):
            day = date.today() - timedelta(days=back)
            if day.weekday() >= 5:
                continue
            table = t86(day.strftime("%Y%m%d"))
            if code in table:
                values.insert(0, table[code])
                latest = latest or str(day)
            if len(values) == 5:
                break
        if not values:
            raise RuntimeError("FinMind 與證交所都取不到資料")
        return values, latest


@lru_cache(maxsize=None)
def global_markets():
    weights = {"^SOX": .3, "^IXIC": .2, "^GSPC": .15, "TSM": .2, "^VIX": .15}
    total, used, text = 0, 0, []
    for symbol, w in weights.items():
        c = history(symbol, "10d").Close.dropna()
        if len(c) < 2:
            continue
        chg = (c.iloc[-1] / c.iloc[-2] - 1) * 100
        total += w * clip(-chg / 10 if symbol == "^VIX" else chg / 2)
        used += w
        text.append(f"{symbol} {chg:+.2f}%({c.index[-1]:%m/%d})")
    if not used:
        raise RuntimeError("沒有國際行情")
    return total / used, "、".join(text)


@lru_cache(maxsize=None)
def news():
    items, seen = [], set()
    for source, url in FEEDS.items():
        for attempt in range(3):  # 失敗自動重試
            try:
                r = requests.get(url, timeout=15, headers=UA)
                r.raise_for_status()
                break
            except requests.RequestException:
                time.sleep(3)
        else:
            FAILED.append(source)
            print(f"[新聞] {source} 抓取失敗,本次略過")
            continue
        for e in feedparser.parse(r.content).entries:
            title, pub = e.get("title", ""), e.get("published_parsed")
            if not pub or calendar.timegm(pub) < time.time() - 48 * 3600 or title in seen:
                continue
            if not re.search(rf"\b({TOPICS})\b", title, re.I):
                continue
            seen.add(title)
            tone = len(list(re.finditer(rf"\b({POS})\b", title, re.I))) - \
                len(list(re.finditer(rf"\b({NEG})\b", title, re.I)))
            weight = 3 if re.search(rf"\b({MAJOR})\b", title, re.I) else 1
            items.append({"source": source, "title": title, "link": e.get("link", ""),
                          "tone": (tone > 0) - (tone < 0), "weight": weight})
    if not items:
        raise RuntimeError("抓不到新聞")
    directional = sum(i["weight"] for i in items if i["tone"])
    score = sum(i["tone"] * i["weight"] for i in items) / max(directional, 8)
    top = sorted(items, key=lambda i: (abs(i["tone"]) * i["weight"], i["weight"]), reverse=True)[:6]
    return clip(score), top


def backtest(d, f, side, cost):
    """訊號後隔日開盤進場、第 5 日收盤出場,扣交易成本。side: 1 做多, -1 做空。"""
    ret = side * (d.Close.shift(-5) / d.Open.shift(-1) - 1) - cost
    hit = ret[(f.mean(axis=1) * side >= .5)].iloc[::1].dropna()
    if len(hit) < 10:
        return {"次數": len(hit), "說明": "樣本太少"}
    return {"次數": len(hit), "勝率": round(float((hit > 0).mean()), 2), "平均報酬": round(float(hit.mean()), 4)}


def analyze(code, with_news=True):
    d = indicators(load_price(code))
    f = tech_factors(d)
    x, scores, notes = d.iloc[-1], f.iloc[-1].to_dict(), {}
    ret20 = d.Close.iloc[-1] / d.Close.iloc[-21] - 1
    try:
        m = history("^TWII").Close.dropna()
        rs = ret20 - (m.iloc[-1] / m.iloc[-21] - 1)
        scores["相對強弱"] = clip(rs / .08)
    except Exception:
        rs = None
    flows, flow_date = None, ""
    try:
        flows, flow_date = institutional(code)
        scores["法人"] = sum((v > 0) - (v < 0) for v in flows) / len(flows)
    except Exception as err:
        notes["法人"] = str(err)
    for name, func, wanted in (("國際", global_markets, True), ("新聞", news, with_news)):
        if not wanted:
            continue
        try:
            scores[name], notes[name] = func()
        except Exception as err:
            notes[name] = f"無法取得: {err}"
    used = sum(WEIGHTS[k] for k in scores)
    total = sum(scores[k] * WEIGHTS[k] for k in scores) / used
    side = -1 if total < 0 else 1
    price, atr = float(x.Close), float(x.ATR)
    cost = .0039 if code.startswith("00") else .0059
    return {
        "code": code, "name": NAMES.get(code, code), "date": f"{d.index[-1]:%Y-%m-%d}",
        "price": round(price, 2), "score": round(total, 2), "coverage": round(used, 2),
        "verdict": "偏多" if total > .25 else "偏空" if total < -.25 else "中性觀望",
        "factors": {k: round(float(v), 2) for k, v in scores.items()},
        "ma20": float(x.MA20), "ma60": float(x.MA60), "rsi": float(x.RSI), "adx": float(x.ADX),
        "pct_b": float(x.PCT_B), "vr": float(x.VR), "high20": float(x.HIGH20), "low20": float(x.LOW20),
        "atr_pct": atr / price, "vol": float(d.Close.pct_change().tail(20).std() * 252 ** .5),
        "ret20": float(ret20), "rs": None if rs is None else float(rs),
        "flow_sum": None if flows is None else round(sum(flows)), "flow_date": flow_date,
        "turnover": float((d.Close * d.Volume).tail(20).mean()),
        "stop": round(price - side * 1.5 * atr, 2), "target": round(price + side * 2.5 * atr, 2),
        "side": "做多" if side > 0 else "做空", "backtest": backtest(d, f, side, cost),
        "notes": notes,
    }


def article(r):
    """把數據整理成約 400 字的趨勢分析。"""
    fac = r["factors"]
    word = lambda v: "偏多" if v > .2 else "偏空" if v < -.2 else "中性"
    trend = "站上" if r["price"] > r["ma20"] else "跌落"
    long_trend = "高於" if r["ma20"] > r["ma60"] else "低於"
    rsi = "進入過熱區" if r["rsi"] > 70 else "進入超賣區" if r["rsi"] < 30 else "位於中性區間"
    adx = "趨勢明確" if r["adx"] > 25 else "趨勢不明顯,容易來回震盪"
    vol = "放大" if r["vr"] > 1.2 else "萎縮" if r["vr"] < .8 else "持平"
    rs = "無法比較" if r["rs"] is None else f"{'領先' if r['rs'] > 0 else '落後'}大盤 {abs(r['rs']):.1%}"
    flow = "本次未取得法人資料" if r["flow_sum"] is None else \
        f"三大法人近五日合計{'買超' if r['flow_sum'] > 0 else '賣超'} {abs(r['flow_sum']):,} 張(截至 {r['flow_date']})"
    bt = r["backtest"]
    test = "歷史上類似訊號樣本太少,無法評估可靠度" if "勝率" not in bt else \
        f"歷史上類似訊號出現 {bt['次數']} 次,扣除成本後勝率 {bt['勝率']:.0%}、平均報酬 {bt['平均報酬']:+.2%}"
    if r["verdict"] == "中性觀望":
        plan = (f"操作上建議先觀望,帶量突破 {r['high20']:.2f} 再考慮偏多,"
                f"跌破 {r['low20']:.2f} 則轉為偏空看待。")
    elif bt.get("平均報酬", 0) <= 0:
        plan = (f"雖然分數{r['verdict']},但回測未顯示扣成本後有獲利優勢(或樣本不足),不建議只憑此訊號進場;"
                f"可觀察壓力 {r['high20']:.2f} 與支撐 {r['low20']:.2f} 是否被突破。")
    else:
        plan = (f"若依訊號{r['side']},可用 {r['stop']:.2f} 作為停損參考、{r['target']:.2f} 作為目標參考,"
                "並將單筆虧損控制在總資金的百分之一以內。")
    return (
        f"{r['name']}({r['code']})截至 {r['date']} 收盤 {r['price']:.2f} 元,綜合分數 {r['score']:+.2f},"
        f"判定為{r['verdict']}。趨勢面,股價{trend}二十日均線 {r['ma20']:.2f},月線{long_trend}季線,"
        f"ADX 為 {r['adx']:.0f},{adx}。動能面,RSI {r['rsi']:.0f} {rsi},動能因子{word(fac['動能'])};"
        f"成交量為均量的 {r['vr']:.2f} 倍,量能{vol}。近二十日漲跌 {r['ret20']:+.1%},{rs}。"
        f"籌碼面,{flow}。國際面{word(fac.get('國際', 0))},外電新聞{word(fac.get('新聞', 0))},"
        f"需留意晶片出口管制、利率與美股波動。風險面,年化波動率約 {r['vol']:.0%},"
        f"單日平均真實波幅約 {r['atr_pct']:.1%};近期壓力 {r['high20']:.2f},支撐 {r['low20']:.2f}。"
        f"{test}。{plan}本文由程式依公開資料自動產生,僅供研究,不構成投資建議。"
    )


def report(r):
    print(f"\n{'=' * 60}\n{r['name']} {r['code']}  {r['date']}  收盤 {r['price']}")
    print(f"總分 {r['score']:+.2f} → {r['verdict']}  (資料完整度 {r['coverage']:.0%})")
    print("因子: " + "  ".join(f"{k} {v:+.2f}" for k, v in r["factors"].items()))
    print("\n" + article(r))
    for k, v in r["notes"].items():
        if isinstance(v, str):
            print(f"[{k}] {v}")


def scan():
    rows = []
    for code in WATCHLIST:
        try:
            r = analyze(code, with_news=False)
            if r["turnover"] > 5e8:  # 只留日均成交值 5 億以上
                rows.append(r)
            print(f"  {code} {r['name']} {r['score']:+.2f}")
        except Exception as err:
            print(f"  {code} 略過: {err}")
    rows.sort(key=lambda r: r["score"])
    longs = [r for r in rows[::-1] if r["score"] > .25][:3]
    shorts = [r for r in rows if r["score"] < -.25][:3]
    for title, group in (("做多候選", longs), ("做空候選(須確認可融券/借券)", shorts)):
        print(f"\n### {title}: " + ("今天沒有達標的股票" if not group else ""))
        for r in group:
            report(r)
    return longs + shorts


def main():
    args = sys.argv[1:]
    if args == ["--scan"]:
        results = scan()
    else:
        results = []
        for code in args or DEFAULT:
            try:
                results.append(analyze(code))
                report(results[-1])
            except Exception as err:
                print(f"{code} 分析失敗: {err}")
    if results and "新聞" in results[0]["notes"] and isinstance(results[0]["notes"]["新聞"], list):
        print("\n重點外電:")
        for n in results[0]["notes"]["新聞"]:
            print(f"  {'▲' if n['tone'] > 0 else '▼' if n['tone'] < 0 else '・'} [{n['source']}] {n['title']}\n    {n['link']}")
    out = {"generated": datetime.now().isoformat(timespec="seconds"),
           "results": [{**r, "article": article(r)} for r in results]}
    with open("report.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("\n已寫入 report.json")


if __name__ == "__main__":
    main()
