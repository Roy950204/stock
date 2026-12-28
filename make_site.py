"""執行分析並產生網頁 site/index.html(簡約版)。"""
import html
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import stock_pro as sp

GOAL, CAPTURE = 2000, 0.5  # 目標獲利(元);假設一天吃到 0.5 倍 ATR
CSS = """:root{color-scheme:light dark;--bg:#f6f6f4;--card:#fff;--ink:#1c1c1c;--sub:#777;--line:#e5e5e2;--up:#d0342c;--down:#178a50}
@media(prefers-color-scheme:dark){:root{--bg:#111;--card:#1a1a1a;--ink:#eee;--sub:#999;--line:#2e2e2e;--up:#ff6b61;--down:#43c583}}
body{margin:0 auto;max-width:720px;padding:20px 14px;background:var(--bg);color:var(--ink);font:15px/1.7 system-ui,sans-serif}
h1{font-size:22px;margin:0}h2{font-size:14px;color:var(--sub);margin:28px 0 8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin:12px 0}
.row{display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap}
.big{font-size:26px;font-weight:600}.sub{color:var(--sub);font-size:12px}.up{color:var(--up)}.down{color:var(--down)}.flat{color:var(--sub)}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0}
.grid div{border-top:2px solid var(--line);padding-top:4px}.grid b{display:block;font-size:17px}
table{width:100%;border-collapse:collapse}td{padding:8px 4px;border-bottom:1px solid var(--line)}
a{color:inherit}svg{width:100%;height:auto}details{margin-top:8px}summary{cursor:pointer;color:var(--sub)}"""


def tone(r):
    return {"偏多": "up", "偏空": "down"}.get(r["verdict"], "flat")


def scenarios(r, days=5):
    """依分數與 ATR 推估三條路徑(統計區間,不是預測)。"""
    p, a = r["price"], r["atr_pct"]
    paths = {"樂觀": [], "基準": [], "悲觀": []}
    for t in range(days + 1):
        base = p * (1 + r["score"] * 0.3 * a * t)
        band = p * a * math.sqrt(t) * 0.8
        for name, value in (("樂觀", base + band), ("基準", base), ("悲觀", base - band)):
            paths[name].append(value)
    return paths


def chart(close, paths):
    hist = list(close.tail(60))
    values = hist + [v for path in paths.values() for v in path]
    lo, hi = min(values), max(values)
    n = len(hist) + 4

    def line(data, start, color, dash=""):
        pts = " ".join(f"{(start + i) / n * 620 + 5:.1f},{180 - (v - lo) / (hi - lo or 1) * 160:.1f}"
                       for i, v in enumerate(data))
        return f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2' stroke-dasharray='{dash}'/>"

    svg = line(hist, 0, "var(--ink)")
    for name, color in (("樂觀", "var(--up)"), ("基準", "var(--sub)"), ("悲觀", "var(--down)")):
        svg += line(paths[name], len(hist) - 1, color, "5 4")
    label = "fill='var(--sub)' font-size='11'"
    return (f"<svg viewBox='0 0 630 200'>{svg}<text x='5' y='12' {label}>{hi:.2f}</text>"
            f"<text x='5' y='197' {label}>{lo:.2f}</text>"
            f"<text x='625' y='197' text-anchor='end' {label}>近60日 ｜ 未來5日</text></svg>")


def day_trade(r):
    """當沖賺 GOAL 元需要幾張(手續費未折扣)。"""
    p, move = r["price"], r["price"] * r["atr_pct"] * CAPTURE
    cost = p * (0.00385 if r["code"].startswith("00") else 0.00435)
    net = (move - cost) * 1000
    if net <= 0:
        return "<p class='sub'>波動太小,扣成本後當沖不划算。</p>"
    lots = math.ceil(GOAL / net)
    loss = lots * (move + cost) * 1000
    return (f"<p><b>當沖賺 {GOAL:,} 元需要 {lots} 張</b>(部位約 {lots * p * 1000 / 10000:,.1f} 萬元)<br>"
            f"<span class='up'>做多:{p:.2f} 買,{p + move:.2f} 賣</span><br>"
            f"<span class='down'>做空:{p:.2f} 賣,{p - move:.2f} 回補</span><br>"
            f"<span class='sub'>方向做反同樣幅度,約虧 {loss:,.0f} 元。價格以前收盤試算,不保證成交或獲利。</span></p>")


def card(r):
    close = sp.load_price(r["code"]).Close
    paths = scenarios(r)
    change = close.iloc[-1] / close.iloc[-2] - 1
    bt = r["backtest"]
    test = f"{bt['勝率']:.0%} / {bt['平均報酬']:+.2%}" if "勝率" in bt else "樣本不足"
    warn = "" if bt.get("平均報酬", 0) > 0 else "<p class='sub'>⚠ 回測沒有獲利優勢,不建議只憑訊號進場。</p>"
    ends = "".join(f"<div><span class='sub'>5日{k}</span><b>{v[-1]:.2f}</b></div>" for k, v in paths.items())
    factors = "　".join(f"{k} {v:+.1f}" for k, v in r["factors"].items())
    return (f"<div class='card' id='s{r['code']}'><div class='row'><b>{html.escape(r['name'])} "
            f"<span class='sub'>{r['code']}｜{r['date']}</span></b>"
            f"<b class='{tone(r)}'>{r['verdict']} {r['score']:+.2f}</b></div>"
            f"<div><span class='big'>{r['price']:.2f}</span> "
            f"<span class='{'up' if change > 0 else 'down'}'>{change:+.2%}</span></div>"
            f"{chart(close, paths)}<div class='grid'>{ends}"
            f"<div><span class='sub'>支撐</span><b>{r['low20']:.2f}</b></div>"
            f"<div><span class='sub'>壓力</span><b>{r['high20']:.2f}</b></div>"
            f"<div><span class='sub'>回測勝率/均報酬</span><b>{test}</b></div></div>"
            f"{warn}{day_trade(r)}<details><summary>完整分析</summary><p class='sub'>{factors}</p>"
            f"<p>{html.escape(sp.article(r))}</p></details></div>")


def safe(code):
    try:
        return sp.analyze(code)
    except Exception as err:
        print(f"{code} 失敗: {err}")


def main():
    fixed = [r for r in map(safe, sp.DEFAULT) if r]
    if not fixed:
        sys.exit("全部分析失敗,保留上一版網頁")
    picks = [r for r in sp.scan() if r["code"] not in sp.DEFAULT]
    now = datetime.now(timezone(timedelta(hours=8)))
    overview = "".join(
        f"<tr><td><a href='#s{r['code']}'>{html.escape(r['name'])}</a></td><td>{r['price']:.2f}</td>"
        f"<td class='{tone(r)}'>{r['verdict']}</td><td class='{tone(r)}'>{r['score']:+.2f}</td></tr>"
        for r in fixed + picks)
    body = [f"<h1>短線趨勢</h1><div class='sub'>更新 {now:%m/%d %H:%M}</div>",
            f"<div class='card'><table>{overview}</table></div>",
            "<div class='sub'>虛線是依分數與波動推估的三種情境,不是價格預測。</div>",
            "<h2>固定追蹤</h2>", *map(card, fixed),
            "<h2>掃描候選</h2>", *(map(card, picks) if picks else ["<p>今天沒有達標的股票</p>"])]
    news = fixed[0]["notes"].get("新聞")
    if isinstance(news, list):
        items = "".join(f"<li><a href='{html.escape(x['link'])}'>{html.escape(x['title'])}</a></li>" for x in news)
        body.append(f"<div class='card'><details><summary>重點外電</summary><ul>{items}</ul></details></div>")
    failed = getattr(sp, "FAILED", None)
    if failed:
        body.append(f"<p class='sub'>抓取失敗的新聞來源: {'、'.join(failed)}</p>")
    body.append("<p class='sub'>僅供研究,不構成投資建議。</p>")
    os.makedirs("site", exist_ok=True)
    with open("site/index.html", "w", encoding="utf-8") as fh:
        fh.write("<!doctype html><html lang='zh-Hant'><meta charset='utf-8'>"
                 "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                 f"<title>短線趨勢</title><style>{CSS}</style>{''.join(body)}")


if __name__ == "__main__":
    main()
