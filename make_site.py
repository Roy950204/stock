"""執行分析並產生網頁 site/index.html(簡約版)。"""
import html
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import current
import forecast
import market
import ml
import newsdesk
import stock_pro as sp
import tracker
import vol

sp.news = newsdesk.news  # 改用全球新聞台

LOG = {}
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
.tabs>input{display:none}.tabs>label{display:inline-block;padding:6px 16px;margin:12px 6px 0 0;border:1px solid var(--line);border-radius:20px;cursor:pointer}
#t1:checked+label,#t2:checked+label{background:var(--ink);color:var(--bg)}.panel{display:none}
#t1:checked~#p1,#t2:checked~#p2{display:block}
a{color:inherit}svg{width:100%;height:auto}details{margin-top:8px}summary{cursor:pointer;color:var(--sub)}"""


def tone(r):
    return {"偏多": "up", "偏空": "down"}.get(r["verdict"], "flat")


def chart(close):
    v = list(close.tail(60))
    lo, hi = min(v), max(v)
    pts = " ".join(f"{i / (len(v) - 1) * 620 + 5:.1f},{110 - (x - lo) / (hi - lo or 1) * 90:.1f}"
                   for i, x in enumerate(v))
    label = "fill='var(--sub)' font-size='11'"
    return (f"<div class='sub'>近60日收盤</div><svg viewBox='0 0 630 130'>"
            f"<polyline points='{pts}' fill='none' stroke='var(--ink)' stroke-width='2'/>"
            f"<text x='5' y='12' {label}>{hi:.2f}</text><text x='5' y='127' {label}>{lo:.2f}</text></svg>")


def outlook(r):
    """下一交易日逐時三情境。"""
    try:
        m = forecast.predict(r["code"], r["atr_pct"] * CAPTURE)
    except Exception as err:
        return f"<p class='sub'>無法推估逐時走勢: {html.escape(str(err))}</p>"
    total, rows_now, news_heads = current.adjust(r, m, LOG)
    ml_result, ml_html = ml.card(r["code"])
    m["ml"] = ml_result and ml_result["action"]
    tracker.record(LOG, r["code"], r["name"], r["date"], m)
    p = r["price"]
    every = [p * (1 + x) for sc in m["scenes"] for x in sc["path"]] + [p]
    lo, hi = min(every), max(every)
    y = lambda x: 180 - (x - lo) / (hi - lo or 1) * 160
    color = {"上漲": "var(--up)", "盤整": "var(--sub)", "下跌": "var(--down)"}
    best = max(m["scenes"], key=lambda sc: sc["prob"])
    svg = f"<line x1='20' x2='610' y1='{y(p):.1f}' y2='{y(p):.1f}' stroke='var(--line)'/>"
    for sc in m["scenes"]:
        pts = " ".join(f"{20 + i * 118},{y(p * (1 + x)):.1f}" for i, x in enumerate(sc["path"]))
        svg += (f"<polyline points='{pts}' fill='none' stroke='{color[sc['name']]}' "
                f"stroke-width='{4 if sc is best else 1.5}'/>")
    svg += "".join(f"<text x='{20 + i * 118}' y='198' text-anchor='middle' fill='var(--sub)' "
                   f"font-size='11'>{t}</text>" for i, t in enumerate(forecast.TIMES))
    heads = "".join(f"<th>{sc['name']} {sc['prob']:.0%}</th>" for sc in m["scenes"])
    rows = "".join(f"<tr><td>{t}</td>" + "".join(f"<td>{p * (1 + sc['path'][i]):.2f}</td>" for sc in m["scenes"])
                   + "</tr>" for i, t in enumerate(forecast.TIMES))
    edge = "略優於亂猜多數方向" if m["acc"] > m["base"] + .03 else "沒有明顯優勢,僅供參考"
    mark = lambda v: "—" if v is None else "<span class='up'>偏多</span>" if v > .15 else "<span class='down'>偏空</span>" if v < -.15 else "中性"
    proof = "".join(f"<tr><td>{a}</td><td class='sub'>{html.escape(b)}</td><td>{mark(v)}</td></tr>" for a, b, v in rows_now)
    links = "".join(f"<li><a href='{html.escape(e.link)}'>{html.escape(e.title)}</a></li>" for e in news_heads)
    now_html = f"<p><b>當前條件 {total:+.2f}</b></p><table>{proof}</table><ul class='sub'>{links}</ul>"
    votes = [1 if r["score"] > .25 else -1 if r["score"] < -.25 else 0,
             {"上漲": 1, "下跌": -1}.get(best["name"], 0),
             {"做多": 1, "做空": -1}.get(ml_result and ml_result["action"], 0)]
    r["go"] = abs(sum(votes)) == 3
    verdict = ("三項一致偏多" if sum(votes) == 3 else "三項一致偏空" if sum(votes) == -3 else "訊號分歧,建議觀望")
    word = {1: "偏多", 0: "中性/不進場", -1: "偏空"}
    when = ml_result["target"] if ml_result else "下一交易日"
    summary = (f"<p><span class='sub'>適用日期:{when}(下一個交易日),不是盤中即時建議</span><br><span class='big'>{verdict}</span><br><span class='sub'>多因子 {word[votes[0]]}｜"
               f"相似日 {word[votes[1]]}｜機器學習 {word[votes[2]]}</span></p>")
    return summary + ml_html + now_html + (f"<p><b>下一交易日:最可能「{best['name']}」({best['prob']:.0%})</b></p>"
            f"<svg viewBox='0 0 630 204'>{svg}<text x='20' y='12' fill='var(--sub)' font-size='11'>{hi:.2f}</text>"
            f"<text x='20' y='184' fill='var(--sub)' font-size='11'>{lo:.2f}</text></svg>"
            f"<table><tr><th>時間</th>{heads}</tr>{rows}</table>"
            f"<p>開盤進場,歷史相似日達到當沖目標的比例:<span class='up'>做多 {m['long']:.0%}</span>、"
            f"<span class='down'>做空 {m['short']:.0%}</span></p>"
            f"<p class='sub'>取最像的 {m['k']} 天;權重最高:{m['top']}。近 {m['tests']} 日方向命中 "
            f"{m['acc']:.0%}(全猜同一方向 {m['base']:.0%}),{edge}。</p>")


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


def wait_box(r):
    return f"<details><summary>下一交易日訊號未一致,不建議當沖(仍要看試算請展開)</summary>{day_trade(r)}</details>"


def card(r):
    close = sp.load_price(r["code"]).Close
    change = close.iloc[-1] / close.iloc[-2] - 1
    bt = r["backtest"]
    test = f"{bt['勝率']:.0%} / {bt['平均報酬']:+.2%}" if "勝率" in bt else "樣本不足"
    warn = "" if bt.get("平均報酬", 0) > 0 else "<p class='sub'>⚠ 回測沒有獲利優勢,不建議只憑訊號進場。</p>"
    factors = "　".join(f"{k} {v:+.1f}" for k, v in r["factors"].items())
    vol20 = sp.load_price(r["code"]).Volume.tail(20).mean() / 1000
    return (f"<div class='card' id='s{r['code']}' data-hi='{r['high20']}' data-lo='{r['low20']}' data-vol='{vol20:.0f}'><div class='row'><b>{html.escape(r['name'])} "
            f"<span class='sub'>{r['code']}｜{r['date']}</span></b>"
            f"<b class='{tone(r)}'>{r['verdict']} {r['score']:+.2f}</b></div>"
            f"<div><span class='big'>{r['price']:.2f}</span> "
            f"<span class='{'up' if change > 0 else 'down'}'>{change:+.2%}</span></div>"
            f"{outlook(r)}{chart(close)}<div class='grid'>"
            f"<div><span class='sub'>支撐</span><b>{r['low20']:.2f}</b></div>"
            f"<div><span class='sub'>壓力</span><b>{r['high20']:.2f}</b></div>"
            f"<div><span class='sub'>回測勝率/均報酬</span><b>{test}</b></div></div>"
            f"{warn}{vol.line(r["code"])}{day_trade(r) if r.get("go") else wait_box(r)}<details><summary>完整分析</summary><p class='sub'>{factors}</p>"
            f"<p>{html.escape(sp.article(r))}</p></details></div>")


def safe(code):
    try:
        return sp.analyze(code)
    except Exception as err:
        print(f"{code} 失敗: {err}")


# 即時報價網址放在 live_url.txt,之後更新程式不用重貼
LIVE_URL = open("live_url.txt", encoding="utf-8").read().strip() if os.path.exists("live_url.txt") else ""

LIVE_JS = """<script>
const URL_ = "__URL__";
const cards = [...document.querySelectorAll('.card[id^=s]')];
const boxes = cards.map(c => { const d = document.createElement('p'); d.textContent = '即時報價讀取中…';
  c.children[1].after(d); return d; });
async function live() {
  try {
    const j = await (await fetch(URL_ + '?codes=' + cards.map(c => c.id.slice(1)).join(','))).json();
    cards.forEach((c, i) => {
      const q = j.msgArray.find(x => x.c === c.id.slice(1));
      if (!q) { boxes[i].textContent = '查無即時報價'; return; }
      const last = parseFloat(q.z), bid = parseFloat(q.b), ask = parseFloat(q.a), prev = parseFloat(q.y);
      const p = last || bid || ask;
      if (!p) { boxes[i].textContent = '目前沒有成交價'; return; }
      const chg = (p / prev - 1) * 100;
      const o = parseFloat(q.o), hi = parseFloat(q.h), lo = parseFloat(q.l), vol = parseFloat(q.v), e = c.dataset;
      const notes = [];
      if (o) {
        const gap = (o / prev - 1) * 100, run = (p / o - 1) * 100;
        notes.push('開盤' + (gap > 0.5 ? '跳高' : gap < -0.5 ? '跳低' : '平盤附近') + ' ' + gap.toFixed(2) + '%');
        notes.push('開盤後' + (run > 0.5 ? '走強' : run < -0.5 ? '走弱' : '震盪') + ' ' + run.toFixed(2) + '%');
      }
      if (hi > lo) notes.push('位於今日區間 ' + Math.round((p - lo) / (hi - lo) * 100) + '%');
      if (p > +e.hi) notes.push('突破 20 日壓力'); if (p < +e.lo) notes.push('跌破 20 日支撐');
      if (vol && +e.vol) notes.push('成交量已達 20 日均量 ' + Math.round(vol / e.vol * 100) + '%');
      const today = '<br><b>今日盤中</b> <span class="sub">' + notes.join('｜') + '</span>';
      boxes[i].innerHTML = '即時 <b class="big ' + (chg > 0 ? 'up' : chg < 0 ? 'down' : 'flat') + '">' + p.toFixed(2)
        + '</b> ' + chg.toFixed(2) + '% <span class="sub">' + q.d + ' ' + q.t + (last ? '' : '(最佳買賣價)') + '</span>' + today;
    });
  } catch (e) { boxes.forEach(b => b.textContent = '即時報價暫時取不到'); }
}
live();
setInterval(() => { if (!document.hidden) live(); }, 30000);
</script>"""


def main():
    LOG.update(tracker.load())
    tracker.settle(LOG)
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
            "<div class='sub'>逐時走勢取自歷史相似日;機率已依當前法人、籌碼、新聞與指標調整。</div>",
            market.panel(), "<h2>固定追蹤</h2>", *map(card, fixed),
            "<h2>掃描候選</h2>", *(map(card, picks) if picks else ["<p>今天沒有達標的股票</p>"])]
    body.append(newsdesk.panel())
    failed = getattr(sp, "FAILED", None)
    if failed:
        body.append(f"<p class='sub'>抓取失敗的新聞來源: {'、'.join(failed)}</p>")
    body.append("<p class='sub'>僅供研究,不構成投資建議。</p>")
    head, rest = body[0], "".join(body[1:])
    body = [head, "<div class='tabs'><input type='radio' name='t' id='t1' checked><label for='t1'>今日分析</label>"
            "<input type='radio' name='t' id='t2'><label for='t2'>準度檢討</label>",
            f"<div class='panel' id='p1'>{rest}</div><div class='panel' id='p2'>{vol.report()}{ml.report()}{tracker.panel(LOG)}{tracker.weights_table(LOG)}</div></div>"]
    os.makedirs("site", exist_ok=True)
    tracker.save(LOG)
    if LIVE_URL:
        body.append(LIVE_JS.replace("__URL__", LIVE_URL))
    with open("site/index.html", "w", encoding="utf-8") as fh:
        fh.write("<!doctype html><html lang='zh-Hant'><meta charset='utf-8'>"
                 "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                 f"<title>短線趨勢</title><style>{CSS}</style>{''.join(body)}")


if __name__ == "__main__":
    main()
