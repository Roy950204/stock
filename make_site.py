"""執行分析並產生網頁 site/index.html。"""
import html
import os
import sys
from datetime import datetime, timedelta, timezone

import stock_pro as sp

CSS = """:root{color-scheme:light dark}
body{font-family:sans-serif;max-width:760px;margin:auto;padding:16px;line-height:1.8}
section{border:1px solid #8886;border-radius:10px;padding:0 16px;margin:16px 0}
a{overflow-wrap:anywhere}"""


def card(r):
    factors = "　".join(f"{k} {v:+.2f}" for k, v in r["factors"].items())
    return (f"<section><h3>{html.escape(r['name'])} {r['code']}｜{r['verdict']} {r['score']:+.2f}</h3>"
            f"<p><small>{factors}</small></p><p>{html.escape(sp.article(r))}</p></section>")


def safe(code):
    try:
        return sp.analyze(code)
    except Exception as err:
        print(f"{code} 失敗: {err}")


def main():
    main_results = [r for r in map(safe, sp.DEFAULT) if r]
    if not main_results:
        sys.exit("全部分析失敗,保留上一版網頁")
    picks = sp.scan()
    now = datetime.now(timezone(timedelta(hours=8)))
    body = [f"<h1>短線趨勢分析</h1><p>更新時間 {now:%Y-%m-%d %H:%M} (台灣時間)</p>"]
    body += ["<h2>固定追蹤</h2>"] + [card(r) for r in main_results]
    body += ["<h2>掃描候選</h2>"] + ([card(r) for r in picks] or ["<p>今天沒有達標的股票</p>"])
    news = main_results[0]["notes"].get("新聞")
    if isinstance(news, list):
        items = "".join(f"<li><a href='{html.escape(n['link'])}'>{html.escape(n['title'])}</a></li>" for n in news)
        body.append(f"<h2>重點外電</h2><ul>{items}</ul>")
    if sp.FAILED:
        body.append(f"<p>本次抓取失敗的新聞來源: {'、'.join(sp.FAILED)}</p>")
    body.append("<p><small>程式自動產生,僅供研究,不構成投資建議。</small></p>")
    os.makedirs("site", exist_ok=True)
    with open("site/index.html", "w", encoding="utf-8") as fh:
        fh.write("<!doctype html><html lang='zh-Hant'><meta charset='utf-8'>"
                 "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                 f"<title>短線趨勢分析</title><style>{CSS}</style>{''.join(body)}")


if __name__ == "__main__":
    main()
