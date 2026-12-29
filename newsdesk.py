"""全球新聞台:按洲別蒐集權威媒體與分析文章(依標題判讀)。"""
import calendar
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from urllib.parse import quote

import feedparser
import requests

import stock_pro as sp

MARKET = "(stocks OR economy OR semiconductor OR trade OR Fed OR AI)"
SOURCES = {  # 洲別: {媒體: 網域}
    "北美": {"Reuters": "reuters.com", "AP": "apnews.com", "CNBC": "cnbc.com",
           "MarketWatch": "marketwatch.com", "Bloomberg": "bloomberg.com"},
    "歐洲": {"BBC": "bbc.com", "FT": "ft.com", "Guardian": "theguardian.com", "DW": "dw.com"},
    "亞洲": {"Nikkei Asia": "asia.nikkei.com", "SCMP": "scmp.com", "Focus Taiwan": "focustaiwan.tw",
           "Yonhap": "en.yna.co.kr"},
    "中東": {"Al Jazeera": "aljazeera.com"},
    "非洲": {"BusinessDay": "businessday.co.za", "AllAfrica": "allafrica.com"},
    "大洋洲": {"ABC Australia": "abc.net.au"},
    "南美": {"MercoPress": "en.mercopress.com", "BA Times": "batimes.com.ar"},
}
ANALYSIS = ["semiconductor outlook analysis", "Taiwan stocks analysis", "AI chip demand forecast",
            "Federal Reserve outlook analysis", "global markets week ahead"]


def fetch(job):
    region, source, query = job
    url = "https://news.google.com/rss/search?hl=en-US&gl=US&ceid=US:en&q=" + quote(query)
    for _ in range(2):
        try:
            r = requests.get(url, timeout=15, headers=sp.UA)
            r.raise_for_status()
            break
        except requests.RequestException:
            time.sleep(3)
    else:
        sp.FAILED.append(source)
        return []
    out = []
    for e in feedparser.parse(r.content).entries:
        pub = e.get("published_parsed")
        age_limit = 7 if region == "分析文章" else 3
        if not pub or time.time() - calendar.timegm(pub) > age_limit * 86400:
            continue
        title = e.get("title", "")
        summary = re.sub("<[^>]+>", " ", html.unescape(e.get("summary", "")))
        text = title if title[:30] in summary else f"{title} {summary}"
        tone = len(list(re.finditer(rf"\b({sp.POS})\b", text, re.I))) - \
            len(list(re.finditer(rf"\b({sp.NEG})\b", text, re.I)))
        out.append({"region": region, "source": source, "title": title, "link": e.get("link", ""),
                    "tone": (tone > 0) - (tone < 0), "time": calendar.timegm(pub),
                    "weight": 3 if re.search(rf"\b({sp.MAJOR})\b", text, re.I) else 1})
    return sorted(out, key=lambda i: (i["weight"], i["time"]), reverse=True)[:8]


@lru_cache(maxsize=None)
def collect():
    jobs = [(region, name, f"{MARKET} site:{site} when:3d")
            for region, group in SOURCES.items() for name, site in group.items()]
    jobs += [("分析文章", q, f"{q} when:7d") for q in ANALYSIS]
    with ThreadPoolExecutor(6) as pool:
        batches = list(pool.map(fetch, jobs))
    items, seen = [], set()
    for item in (i for batch in batches for i in batch):
        key = re.sub(r"\W", "", item["title"].rsplit(" - ", 1)[0].lower())
        if key not in seen:
            seen.add(key)
            items.append(item)
    return items


def region_scores(items):
    out = {}
    for region in [*SOURCES, "分析文章"]:
        group = [i for i in items if i["region"] == region]
        if group:
            total = sum(i["weight"] for i in group if i["tone"])
            out[region] = (sp.clip(sum(i["tone"] * i["weight"] for i in group) / max(total, 5)), len(group))
    return out


@lru_cache(maxsize=None)
def news():
    """取代 stock_pro.news:各區域分開計分再平均,避免單一地區主導。"""
    items = collect()
    if not items:
        raise RuntimeError("抓不到新聞")
    scores = region_scores(items)
    top = sorted(items, key=lambda i: (abs(i["tone"]) * i["weight"], i["time"]), reverse=True)[:6]
    return sum(s for s, _ in scores.values()) / len(scores), top


def panel():
    items = collect()
    scores = region_scores(items)
    rows = "".join(f"<tr><td>{k}</td><td>{n} 則</td><td class='{'up' if s > .15 else 'down' if s < -.15 else 'flat'}'>"
                   f"{s:+.2f}</td></tr>" for k, (s, n) in scores.items())
    lists = ""
    for region in scores:
        links = "".join(
            f"<li>{'▲' if i['tone'] > 0 else '▼' if i['tone'] < 0 else '・'} "
            f"<a href='{html.escape(i['link'])}'>{html.escape(i['title'])}</a></li>"
            for i in items if i["region"] == region)
        lists += f"<details><summary>{region}</summary><ul>{links}</ul></details>"
    warn = "" if len(items) >= 50 else "<p>⚠ 本次不足 50 則,新聞分數參考性較低。</p>"
    return (f"<h2>全球新聞</h2><div class='card'><p>本次蒐集 <b>{len(items)}</b> 則"
            f"(只判讀標題,非全文)</p>{warn}<table>{rows}</table>{lists}</div>")
