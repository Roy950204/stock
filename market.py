"""台股夜盤與美股總覽(附白話講解)。"""
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd
import requests

import stock_pro as sp

US = [("道瓊", "^DJI", "傳產與大型藍籌"), ("S&P500", "^GSPC", "美股整體"), ("那斯達克", "^IXIC", "科技股"),
      ("費城半導體", "^SOX", "台股電子權值股最相關"), ("台積電ADR", "TSM", "影響台積電與大盤開盤"),
      ("輝達", "NVDA", "AI 供應鏈風向"), ("那指期貨", "NQ=F", "即時的美股情緒"), ("VIX", "^VIX", "上升代表市場恐慌")]


@lru_cache(maxsize=None)
def night():
    """最新一盤台指期夜盤(近月):(歸屬交易日, 收盤, 漲跌%)。"""
    r = requests.get("https://api.finmindtrade.com/api/v4/data", timeout=15, params={
        "dataset": "TaiwanFuturesDaily", "data_id": "TX", "start_date": str(date.today() - timedelta(days=10))})
    r.raise_for_status()
    d = pd.DataFrame(r.json()["data"])
    d = d[(d.trading_session == "after_market") & (d.contract_date.astype(str).str.len() == 6)]
    last = d[d.date == d.date.max()].sort_values("volume").iloc[-1]
    return last.date, float(last.close), float(last.spread_per)


def size(x):
    word = "大漲" if x > 1.5 else "上漲" if x > .3 else "大跌" if x < -1.5 else "下跌" if x < -.3 else "持平"
    return word, "up" if x > .3 else "down" if x < -.3 else "flat"


def panel():
    rows, got = "", {}
    for name, symbol, why in US:
        try:
            c = sp.history(symbol, "10d").Close.dropna()
            x = (c.iloc[-1] / c.iloc[-2] - 1) * 100
        except Exception:
            continue
        got[symbol] = x
        color = size(-x if symbol == "^VIX" else x)[1]
        rows += (f"<tr><td>{name}<div class='sub'>{why}</div></td><td>{c.iloc[-1]:,.2f}</td>"
                 f"<td class='{color}'>{x:+.2f}%<div class='sub'>{c.index[-1]:%m/%d}</div></td></tr>")
    talk = []
    try:
        day, close, x = night()
        last = str(sp.history("^TWII").Close.dropna().index[-1].date())
        note = ("是今天日盤之後的新訊號。" if day > last else
                "屬於舊資料,日盤已反映,不計入評分;新一盤要等清晨收盤後更新。")
        talk.append(f"台指期夜盤(歸屬 {day})收 {close:,.0f},{size(x)[0]} {x:+.2f}%,{note}")
    except Exception as err:
        print(f"夜盤取得失敗: {err}")
        talk.append("本次取不到台指期夜盤資料。")
    if "^SOX" in got and "^IXIC" in got:
        gap = got["^SOX"] - got["^IXIC"]
        talk.append(f"費半{size(got['^SOX'])[0]}、那斯達克{size(got['^IXIC'])[0]},半導體"
                    + ("強於科技股整體,有利電子權值股。" if gap > .5 else
                       "弱於科技股整體,電子權值股開盤壓力較大。" if gap < -.5 else "和科技股整體同步。"))
    if got.get("^VIX", 0) > 8:
        talk.append("VIX 明顯上升,避險情緒升溫,當沖部位宜縮小。")
    return (f"<h2>夜盤與美股</h2><div class='card'>{''.join(f'<p>{t}</p>' for t in talk)}"
            f"<table>{rows}</table></div>")
