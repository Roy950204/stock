"""記錄每次預測、對照實際走勢,產生「準度檢討」分頁。歷史存在網站上的 history.json。"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import current
import forecast

TW = timezone(timedelta(hours=8))


def load():
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not repo:
        return {}
    owner, name = repo.split("/")
    r = requests.get(f"https://{owner.lower()}.github.io/{name}/history.json",
                     params={"t": datetime.now().timestamp()}, timeout=20)
    if r.status_code == 404:  # 第一次執行
        return {}
    if r.status_code != 200:
        sys.exit("讀不到預測紀錄,保留上一版網頁以免紀錄遺失")
    return r.json()


def record(log, code, name, basis, model):
    """只記錄開盤前做出的預測,避免事後諸葛。"""
    now = datetime.now(TW).replace(tzinfo=None)
    day = np.datetime64(basis)
    deadline = pd.Timestamp(np.busday_offset(day, 1, roll="backward")) + pd.Timedelta(hours=9)
    if not pd.Timestamp(basis) + pd.Timedelta(hours=13, minutes=45) <= now < deadline:
        return
    ret = pd.Series([v[0][-1] for v in forecast.hourly(code).values()])
    best = max(model["scenes"], key=lambda s: s["prob"])
    log[f"{code}|{basis}"] = {
        "analog": model.get("analog"), "ml": model.get("ml"), "factors": model.get("factors"),
        "analog_probs": model.get("analog_probs"), "code": code, "name": name, "basis": basis, "best": best["name"], "prob": best["prob"],
        "path": [float(x) for x in best["path"]], "band": max(float(ret.std()) * .35, .003)}


def settle(log):
    now = datetime.now(TW)
    for item in log.values():
        if "actual" in item:
            continue
        try:
            paths = forecast.hourly(item["code"])
        except Exception as err:
            print(f"{item['code']} 對答案失敗: {err}")
            continue
        later = sorted(d for d in paths if d > pd.Timestamp(item["basis"]))
        if not later:
            continue
        day = later[0].date()
        if day == now.date() and (now.hour, now.minute) < (13, 45):
            continue
        item["actual"] = [float(x) for x in paths[later[0]][0]]
        item["day"] = str(day)


def cls(x, band):
    return "上漲" if x > band else "下跌" if x < -band else "盤整"


def panel(log):
    done = sorted((v for v in log.values() if "actual" in v), key=lambda v: v["day"], reverse=True)
    wait = len(log) - len(done)
    if not done:
        return f"<div class='card'><p>已記錄 {wait} 筆預測,下一個交易日收盤後開始對答案。</p></div>"
    real = [cls(v["actual"][-1], v["band"]) for v in done]
    hits = [v["best"] == r for v, r in zip(done, real)]
    n, acc = len(done), float(np.mean(hits))
    conf = float(np.mean([v["prob"] for v in done]))
    base = max(real.count(k) for k in ("上漲", "盤整", "下跌")) / n
    err = np.array([np.abs(np.array(v["path"]) - v["actual"]) for v in done])
    flat = float(np.mean([np.abs(v["actual"]) for v in done]))
    model_err = float(err.mean())

    tips = []
    if n < 60:
        tips.append(f"目前只有 {n} 筆,且同一天的股票常同漲同跌,累積到 60 筆以上再下結論。")
    else:
        if acc <= base + .03:
            tips.append("情境命中沒有贏過「永遠猜最常見結果」,不要依此下單;可加入法人、台指期等新指標。")
        if model_err >= flat:
            tips.append("逐時折線的誤差不比「假設價格不動」小,折線沒有參考價值。")
        if conf - acc > .1:
            tips.append("模型過度自信(標示機率高於實際命中),應下調機率或提高進場門檻。")
        guess_up = sum(v["best"] == "上漲" for v in done) / n
        if abs(guess_up - real.count("上漲") / n) > .15:
            tips.append("預測上漲的比例和實際差距大,模型有方向偏誤,可縮短歷史取樣期間。")
        if not tips:
            tips.append("目前勝過基準,維持設定、繼續累積,暫時不要調參數以免過度擬合。")

    pair = [(v["best"] == r, v["analog"] == r) for v, r in zip(done, real) if v.get("analog")]
    if pair:
        new, old = np.mean(pair, axis=0)
        tips.append(f"加入當前條件後命中 {new:.0%},只用歷史相似日 {old:.0%}(共 {len(pair)} 筆);"
                    + ("調整有幫助。" if new > old else "調整尚未帶來改善。"))

    trades = [(1 if v["ml"] == "做多" else -1) * ((1 + v["actual"][-1]) / (1 + v["actual"][0]) - 1)
              - (.00385 if v["code"].startswith("00") else .00435) for v in done if v.get("ml") in ("做多", "做空")]
    if trades:
        tips.append(f"機器學習實際訊號 {len(trades)} 筆,扣成本後平均 {np.mean(trades):+.2%}。")

    by = {}
    for v, h in zip(done, hits):
        by.setdefault(v["name"], []).append(h)
    stocks = "".join(f"<tr><td>{k}</td><td>{np.mean(h):.0%}</td><td>{len(h)} 筆</td></tr>"
                     for k, h in sorted(by.items(), key=lambda kv: -np.mean(kv[1])))
    hours = "".join(f"<tr><td>{t}</td><td>{e:.2%}</td></tr>" for t, e in zip(forecast.TIMES, err.mean(axis=0)))
    rows = "".join(
        f"<tr><td>{v['day'][5:]}</td><td>{v['name']}</td><td>{v['best']}</td><td>{r} {v['actual'][-1]:+.1%}</td>"
        f"<td>{'✓' if h else '✗'}</td></tr>" for v, r, h in list(zip(done, real, hits))[:40])
    return (
        f"<div class='card'><div class='grid'><div><span class='sub'>情境命中</span><b>{acc:.0%}</b></div>"
        f"<div><span class='sub'>基準(猜最常見)</span><b>{base:.0%}</b></div>"
        f"<div><span class='sub'>已對答案/待對</span><b>{n}/{wait}</b></div>"
        f"<div><span class='sub'>折線平均誤差</span><b>{model_err:.2%}</b></div>"
        f"<div><span class='sub'>不動基準誤差</span><b>{flat:.2%}</b></div>"
        f"<div><span class='sub'>平均標示機率</span><b>{conf:.0%}</b></div></div></div>"
        f"<div class='card'><b>檢討與改進</b><ul>{''.join(f'<li>{t}</li>' for t in tips)}</ul></div>"
        f"<div class='card'><b>各股命中</b><table>{stocks}</table></div>"
        f"<div class='card'><b>各時段誤差</b><table>{hours}</table></div>"
        f"<div class='card'><b>最近紀錄</b><table><tr><th>日期</th><th>股票</th><th>預測</th><th>實際</th><th></th></tr>"
        f"{rows}</table></div>")


def weights_table(log):
    weights, strength, notes = current.calibrate(log)
    rows = "".join(f"<tr><td>{k}</td><td>{f'{acc:.0%}' if n else '—'}</td><td>{n}</td><td>{w:.2f}</td></tr>"
                   for k, n, acc, w in notes)
    return (f"<div class='card'><b>自動校正中的權重</b><table><tr><th>因子</th><th>方向命中</th><th>筆數</th><th>權重</th></tr>"
            f"{rows}</table><p class='sub'>單一因子滿 30 筆才調權重;調整強度目前 {strength},"
            f"滿 60 筆且跨 10 天後自動選擇(0 代表不採用當前條件)。</p></div>")


def save(log):
    with open("site/history.json", "w", encoding="utf-8") as fh:
        json.dump(log, fh, ensure_ascii=False)
