"""模型大比拚。需要和 ml.py、stock_pro.py 放同一資料夾。
安裝: py -m pip install yfinance pandas requests feedparser scikit-learn
執行: py compare.py   (約需 10 分鐘以上)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ml
import stock_pro as sp

MODELS = {
    "邏輯迴歸": lambda: LogisticRegression(C=.05, max_iter=3000),
    "隨機森林": lambda: RandomForestClassifier(300, max_depth=6, min_samples_leaf=80, n_jobs=-1, random_state=1),
    "極端隨機樹": lambda: ExtraTreesClassifier(300, max_depth=7, min_samples_leaf=60, n_jobs=-1, random_state=1),
    "梯度提升": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=.03, max_iter=200,
                                                   min_samples_leaf=100, random_state=1),
}
FINAL_DAYS, PICK_DAYS, STEP = 120, 240, 20


def dataset():
    frames = []
    for code in sp.DEFAULT + sp.WATCHLIST:
        try:
            f = ml.stock_frame(code)
        except Exception as err:
            print(f"{code} 略過: {err}")
            continue
        usual = f["振幅"].rolling(60).median()
        nxt = f["振幅"].shift(-1)
        f["_波動"] = np.where(nxt.notna() & usual.notna(), (nxt > usual).astype(float), np.nan)
        f["_方向"] = np.where(f["_r1"].notna(), (f["_r1"] > 0).astype(float), np.nan)
        f["_naive"] = (f["振幅"] > usual).astype(float)
        frames.append(f.assign(_code=code))
    data = pd.concat(frames)
    for key, symbol in ml.US.items():
        r = sp.history(symbol, "5y").Close.dropna().pct_change()
        r.index = pd.to_datetime(r.index.date)
        if r.index[-1] >= data.index.max():
            data["美股_" + key] = r.reindex(data.index, method="ffill").values
    return data.sort_index()


def walk(known, cols, target, make):
    days = known.index.unique()
    parts = []
    for i in range(len(days) - FINAL_DAYS - PICK_DAYS, len(days), STEP):
        past = known[known.index < days[i - 1]]
        test = known[known.index.isin(days[i:i + STEP])]
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), make())
        p = m.fit(past[cols], past[target]).predict_proba(test[cols])[:, 1]
        parts.append(test.assign(p=p))
    out = pd.concat(parts)
    cut = days[-FINAL_DAYS]
    return out[out.index < cut], out[out.index >= cut]


def interval(res, target):
    """以「天」為單位重抽樣,估 AUC 的 95% 區間。"""
    rng = np.random.default_rng(1)
    groups = [(g[target].values, g.p.values) for _, g in res.groupby(level=0)]
    scores = []
    for _ in range(300):
        pick = rng.integers(0, len(groups), len(groups))
        y = np.concatenate([groups[i][0] for i in pick])
        p = np.concatenate([groups[i][1] for i in pick])
        scores.append(roc_auc_score(y, p))
    return np.percentile(scores, [2.5, 97.5])


def main():
    data = dataset()
    cols = [c for c in data.columns if not c.startswith("_")]
    for name, target in (("明天漲跌(開盤→收盤)", "_方向"), ("明天波動是否偏大", "_波動")):
        known = data[data[target].notna()]
        print(f"\n===== {name} =====")
        results = {}
        for label, make in MODELS.items():
            pick, final = walk(known, cols, target, make)
            results[label] = (roc_auc_score(pick[target], pick.p), final)
            print(f"  {label}: 挑選期 AUC {results[label][0]:.3f}")
        best = max(results, key=lambda k: results[k][0])
        final = results[best][1]
        y = final[target]
        acc = ((final.p > .5) == y).mean()
        base = max(y.mean(), 1 - y.mean())
        low, high = interval(final, target)
        print(f"\n  選出: {best}。以下是最後 {FINAL_DAYS} 天的驗收成績")
        print(f"  命中率 {acc:.1%}(猜多數 {base:.1%})  AUC {roc_auc_score(y, final.p):.3f} [{low:.3f} ~ {high:.3f}]")
        if target == "_波動":
            print(f"  只照今天的波動猜明天: {(final['_naive'] == y).mean():.1%}")
        else:
            top = final[final.p >= final.p.quantile(.9)]
            bottom = final[final.p <= final.p.quantile(.1)]
            pnl = pd.concat([top["_r1"] - top["_code"].map(ml.cost), -bottom["_r1"] - bottom["_code"].map(ml.cost)])
            print(f"  只做最有把握的兩端各 10%,扣成本平均 {pnl.mean():+.2%}")
        print("  結論: " + ("有超過隨機的預測力" if low > .52 else "看不出可用的預測力"))
    print("\nAUC 0.5 等於丟銅板。僅供研究。")


if __name__ == "__main__":
    main()
