"""README에 넣을 그림 만들기.  실행: python scripts/make_figures.py  (train.py 다음에)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fdc.load import load_secom, sensor_columns  # noqa: E402
from fdc.model import MODEL_NAMES, Z_LIMIT, top_sensors  # noqa: E402

# 한글 글꼴: 맥은 AppleGothic, 리눅스는 WenQuanYi/Noto 중 있는 것
for name in ("AppleGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "WenQuanYi Zen Hei", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.edgecolor": "#999999", "figure.dpi": 130})
PASS, FAIL, LINE, TEXT2 = "#9aa3b2", "#ec4647", "#257de0", "#666666"

out = ROOT / "reports" / "figures"
out.mkdir(parents=True, exist_ok=True)
bundle = joblib.load(ROOT / "models" / "fdc_bundle.joblib")
meta = bundle["meta"]
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
scores = pd.read_csv(ROOT / "reports" / "scores.csv", parse_dates=["timestamp"])
best = meta["best_model"]
col = f"score_{best}"
thr = bundle["thresholds"][best]

# 1) 시험 구간 이상 점수 추이
te = scores[scores["split"] == "test"]
fig, ax = plt.subplots(figsize=(9, 3.6))
ok, bad = te[te.label == 0], te[te.label == 1]
ax.scatter(ok.timestamp, ok[col], s=12, c=PASS, label="양품", linewidths=0)
ax.scatter(bad.timestamp, bad[col], s=36, c=FAIL, label="실제 불량", edgecolors="white", linewidths=1)
ax.axhline(thr, color=LINE, lw=1.5, ls="--", label="알람 문턱값")
ax.set_title(f"시험 구간 이상 점수: {MODEL_NAMES[best].split(' (')[0]}", loc="left", fontsize=11)
ax.set_ylabel("이상 점수")
ax.legend(frameon=False, loc="upper left", fontsize=9, ncol=3)
ax.set_ylim(top=te[col].max() * 1.12)
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(out / "score_timeline.png")
plt.close(fig)

# 2) 시간순 vs 무작위 교차검증
keys = list(metrics["cv_time"])
labels = [MODEL_NAMES[k] for k in keys]
t = [metrics["cv_time"][k]["roc_auc_mean"] for k in keys]
r = [metrics["cv_random"][k]["roc_auc_mean"] for k in keys]
y = np.arange(len(keys))
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(y + 0.2, r, height=0.36, color=PASS, label="무작위로 섞어서 평가")
ax.barh(y - 0.2, t, height=0.36, color=LINE, label="시간순으로 평가 (실제 상황)")
for yy, v in zip(y + 0.2, r):
    ax.text(v + 0.005, yy, f"{v:.2f}", va="center", fontsize=9, color=TEXT2)
for yy, v in zip(y - 0.2, t):
    ax.text(v + 0.005, yy, f"{v:.2f}", va="center", fontsize=9, color=TEXT2)
ax.axvline(0.5, color="#999999", lw=1, ls=":")
ax.set_yticks(y, labels)
ax.set_xlim(0.4, 0.85)
ax.set_xlabel("ROC-AUC (앞 70% 안 교차검증 평균, 점선 0.5 = 찍기 수준)")
ax.set_title("섞어서 평가하면 성능이 부풀려 보인다", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(out / "cv_time_vs_random.png")
plt.close(fig)

# 3) 월별 불량률 (데이터가 시간에 따라 변한다는 증거)
df = load_secom(ROOT / meta["raw_dir"])
mon = df.groupby(df.timestamp.dt.to_period("M"))["label"].agg(["mean", "count"])
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar([str(p) for p in mon.index], mon["mean"] * 100, color=LINE, width=0.55)
for i, (m, c) in enumerate(zip(mon["mean"], mon["count"])):
    ax.text(i, m * 100 + 0.8, f"{m:.1%}\n({c}건)", ha="center", va="bottom", fontsize=8, color=TEXT2)
ax.set_ylabel("불량률 (%)")
ax.set_ylim(0, mon["mean"].max() * 100 * 1.35)
ax.set_title("월별 불량률", loc="left", fontsize=11)
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(out / "fail_rate_by_month.png")
plt.close(fig)

# 4) 알람 하나 깊게 보기: 점수 1위인 진짜 불량 웨이퍼
z = bundle["prep"].transform(df[sensor_columns(df)])
hit = te[(te[col] >= thr) & (te.label == 1)].sort_values(col, ascending=False)
if not hit.empty:
    idx = hit.index[0]
    top = top_sensors(z.loc[idx], k=8)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.barh(top.index, top.values, color=[FAIL if abs(v) > Z_LIMIT else PASS for v in top.values],
            height=0.6)
    for xv in (Z_LIMIT, -Z_LIMIT):
        ax.axvline(xv, color="#999999", lw=1, ls=":")
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("z-점수 (평소 양품 평균에서 몇 σ 벗어났나)")
    ax.set_title(f"알람 웨이퍼 {df.loc[idx, 'timestamp']:%m-%d %H:%M}: 평소와 다른 센서", loc="left",
                 fontsize=11)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "alarm_top_sensors.png")
    plt.close(fig)
print("그림 저장:", out)
