"""장비 센서 이상 탐지(FDC) 대시보드.

실행:  streamlit run app/dashboard.py
먼저 scripts/train.py 를 한 번 돌려서 models/, reports/ 가 있어야 한다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdc.load import load_secom, sensor_columns  # noqa: E402
from fdc.model import MODEL_NAMES, Z_LIMIT, evaluate, top_sensors  # noqa: E402

st.set_page_config(page_title="장비 센서 이상 탐지 대시보드", page_icon="🛠️", layout="wide")

COLOR_PASS, COLOR_FAIL = "#9aa3b2", "#ec4647"


@st.cache_resource
def load_bundle():
    path = ROOT / "models" / "fdc_bundle.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data
def load_tables(raw_dir: str):
    raw = Path(raw_dir)
    raw = raw if raw.is_absolute() else ROOT / raw
    df = load_secom(raw)
    scores = pd.read_csv(ROOT / "reports" / "scores.csv", parse_dates=["timestamp"])
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    return df, scores, metrics


@st.cache_data
def zscores(_prep, df: pd.DataFrame) -> pd.DataFrame:
    return _prep.transform(df[sensor_columns(df)])


bundle = load_bundle()
if bundle is None:
    st.error("학습 결과가 없어요. 터미널에서 `python scripts/train.py` 를 먼저 실행해 주세요.")
    st.stop()

meta = bundle["meta"]
df, scores, metrics = load_tables(meta["raw_dir"])
z = zscores(bundle["prep"], df)

# ---------------- 사이드바 ----------------
st.sidebar.header("설정")
model_keys = list(MODEL_NAMES)
labels = [MODEL_NAMES[k] + (" ★" if k == meta["best_model"] else "") for k in model_keys]
picked = st.sidebar.selectbox("모델", labels, index=model_keys.index(meta["best_model"]),
                              help="★ = 앞 70% 안 시간순 교차검증으로 고른 모델")
model = model_keys[labels.index(picked)]
segment = st.sidebar.radio("보는 구간", ["시험 구간만", "전체 기간"], index=0,
                           help="성능 숫자는 모델이 학습 때 못 본 '시험 구간'으로 봐야 정직해요.")
score_col = f"score_{model}"
default_thr = bundle["thresholds"][model]
view = scores if segment == "전체 기간" else scores[scores["split"] == "test"]
lo, hi = float(scores[score_col].min()), float(scores[score_col].max())
thr_key = f"thr_{model}"
if thr_key not in st.session_state:
    st.session_state[thr_key] = float(default_thr)
thr = st.sidebar.slider("알람 문턱값", lo, hi, step=(hi - lo) / 200, key=thr_key,
                        help="점수가 이 값 이상이면 알람. 내리면 불량을 더 잡지만 헛알람도 늘어요.")


def _reset_thr():
    st.session_state[thr_key] = float(default_thr)


st.sidebar.button("기본 문턱값으로", on_click=_reset_thr)

# ---------------- 머리말 ----------------
st.title("🛠️ 장비 센서 이상 탐지 대시보드")
st.caption("반도체 공정 센서값으로 불량 웨이퍼 징후를 미리 잡아, 엔지니어가 어떤 센서부터 볼지 알려 주는 FDC 데모")
if meta["data_source"] == "synthetic":
    st.warning("지금 화면은 **연습용 가짜 데이터**예요. 숫자는 의미가 없고, 화면 구성 확인용이에요. "
               "진짜 SECOM 데이터를 `data/raw/` 에 넣고 다시 학습하면 바뀌어요.")

if segment == "전체 기간":
    st.info("전체 기간에는 모델이 학습 때 이미 본 웨이퍼가 섞여 있어서 숫자가 실제보다 좋게 나와요. "
            "성능은 '시험 구간만'으로 봐 주세요.")
y = view["label"].to_numpy()
m = evaluate(y, view[score_col].to_numpy(), thr)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("웨이퍼", f"{m['n']:,}장")
c2.metric("실제 불량", f"{m['n_fail']}장", f"불량률 {m['fail_rate']:.1%}", delta_color="off")
c3.metric("알람", f"{m['alarms']}건")
c4.metric("잡은 불량", f"{m['caught_fail']} / {m['n_fail']}",
          f"재현율 {m['recall']:.0%}" if m["recall"] is not None else None, delta_color="off")
c5.metric("헛알람", f"{m['false_alarm']}건",
          f"정밀도 {m['precision']:.0%}" if m["precision"] is not None else None, delta_color="off")

tab1, tab2, tab3, tab4 = st.tabs(["📈 이상 점수 추이", "🔍 알람 조사", "⚖️ 모델 비교", "📄 데이터·방법"])

# ---------------- 탭 1: 시간에 따른 이상 점수 ----------------
with tab1:
    plot = view.assign(상태=np.where(view["label"] == 1, "불량", "양품"))
    fig = px.scatter(plot, x="timestamp", y=score_col, color="상태",
                     color_discrete_map={"양품": COLOR_PASS, "불량": COLOR_FAIL},
                     opacity=0.75, labels={"timestamp": "시간", score_col: "이상 점수"})
    fig.add_hline(y=thr, line_dash="dash", line_color="#e8a33d", annotation_text="알람 문턱값")
    if segment == "전체 기간":
        t0 = scores.loc[scores["split"] == "test", "timestamp"].min()
        fig.add_vrect(x0=t0, x1=scores["timestamp"].max(), fillcolor="#e8a33d", opacity=0.07,
                      annotation_text="시험 구간", line_width=0)
    fig.update_layout(height=430, legend_title_text="", margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    with st.expander("이 그래프 읽는 법"):
        st.markdown(
            "- 점 하나가 웨이퍼 한 장이에요. 빨간 점이 실제 불량이에요.\n"
            "- 주황 점선 위에 있는 점이 알람이에요. 빨간 점이 선 위에 많을수록 좋은 모델이에요.\n"
            "- 왼쪽 슬라이더로 문턱값을 움직여 '불량을 더 잡기 ↔ 헛알람 줄이기' 균형을 바꿔 볼 수 있어요."
        )

# ---------------- 탭 2: 알람 하나 깊게 보기 ----------------
with tab2:
    alarms = view[view[score_col] >= thr].sort_values(score_col, ascending=False)
    st.markdown(f"알람 **{len(alarms)}건** (점수 높은 순). 하나를 고르면 평소와 가장 다른 센서를 보여 줘요.")
    if alarms.empty:
        st.info("이 문턱값에서는 알람이 없어요.")
    else:
        table = alarms.assign(
            결과=np.where(alarms["label"] == 1, "✅ 진짜 불량", "⚠️ 헛알람"),
            점수=alarms[score_col].round(3),
        )[["timestamp", "점수", "결과"]].rename(columns={"timestamp": "시간"})
        left, right = st.columns([2, 3])
        with left:
            st.dataframe(table, height=380, width="stretch")
            idx = st.selectbox("살펴볼 웨이퍼", alarms.index,
                               format_func=lambda i: f"{scores.loc[i, 'timestamp']:%m-%d %H:%M}  "
                                                     f"(점수 {scores.loc[i, score_col]:.3f})")
        with right:
            top = top_sensors(z.loc[idx], k=8)
            bar = go.Figure(go.Bar(
                x=top.values, y=top.index, orientation="h",
                marker_color=[COLOR_FAIL if abs(v) > Z_LIMIT else COLOR_PASS for v in top.values]))
            bar.add_vline(x=Z_LIMIT, line_dash="dot")
            bar.add_vline(x=-Z_LIMIT, line_dash="dot")
            bar.update_layout(title="평소(양품 평균)와 다른 정도, z-점수", height=380,
                              yaxis=dict(autorange="reversed"), margin=dict(t=40))
            st.plotly_chart(bar, width="stretch")
            st.caption("빨간 막대 = 관리한계(±3σ) 밖. 점검을 시작할 후보 센서예요.")

        sensor = st.selectbox("관리도로 볼 센서", list(top.index))
        raw_col = df[sensor]
        normal = raw_col[(scores["split"] == "train") & (df["label"] == 0)]
        mu, sd = normal.mean(), normal.std()
        trend = pd.DataFrame({"시간": df["timestamp"], "값": raw_col,
                              "상태": np.where(df["label"] == 1, "불량", "양품")})
        cf = px.scatter(trend, x="시간", y="값", color="상태", opacity=0.6,
                        color_discrete_map={"양품": COLOR_PASS, "불량": COLOR_FAIL})
        for k, dash in ((0, "solid"), (3, "dash"), (-3, "dash")):
            cf.add_hline(y=mu + k * sd, line_dash=dash, line_color="#257de0",
                         annotation_text="평균" if k == 0 else f"{k:+d}σ")
        cf.add_trace(go.Scatter(x=[df.loc[idx, "timestamp"]], y=[raw_col.loc[idx]], mode="markers",
                                marker=dict(size=16, symbol="star", color="#e8a33d"), name="고른 웨이퍼"))
        cf.update_layout(height=380, title=f"{sensor} 관리도 (기준선은 학습 구간 양품)", margin=dict(t=40))
        st.plotly_chart(cf, width="stretch")

# ---------------- 탭 3: 모델 비교 ----------------
with tab3:
    st.markdown("문턱값은 **검증 구간**에서 알람 비율이 "
                f"{meta['alarm_rate_target']:.0%}가 되도록 정했고, 아래 숫자는 **시험 구간** 결과예요.")
    rows = []
    for k, r in metrics["test"].items():
        rows.append({"모델": MODEL_NAMES[k] + (" ★" if k == meta["best_model"] else ""),
                     "ROC-AUC": r["roc_auc"], "PR-AUC": r["pr_auc"], "알람": r["alarms"],
                     "잡은 불량": r["caught_fail"], "놓친 불량": r["missed_fail"],
                     "헛알람": r["false_alarm"],
                     "재현율": r["recall"], "정밀도": r["precision"]})
    st.dataframe(pd.DataFrame(rows).style.format(
        {"ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}", "재현율": "{:.0%}", "정밀도": "{:.0%}"},
        na_rep="-"), width="stretch", hide_index=True)
    st.markdown("**모델을 고른 근거: 앞 70% 안 교차검증 (ROC-AUC 평균 ± 표준편차)**")
    cv_rows = []
    for k in metrics.get("cv_time", {}):
        t, r = metrics["cv_time"][k], metrics["cv_random"][k]
        cv_rows.append({"모델": MODEL_NAMES[k],
                        "시간순 평가 (실제 상황)": f"{t['roc_auc_mean']:.3f} ± {t['roc_auc_std']:.3f}",
                        "무작위로 섞어서 평가": f"{r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f}"})
    if cv_rows:
        st.dataframe(pd.DataFrame(cv_rows), width="stretch", hide_index=True)
        st.caption("섞어서 평가하면 미래 데이터가 학습에 섞여 성능이 부풀려 보여요. 장비는 과거로 배우고 미래를 판정하니 시간순 숫자가 맞아요.")
    top_rf = metrics["meta"].get("rf_top_sensors")
    if top_rf:
        imp = pd.Series(top_rf).sort_values()
        fi = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#257de0"))
        fi.update_layout(title="랜덤 포레스트가 많이 참고한 센서 Top 15", height=420, margin=dict(t=40))
        st.plotly_chart(fi, width="stretch")
    base = metrics["test"][meta["best_model"]]["fail_rate"]
    st.caption(f"PR-AUC는 불량이 드물 때 보는 점수예요. 아무렇게나 찍으면 불량률({base:.3f}) 정도가 나와요.")
    with st.expander("지표 뜻 (면접용 한 줄 설명)"):
        st.markdown(
            "- **재현율(Recall)**: 실제 불량 중 알람으로 잡은 비율. 놓치면 불량 웨이퍼가 다음 공정으로 넘어가요.\n"
            "- **정밀도(Precision)**: 알람 중 진짜 불량 비율. 낮으면 엔지니어가 헛걸음을 많이 해요.\n"
            "- **ROC-AUC**: 불량과 양품의 점수를 얼마나 잘 갈라놓는지 (0.5 = 찍기, 1 = 완벽).\n"
            "- **PR-AUC**: 불량이 드문 데이터에서 ROC-AUC보다 정직한 점수."
        )

# ---------------- 탭 4: 데이터와 방법 ----------------
with tab4:
    pp = meta["preprocess"]
    st.markdown(
        f"- 데이터: **{meta['data_source']}**, 웨이퍼 {meta['n_wafers']:,}장, 불량 {meta['n_fail']}장, "
        f"기간 {meta['period'][0][:10]} ~ {meta['period'][1][:10]}\n"
        f"- 센서 {meta['n_sensors_raw']}개 중 {pp['kept']}개 사용 "
        f"(빈칸 50% 넘는 센서 {pp['dropped_by_reason']['missing']}개, "
        f"값이 안 변하는 센서 {pp['dropped_by_reason']['constant']}개 제외)\n"
        f"- 시간 순서로 나눔: 학습 {meta['split_sizes']['train']}장 → 검증 {meta['split_sizes']['val']}장 "
        f"→ 시험 {meta['split_sizes']['test']}장 (불량 {meta['split_fail']['train']} / "
        f"{meta['split_fail']['val']} / {meta['split_fail']['test']}장)\n"
        "- 빈칸은 학습 구간 중앙값으로 채우고, 학습 구간 양품의 평균·표준편차로 z-점수로 바꿨어요."
    )
    st.markdown("자세한 설명과 한계는 저장소의 README를 봐 주세요.")
