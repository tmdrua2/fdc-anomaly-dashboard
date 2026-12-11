"""학습 → 문턱값 정하기 → 평가 → 결과 저장까지 한 번에 돌리는 스크립트.

실행:  python scripts/train.py --raw data/raw

시간 순서로 세 구간을 나눈다 (섞지 않음).
  학습 55%  : 전처리 기준과 모델을 만든다
  검증 15%  : 알람 문턱값을 정한다
  시험 30%  : 마지막에 한 번만 본다. 여기 숫자가 README에 적는 성능이다

어떤 모델을 쓸지는 앞 70%(학습+검증) 안에서 '시간순 교차검증'으로 정한다.
검증 구간 하나만으로는 불량이 몇 건뿐이라 운에 크게 좌우되기 때문이다.
같은 70%로 '무작위로 섞은 교차검증'도 돌려서, 섞으면 성능이 얼마나 부풀려 보이는지 비교한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdc.load import load_secom, sensor_columns  # noqa: E402
from fdc.model import MODEL_NAMES, evaluate, make_models, threshold_for_alarm_rate  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from fdc.preprocess import Preprocessor  # noqa: E402

TRAIN_END, VAL_END = 0.55, 0.70


def cross_validate(dev: pd.DataFrame, cols: list[str], folds, seed: int) -> dict:
    """folds: (학습 인덱스, 평가 인덱스) 목록. 모델별 ROC-AUC·PR-AUC 평균과 표준편차."""
    y = dev["label"].to_numpy()
    res: dict[str, list] = {}
    for tr, te in folds:
        if y[te].sum() == 0:
            continue
        prep = Preprocessor().fit(dev.iloc[tr][cols], normal_mask=(y[tr] == 0))
        z_tr, z_te = prep.transform(dev.iloc[tr][cols]), prep.transform(dev.iloc[te][cols])
        for key, m in make_models(seed).items():
            s = m.fit(z_tr, y[tr]).score(z_te)
            res.setdefault(key, []).append(
                (roc_auc_score(y[te], s), average_precision_score(y[te], s), y[te].mean()))
    out = {}
    for key, v in res.items():
        a = np.array(v)
        out[key] = {"roc_auc_mean": float(a[:, 0].mean()), "roc_auc_std": float(a[:, 0].std()),
                    "pr_auc_mean": float(a[:, 1].mean()), "base_rate": float(a[:, 2].mean()),
                    "folds": len(v)}
    return out


def time_folds(n: int, k: int = 4, start: float = 0.4):
    """앞부분으로 학습하고 바로 다음 구간으로 평가, 학습 구간을 점점 늘려 간다."""
    edges = np.linspace(int(n * start), n, k + 1).astype(int)
    return [(np.arange(a), np.arange(a, b)) for a, b in zip(edges[:-1], edges[1:])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--alarm-rate", type=float, default=0.10,
                    help="검증 구간에서 웨이퍼 몇 %에 알람을 띄울지 (기본 10%)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = Path(args.raw)
    synthetic = (raw / "SYNTHETIC.txt").exists()
    df = load_secom(raw)
    cols = sensor_columns(df)

    n = len(df)
    i1, i2 = int(n * TRAIN_END), int(n * VAL_END)
    split = np.array(["train"] * i1 + ["val"] * (i2 - i1) + ["test"] * (n - i2))
    tr, va, te = df[split == "train"], df[split == "val"], df[split == "test"]
    y_tr, y_va, y_te = (d["label"].to_numpy() for d in (tr, va, te))

    prep = Preprocessor().fit(tr[cols], normal_mask=(y_tr == 0))
    z_tr, z_va, z_te = (prep.transform(d[cols]) for d in (tr, va, te))

    models = make_models(args.seed)
    thresholds, val_metrics, test_metrics, scores = {}, {}, {}, {}
    for key, m in models.items():
        m.fit(z_tr, y_tr)
        s_va, s_te = m.score(z_va), m.score(z_te)
        thr = threshold_for_alarm_rate(s_va, args.alarm_rate)
        thresholds[key] = thr
        val_metrics[key] = evaluate(y_va, s_va, thr)
        test_metrics[key] = evaluate(y_te, s_te, thr)
        scores[key] = np.concatenate([m.score(z_tr), s_va, s_te])

    # 모델 선택: 앞 70% 안에서 시간순 교차검증 ROC-AUC 평균이 가장 높은 모델 (시험 구간은 안 봄)
    dev = df[split != "test"].reset_index(drop=True)
    print("교차검증 중 (1~2분 걸릴 수 있어요)...")
    cv_time = cross_validate(dev, cols, time_folds(len(dev)), args.seed)
    skf = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    cv_random = cross_validate(dev, cols, list(skf.split(dev, dev["label"])), args.seed)
    best = max(cv_time, key=lambda k: cv_time[k]["roc_auc_mean"])

    out_models, out_reports = ROOT / "models", ROOT / "reports"
    out_models.mkdir(exist_ok=True)
    out_reports.mkdir(exist_ok=True)

    meta = {
        "data_source": "synthetic" if synthetic else "SECOM (UCI)",
        "raw_dir": str(raw.resolve().relative_to(ROOT)) if raw.resolve().is_relative_to(ROOT) else str(raw.resolve()),
        "n_wafers": n,
        "n_fail": int(df["label"].sum()),
        "n_sensors_raw": len(cols),
        "period": [str(df["timestamp"].min()), str(df["timestamp"].max())],
        "split_sizes": {k: int((split == k).sum()) for k in ("train", "val", "test")},
        "split_fail": {k: int(df["label"][split == k].sum()) for k in ("train", "val", "test")},
        "alarm_rate_target": args.alarm_rate,
        "preprocess": prep.summary(),
        "best_model": best,
        "model_names": MODEL_NAMES,
    }
    joblib.dump({"prep": prep, "models": models, "thresholds": thresholds, "meta": meta},
                out_models / "fdc_bundle.joblib")

    out = pd.DataFrame({"timestamp": df["timestamp"], "label": df["label"], "split": split})
    for k, s in scores.items():
        out[f"score_{k}"] = s
    out.to_csv(out_reports / "scores.csv", index=False)

    if hasattr(models["rf"], "importances"):
        imp = models["rf"].importances(prep.kept_, k=15)
        meta["rf_top_sensors"] = {k: float(v) for k, v in imp.items()}
    report = {"meta": meta, "cv_time": cv_time, "cv_random": cv_random,
              "val": val_metrics, "test": test_metrics}
    (out_reports / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print(f"데이터: {meta['data_source']}  웨이퍼 {n}장, 불량 {meta['n_fail']}장")
    print(f"센서 {len(cols)}개 중 {prep.summary()['kept']}개 사용")
    print(f"구간별 불량 수: {meta['split_fail']}")
    print(f"\n[시험 구간 결과]  알람 비율 목표 {args.alarm_rate:.0%}, 선택 모델 = {best}")
    print(f"{'모델':<28}{'ROC-AUC':>8}{'PR-AUC':>8}{'알람':>6}{'잡음':>6}{'놓침':>6}{'헛알람':>7}")
    for k, m in test_metrics.items():
        print(f"{MODEL_NAMES[k]:<28}{m['roc_auc']:>8.3f}{m['pr_auc']:>8.3f}"
              f"{m['alarms']:>6}{m['caught_fail']:>6}{m['missed_fail']:>6}{m['false_alarm']:>7}")
    print(f"(참고: 아무렇게나 찍을 때 PR-AUC ≈ 불량률 {test_metrics[best]['fail_rate']:.3f})")
    print("\n[교차검증, 앞 70% 안]   시간순 ROC-AUC  |  무작위로 섞었을 때 ROC-AUC")
    for k in cv_time:
        t, r = cv_time[k], cv_random[k]
        print(f"{MODEL_NAMES[k]:<28}{t['roc_auc_mean']:.3f}±{t['roc_auc_std']:.3f}   |   "
              f"{r['roc_auc_mean']:.3f}±{r['roc_auc_std']:.3f}")


if __name__ == "__main__":
    main()
