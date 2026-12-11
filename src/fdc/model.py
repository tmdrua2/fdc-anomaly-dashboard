"""이상 탐지 모델 세 가지와 평가.

1. SPC 기준선   : 관리한계(|z| > 3)를 벗어난 센서 개수. 현장 엔지니어가 원래 하던 방식.
2. Isolation Forest : 양품 웨이퍼만 보고 '평소와 다른 정도'를 점수로 매긴다 (비지도).
                      불량 라벨이 거의 없는 실제 장비에서도 쓸 수 있는 방식.
3. 랜덤 포레스트    : 양품/불량 라벨로 직접 학습 (지도). 결정나무 수백 개의 투표.
                      불량이 적어서 불량 쪽에 가중치를 준다. (로지스틱 회귀도 시험했지만
                      시간순 교차검증에서 랜덤 포레스트가 더 안정적이어서 바꿨다)

점수는 모두 '클수록 이상'이 되도록 맞춘다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

MODEL_NAMES = {
    "spc": "SPC 관리한계 이탈 수",
    "iforest": "Isolation Forest (비지도)",
    "rf": "랜덤 포레스트 (지도)",
}

Z_LIMIT = 3.0


class SPCCounter:
    """|z| > 3 인 센서가 몇 개인지 센다. 학습할 것이 없다."""

    def fit(self, z: pd.DataFrame, y=None) -> "SPCCounter":
        return self

    def score(self, z: pd.DataFrame) -> np.ndarray:
        return (z.abs() > Z_LIMIT).sum(axis=1).to_numpy(dtype=float)


class IForest:
    def __init__(self, seed: int = 42):
        self.m = IsolationForest(n_estimators=300, contamination="auto", random_state=seed)

    def fit(self, z: pd.DataFrame, y: np.ndarray) -> "IForest":
        self.m.fit(z[y == 0])  # 양품만으로 '정상'을 배운다
        return self

    def score(self, z: pd.DataFrame) -> np.ndarray:
        return -self.m.score_samples(z)  # 원래는 작을수록 이상이라 부호를 뒤집는다


class RForest:
    def __init__(self, seed: int = 42):
        self.m = RandomForestClassifier(
            n_estimators=500, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1,
        )

    def fit(self, z: pd.DataFrame, y: np.ndarray) -> "RForest":
        self.m.fit(z, y)
        return self

    def score(self, z: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(z)[:, 1]

    def importances(self, columns: list[str], k: int = 10) -> pd.Series:
        """모델이 판단할 때 많이 쓴 센서 (불순도 감소 기준)."""
        return pd.Series(self.m.feature_importances_, index=columns).nlargest(k)


def make_models(seed: int = 42) -> dict:
    return {"spc": SPCCounter(), "iforest": IForest(seed), "rf": RForest(seed)}


def threshold_for_alarm_rate(scores: np.ndarray, alarm_rate: float) -> float:
    """점수 상위 alarm_rate(예: 10%)를 알람으로 띄우는 문턱값."""
    return float(np.quantile(scores, 1 - alarm_rate))


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    alarm = scores >= threshold
    tp = int((alarm & (y == 1)).sum())
    fp = int((alarm & (y == 0)).sum())
    fn = int((~alarm & (y == 1)).sum())
    tn = int((~alarm & (y == 0)).sum())
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "n_fail": int(y.sum()),
        "fail_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, scores)) if both else None,
        "pr_auc": float(average_precision_score(y, scores)) if both else None,
        "threshold": float(threshold),
        "alarms": int(alarm.sum()),
        "caught_fail": tp,      # 잡아낸 불량
        "false_alarm": fp,      # 헛알람
        "missed_fail": fn,      # 놓친 불량
        "normal_pass": tn,
        "recall": tp / (tp + fn) if (tp + fn) else None,       # 불량 중 몇 %를 잡았나
        "precision": tp / (tp + fp) if (tp + fp) else None,    # 알람 중 몇 %가 진짜 불량인가
    }


def top_sensors(z_row: pd.Series, k: int = 5) -> pd.Series:
    """한 웨이퍼에서 평소와 가장 많이 벗어난 센서 k개 (|z| 큰 순서).
    CS 엔지니어가 '어디부터 점검할지' 정하는 단서로 쓴다."""
    return z_row.reindex(z_row.abs().sort_values(ascending=False).index)[:k]
