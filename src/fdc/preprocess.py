"""전처리: 쓸모없는 센서 빼기, 빈칸 채우기, 단위 맞추기.

중요한 원칙 하나: 모든 기준(어떤 센서를 뺄지, 빈칸을 무슨 값으로 채울지, 평균/표준편차)은
'학습 구간(과거)' 데이터만 보고 정한다. 시험 구간(미래)을 미리 보면 성능이 부풀려진다
(데이터 누수, data leakage).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Preprocessor:
    max_missing_ratio: float = 0.5   # 빈칸이 50%를 넘는 센서는 뺀다
    min_std: float = 1e-8            # 값이 거의 안 변하는 센서(상수)는 뺀다
    kept_: list[str] = field(default_factory=list)
    dropped_: dict[str, str] = field(default_factory=dict)
    median_: pd.Series | None = None
    mean_: pd.Series | None = None
    std_: pd.Series | None = None

    def fit(self, x: pd.DataFrame, normal_mask: np.ndarray | None = None) -> "Preprocessor":
        """x: 학습 구간 센서값. normal_mask 를 주면 평균/표준편차를 양품 웨이퍼로만 계산한다
        (SPC 관리도에서 '정상 상태' 기준선을 잡는 것과 같은 생각)."""
        self.dropped_ = {}
        miss = x.isna().mean()
        for c in miss[miss > self.max_missing_ratio].index:
            self.dropped_[c] = f"빈칸 {miss[c]:.0%}"
        rest = [c for c in x.columns if c not in self.dropped_]
        std = x[rest].std(skipna=True)
        for c in std[(std.isna()) | (std < self.min_std)].index:
            self.dropped_[c] = "값 변화 없음(상수)"
        self.kept_ = [c for c in x.columns if c not in self.dropped_]

        kept = x[self.kept_]
        self.median_ = kept.median()
        ref = kept.fillna(self.median_)
        if normal_mask is not None:
            ref = ref[normal_mask]
        self.mean_ = ref.mean()
        self.std_ = ref.std().replace(0, 1.0)
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """z-점수로 바꾼다: (값 - 정상 평균) / 정상 표준편차. 3을 넘으면 관리한계 밖."""
        kept = x[self.kept_].fillna(self.median_)
        return (kept - self.mean_) / self.std_

    def summary(self) -> dict:
        reasons = pd.Series(self.dropped_, dtype=str)
        return {
            "kept": len(self.kept_),
            "dropped": len(self.dropped_),
            "dropped_by_reason": {
                "missing": int(reasons.str.startswith("빈칸").sum()),
                "constant": int((reasons == "값 변화 없음(상수)").sum()),
            },
        }


def time_split(df: pd.DataFrame, train_ratio: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """시간 순서대로 앞 70%는 학습, 뒤 30%는 시험. 무작위로 섞지 않는다."""
    cut = int(len(df) * train_ratio)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()
