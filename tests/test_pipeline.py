"""연습용 데이터로 전체 흐름이 깨지지 않는지 확인하는 테스트.  실행: pytest -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdc.load import load_secom, sensor_columns  # noqa: E402
from fdc.model import evaluate  # noqa: E402
from fdc.preprocess import Preprocessor  # noqa: E402


def _sample(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic.py"),
                    "--out", str(tmp_path)], check=True)
    return load_secom(tmp_path)


def test_load_shape_and_order(tmp_path):
    df = _sample(tmp_path)
    assert df.shape == (1567, 592)
    assert df["label"].sum() == 104
    assert df["timestamp"].is_monotonic_increasing


def test_preprocess_uses_train_only(tmp_path):
    df = _sample(tmp_path)
    cols = sensor_columns(df)
    tr = df.iloc[:800]
    prep = Preprocessor().fit(tr[cols], normal_mask=(tr["label"] == 0).to_numpy())
    z = prep.transform(df[cols])
    assert not z.isna().any().any()
    assert len(prep.kept_) < len(cols)          # 빈칸·상수 센서가 빠져야 함
    # 학습 구간 양품의 z-평균은 0 근처여야 함
    assert abs(z.iloc[:800][tr["label"].to_numpy() == 0].mean().mean()) < 1e-6


def test_evaluate_counts():
    y = np.array([0, 0, 1, 1, 0])
    s = np.array([0.1, 0.9, 0.8, 0.2, 0.3])
    m = evaluate(y, s, 0.5)
    assert (m["caught_fail"], m["false_alarm"], m["missed_fail"]) == (1, 1, 1)
