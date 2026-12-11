"""SECOM 데이터 읽기.

SECOM(UCI) 원본은 파일 두 개로 되어 있다.
- secom.data        : 웨이퍼 1,567장 x 센서 590개. 공백으로 구분, 빈칸은 NaN
- secom_labels.data : 각 줄이 `-1 "19/07/2008 11:55:00"` 형태. -1 = 양품(pass), 1 = 불량(fail)

이 모듈은 두 파일을 읽어서 표(DataFrame) 하나로 합친다.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

DATA_FILE = "secom.data"
LABEL_FILE = "secom_labels.data"


def _find(folder: Path, name: str) -> Path:
    """폴더 안 어디에 있든 파일 이름으로 찾는다 (zip을 풀면 하위 폴더가 생길 수 있어서)."""
    hits = sorted(folder.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{folder} 안에서 {name} 을(를) 찾지 못했어요.")
    return hits[0]


def unzip_if_needed(raw_dir: Path) -> None:
    """data/raw 에 secom.zip 만 있으면 압축을 푼다."""
    if list(raw_dir.rglob(DATA_FILE)):
        return
    for z in raw_dir.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw_dir / z.stem)


def load_secom(raw_dir: str | Path) -> pd.DataFrame:
    """SECOM을 읽어 [timestamp, label, sensor_000 ... sensor_589] 표로 돌려준다.

    label: 1 = 불량, 0 = 양품 (원본의 -1/1 을 0/1 로 바꿈)
    """
    raw_dir = Path(raw_dir)
    unzip_if_needed(raw_dir)

    x = pd.read_csv(_find(raw_dir, DATA_FILE), sep=r"\s+", header=None, na_values="NaN")
    x.columns = [f"sensor_{i:03d}" for i in range(x.shape[1])]

    # 라벨 파일은 한 줄씩 직접 읽는다: 앞은 -1/1, 뒤는 따옴표로 묶인 날짜·시간
    labels, stamps = [], []
    for line in _find(raw_dir, LABEL_FILE).read_text().splitlines():
        if not line.strip():
            continue
        lab, rest = line.strip().split(maxsplit=1)
        labels.append(int(lab))
        stamps.append(rest.strip().strip('"'))
    y = pd.DataFrame({"label": labels})
    y_ts = pd.to_datetime(pd.Series(stamps), format="%d/%m/%Y %H:%M:%S")

    if len(x) != len(y):
        raise ValueError(f"센서 행 수({len(x)})와 라벨 행 수({len(y)})가 달라요.")

    df = pd.concat(
        [pd.DataFrame({"timestamp": y_ts, "label": (y["label"] == 1).astype(int)}), x],
        axis=1,
    )
    # 시간 순으로 정렬: 실제 장비처럼 '과거로 학습하고 미래를 판정'하기 위해
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def sensor_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("sensor_")]
