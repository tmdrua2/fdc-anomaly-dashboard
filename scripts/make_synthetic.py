"""연습용 가짜 데이터 만들기 (진짜 SECOM이 없을 때 코드가 돌아가는지 확인하는 용도).

SECOM과 같은 파일 형식·크기로 만든다: 웨이퍼 1,567장, 센서 590개, 불량 104장,
빈칸이 많은 센서와 값이 안 변하는 센서도 섞는다. 숫자는 전부 난수라서
여기서 나온 성능은 포트폴리오에 쓰면 안 된다.

실행:  python scripts/make_synthetic.py --out data/sample
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "sample"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    n, p, n_fail = 1567, 590, 104
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_fail, replace=False)] = 1

    base = rng.normal(0, 1, (n, p)) * rng.uniform(0.5, 50, p) + rng.uniform(-100, 500, p)
    drift = np.linspace(0, 1, n)[:, None] * rng.normal(0, 0.3, p) * base.std(0)
    x = base + drift
    # 불량 웨이퍼는 일부 센서(15개)가 조금씩 틀어지게
    sig = rng.choice(p, 15, replace=False)
    x[np.ix_(y == 1, sig)] += rng.normal(1.2, 0.4, 15) * x[:, sig].std(0)
    # 값이 안 변하는 센서 100개, 빈칸이 많은 센서 30개, 그 외 군데군데 빈칸
    const = rng.choice(p, 100, replace=False)
    x[:, const] = np.round(rng.uniform(0, 10, len(const)), 2)
    x[rng.random((n, p)) < 0.03] = np.nan
    many = rng.choice(np.setdiff1d(np.arange(p), const), 30, replace=False)
    x[:, many] = np.where(rng.random((n, len(many))) < 0.7, np.nan, x[:, many])

    pd.DataFrame(x).to_csv(out / "secom.data", sep=" ", header=False, index=False,
                           na_rep="NaN", float_format="%.4f")
    ts = pd.date_range("2008-07-19 11:55", "2008-10-17 06:07", periods=n)
    with open(out / "secom_labels.data", "w") as f:
        for lab, t in zip(np.where(y == 1, 1, -1), ts):
            f.write(f'{lab} "{t:%d/%m/%Y %H:%M:%S}"\n')
    (out / "SYNTHETIC.txt").write_text("이 폴더의 데이터는 연습용 가짜 데이터예요.\n")
    print(f"가짜 데이터 저장: {out}")


if __name__ == "__main__":
    main()
