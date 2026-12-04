"""Выборка: K кадров на камеру, равномерно разнесённых по настоящему времени, из полного manifest.

Почему не все ~360 кадров серии: соседние кадры отстоят на 1-2 секунды и почти одинаковы.
K кадров, разнесённых по серии длиной 10-30 минут, хватает для всего, что нам нужно:
  - медиана по времени -> чистый фон / эталон (едущие машины и люди исчезают)
  - устойчивость: дефект, видный на всех K кадрах, настоящий, а проехавшая машина — нет
  - проверка зависания: первый кадр серии против последнего
Средний кадр помечен role="key" — его показываем в интерфейсе и по нему считаем слой А.

Запуск:
    python src/sample.py --part 4 --k 12
Результат: data/sample_part{N}.csv (те же колонки, что в manifest, + idx, role)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def sample_camera(frames, k):
    frames = frames.sort_values("mtime").reset_index(drop=True)
    n = len(frames)
    idx = np.unique(np.linspace(0, n - 1, num=min(k, n)).round().astype(int))  # равномерно по серии
    picked = frames.iloc[idx].copy()
    picked["idx"] = range(len(picked))
    key = len(picked) // 2
    picked["role"] = ["key" if i == key else "burst" for i in range(len(picked))]
    return picked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, required=True)
    parser.add_argument("--k", type=int, default=12, help="кадров на камеру")
    args = parser.parse_args()

    manifest = pd.read_csv(DATA / f"manifest_part{args.part}.csv")
    sample = pd.concat([sample_camera(frames, args.k)
                        for _, frames in manifest.groupby("camera_id")], ignore_index=True)

    out = DATA / f"sample_part{args.part}.csv"
    sample.to_csv(out, index=False)
    per_cam = sample.groupby("camera_id").size()
    print(f"cameras: {sample.camera_id.nunique()}, frames: {len(sample)} "
          f"(from {len(manifest)}), per camera: min {per_cam.min()} / max {per_cam.max()}")
    print(f"size of sampled frames: {sample.size_bytes.sum() / 1e9:.2f} GB")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
