"""Полосы-помехи: правило на полном кадре, без модели.

Помехи по питанию дают горизонтальные полосы, которые повторяются с одним периодом.
Берём профиль средней яркости по строкам, убираем плавный тренд и смотрим спектр:
  peak  — доля энергии на одной частоте (период 8–70 строк из 270) — «полосы повторяются»;
  ratio — размах колебаний профиля относительно разброса яркости кадра — «полосы заметны».
score = peak * ratio, усредняем по трём кадрам серии (начало, середина, конец).
Структура сцены (ряды кресел, зебра) тоже бывает периодичной, но на светлых дневных кадрах —
поэтому правило применяем только к тёмным кадрам: там помехи и видны (ночь, ИК-подсветка).

Запуск:  python src/stripes.py "<папка части>" --part 4   ->  data/stripes_part4.csv
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
THRESHOLD = 0.12        # подобрано на части 4: три камеры с видимыми полосами — выше, остальные тёмные — ниже
DARK = 60               # средняя яркость кадра, ниже которой проверяем полосы


def stripe_score(gray):
    g = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
    prof = g.mean(axis=1)
    band = (prof - np.convolve(prof, np.ones(61) / 61, mode="same"))[30:-30]
    band = band - band.mean()
    power = np.abs(np.fft.rfft(band * np.hanning(len(band)))) ** 2
    f = np.fft.rfftfreq(len(band))
    peak = power[(f > 1 / 70) & (f < 1 / 8)].max() / (power[1:].sum() + 1e-9)
    ratio = band.std() / (g.std() + 1e-3)
    return float(peak * ratio), float(g.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--part", type=int, required=True)
    args = ap.parse_args()
    sample = pd.read_csv(DATA / f"sample_part{args.part}.csv")
    rows = []
    for cam, fr in sample.groupby("camera_id"):
        paths = fr.sort_values("idx").path.tolist()
        vals = []
        for p in [paths[0], paths[len(paths) // 2], paths[-1]]:
            im = cv2.imread(str(Path(args.raw_dir) / p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                vals.append(stripe_score(im))
        if vals:
            score, bright = np.mean(vals, axis=0)
            rows.append({"camera_id": cam, "stripe_score": round(score, 4), "brightness": round(bright, 1),
                         "stripes": bool(score > THRESHOLD and bright < DARK)})
    out = pd.DataFrame(rows).sort_values("stripe_score", ascending=False)
    out.to_csv(DATA / f"stripes_part{args.part}.csv", index=False)
    print(f"полосы найдены: {out.stripes.sum()} камер:", list(out[out.stripes].camera_id))


if __name__ == "__main__":
    main()
