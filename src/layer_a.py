"""Слой А: проверки без эталона по ключевому кадру каждой камеры (+ первый/последний кадр серии).

Что меряем на кадре (рабочая ширина 960 px):
  brightness   — средняя яркость (0..255)
  contrast     — разброс яркости (std); низкий = мутная плёнка / туман / грязь
  dark_share   — доля почти чёрных пикселей
  bright_share — доля пересвеченных пикселей
  sharpness    — дисперсия лапласиана после лёгкого сглаживания (сглаживаем, чтобы ночной шум не выдавал себя за резкость)
  saturation   — насыщенность; ~0 = камера в ночном ИК-режиме (ч/б)
  magenta      — перекос в розовый ((R+B)/2 - G); днём = залип ИК-фильтр
  black_cols   — доля чёрных столбцов (кадр «в рамке» — неверный формат / доп. поток)
По серии: frozen — первый и последний кадр серии совпадают пиксель в пиксель.

Флаги — это КАНДИДАТЫ. Пороги грубые; каждый флаг проверяем глазами по сеткам data/review_*.jpg.

Запуск:
    python src/layer_a.py "<путь к папке части>" --part 4
Результат: data/layer_a_part{N}.csv + сетки кандидатов data/review_<флаг>.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORK_WIDTH = 960

# конец ноября в Калининграде: светло примерно с 8:30 до 16:00
DAY_HOURS = (9.0, 15.5)
TWILIGHT_HOURS = (8.0, 17.0)


def load_rgb(path):
    """Прочитать кадр, уменьшить до рабочей ширины. Возвращает (rgb, (w, h) исходника) или (None, None)."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None, None
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (WORK_WIDTH, int(round(h * WORK_WIDTH / w))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB), (w, h)


def crispness(gray):
    """Чёткость краёв, не зависящая от яркости и контраста сцены.
    Делим кадр на 12x8 клеток; в каждой клетке с заметным контрастом считаем
    дисперсию лапласиана / дисперсию яркости. Берём 90-й процентиль по клеткам:
    в нормальном кадре хоть где-то есть чёткий край (рама, бордюр, машина),
    а капли, иней, туман и грязь размывают края ВЕЗДЕ. Типично 0.3-0.7, мутный кадр < 0.15."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    h, w = g.shape
    vals = []
    for i in range(8):
        for j in range(12):
            cell = (slice(i * h // 8, (i + 1) * h // 8), slice(j * w // 12, (j + 1) * w // 12))
            sd = float(g[cell].std())
            if sd >= 6:                                   # плоские клетки (стена, небо) не считаем
                vals.append(float(lap[cell].var()) / sd ** 2)
    return float(np.percentile(vals, 90)) if vals else 0.0


def frame_metrics(rgb):
    """Все метрики одного кадра без эталона."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    f = rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "dark_share": float((gray < 20).mean()),
        "bright_share": float((gray > 245).mean()),
        "sharpness": float(cv2.Laplacian(smooth, cv2.CV_64F).var()),
        "saturation": float((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)).mean() / 3),
        "magenta": float(((r + b) / 2 - g).mean()),
        "black_cols": float((gray.mean(axis=0) < 8).mean()),
        "crisp": crispness(gray),
    }


def light_of(mtime):
    """День / сумерки / ночь по настоящему времени съёмки."""
    t = pd.Timestamp(mtime)
    h = t.hour + t.minute / 60
    if DAY_HOURS[0] <= h < DAY_HOURS[1]:
        return "day"
    if TWILIGHT_HOURS[0] <= h < TWILIGHT_HOURS[1]:
        return "twilight"
    return "night"


def add_flags(df):
    """Флаги-кандидаты. Пороги намеренно простые и видимые — их проверяем глазами и подкручиваем."""
    df["is_ir"] = df.saturation < 3                                   # ч/б кадр = ночной ИК-режим
    df["f_no_signal"] = (df.brightness < 8) & (df.contrast < 5)
    df["f_too_dark"] = ~df.f_no_signal & (df.brightness < 30) & (df.dark_share > 0.5)
    df["f_overexposed"] = df.bright_share > 0.2
    df["f_low_contrast"] = ~df.f_no_signal & (df.contrast < 18)
    # резкость сильно зависит от сцены и света -> «худшие 5%» отдельно для дня и ночи
    p5 = df.groupby("light").sharpness.transform(lambda s: s.quantile(0.05))
    df["f_blur"] = ~df.f_no_signal & (df.sharpness <= p5)
    df["f_magenta"] = (df.light == "day") & ~df.is_ir & (df.magenta > 12)
    df["f_letterbox"] = df.black_cols > 0.15
    return df


def review_sheet(df, flag, raw_dir, sort_col, ascending, out, n=24, cols=6):
    """Сетка кандидатов по флагу для проверки глазами."""
    rows = df[df[flag]].sort_values(sort_col, ascending=ascending).head(n)
    if rows.empty:
        return 0
    tw, th, lh = 320, 180, 20
    sheet = np.full((((len(rows) - 1) // cols + 1) * (th + lh), cols * tw, 3), 255, np.uint8)
    for i, (_, r) in enumerate(rows.iterrows()):
        rgb, _ = load_rgb(Path(raw_dir) / r.path)
        if rgb is None:
            continue
        thumb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        y, x = (i // cols) * (th + lh), (i % cols) * tw
        sheet[y + lh:y + lh + th, x:x + tw] = thumb
        label = f"{r.camera_id} {sort_col}={r[sort_col]:.1f} {r.light}"
        cv2.putText(sheet, label, (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_dir", help="папка части выгрузки")
    parser.add_argument("--part", type=int, required=True, help="номер части выгрузки")
    args = parser.parse_args()
    raw = Path(args.raw_dir)

    sample = pd.read_csv(DATA / f"sample_part{args.part}.csv")
    records = []
    for cam, frames in sample.groupby("camera_id"):
        key = frames[frames.role == "key"].iloc[0]
        rgb, size = load_rgb(raw / key.path)
        if rgb is None:
            records.append({"camera_id": cam, "path": key.path, "unreadable": True})
            continue
        rec = {"camera_id": cam, "group": key.group, "path": key.path, "mtime": key.mtime,
               "width": size[0], "height": size[1], "unreadable": False, **frame_metrics(rgb)}
        # зависание: первый и последний кадр серии совпадают пиксель в пиксель
        first, last = frames.iloc[0], frames.iloc[-1]
        rec["frozen"] = False
        if len(frames) > 1:
            a, _ = load_rgb(raw / first.path)
            b, _ = load_rgb(raw / last.path)
            rec["frozen"] = a is not None and b is not None and a.shape == b.shape and not np.any(a != b)
        records.append(rec)

    df = pd.DataFrame(records)
    df["light"] = df.mtime.map(light_of)
    df = add_flags(df)
    out = DATA / f"layer_a_part{args.part}.csv"
    df.to_csv(out, index=False)

    flags = [c for c in df.columns if c.startswith("f_")] + ["frozen"]
    print(f"cameras: {len(df)}, unreadable: {int(df.unreadable.sum())}")
    print("light:", df.light.value_counts().to_dict(), "| IR (b/w):", int(df.is_ir.sum()))
    for f in flags:
        print(f"{f:16s} {int(df[f].sum()):4d}")

    sheets = {"f_no_signal": ("brightness", True), "f_too_dark": ("brightness", True),
              "f_overexposed": ("bright_share", False), "f_low_contrast": ("contrast", True),
              "f_blur": ("sharpness", True), "f_magenta": ("magenta", False),
              "f_letterbox": ("black_cols", False)}
    for flag, (col, asc) in sheets.items():
        n = review_sheet(df, flag, raw, col, asc, DATA / f"review_{flag[2:]}.jpg")
        if n:
            print(f"review sheet: review_{flag[2:]}.jpg ({n})")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
