"""Проверка синтетических дефектов глазами: один кадр -> сетка (строки = дефекты, столбцы = эталон и сила 1..5).

Запуск:
    python src/synth_preview.py "<путь к кадру.jpeg>"
Результат: data/synth_preview.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from synth import DEFECTS, make_pair, resize_to_work

TILE_W = 320    # ширина одной плитки в сетке, px
LABEL_H = 22    # высота полоски с подписью над плиткой, px


def tile(img, text):
    """Уменьшить кадр до ширины плитки и подписать сверху."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (TILE_W, int(h * TILE_W / w)), interpolation=cv2.INTER_AREA)
    canvas = np.full((small.shape[0] + LABEL_H, TILE_W, 3), 255, np.uint8)
    canvas[LABEL_H:] = small
    cv2.putText(canvas, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("frame")
    args = parser.parse_args()

    bgr = cv2.imread(args.frame)
    if bgr is None:
        raise SystemExit(f"can't read {args.frame}")
    img = resize_to_work(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    rows = []
    for defect in DEFECTS:
        reference, _ = make_pair(img, defect, 1)
        tiles = [tile(reference, f"{defect}: reference")]
        for s in range(1, 6):
            _, degraded = make_pair(img, defect, s)
            tiles.append(tile(degraded, f"{defect} s{s}"))
        rows.append(np.hstack(tiles))
    grid = np.vstack(rows)

    out = Path(__file__).resolve().parent.parent / "data" / "synth_preview.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"saved: {out}  ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    main()
