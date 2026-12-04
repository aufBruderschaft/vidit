"""Витрина: сетка выбранных камер с подписями по-русски (для слайдов и консультаций).

Запуск:
    python src/showcase.py "<путь к папке части>" --part 4 --out real_defects_part4.jpg \
        --cams "SKYANTARNIY#308=капли / конденсат" "MAMONOVO#6=ветки в кадре"
Кадр берётся ключевой (role=key) из data/sample_part{N}.csv.
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

DATA = Path(__file__).resolve().parent.parent / "data"
FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",          # Linux
              "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",      # macOS
              "C:/Windows/Fonts/arial.ttf"]                                 # Windows
TILE_W, TILE_H, LABEL_H, COLS = 480, 270, 34, 3


def load_font(size):
    """Шрифт с кириллицей: берём первый найденный, иначе стандартный."""
    for p in FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_dir", help="папка части выгрузки")
    parser.add_argument("--part", type=int, required=True)
    parser.add_argument("--out", required=True, help="имя файла в data/")
    parser.add_argument("--cams", nargs="+", required=True, help='пары "CAMERA_ID=подпись"')
    args = parser.parse_args()

    sample = pd.read_csv(DATA / f"sample_part{args.part}.csv")
    keys = sample[sample.role == "key"].set_index("camera_id")
    font = load_font(18)
    pairs = [c.split("=", 1) for c in args.cams]
    rows = (len(pairs) - 1) // COLS + 1
    sheet = Image.new("RGB", (COLS * TILE_W, rows * (TILE_H + LABEL_H)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (cam, label) in enumerate(pairs):
        x, y = (i % COLS) * TILE_W, (i // COLS) * (TILE_H + LABEL_H)
        img = Image.open(Path(args.raw_dir) / keys.loc[cam, "path"]).convert("RGB").resize((TILE_W, TILE_H))
        sheet.paste(img, (x, y + LABEL_H))
        draw.text((x + 6, y + 7), f"{cam} — {label}", fill="black", font=font)
    sheet.save(DATA / args.out, quality=88)
    print(f"saved: {DATA / args.out}")


if __name__ == "__main__":
    main()
