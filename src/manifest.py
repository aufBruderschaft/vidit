"""Manifest: по одной строке на файл-кадр - камера, группа, часть, НАСТОЯЩЕЕ время съёмки (mtime), размер.

Дата в именах файлов - фейковая сетка с шагом 2 часа, её нарисовал экспорт. Настоящее время
съёмки — mtime файла (совпадает со временем, впечатанным в кадр). Сохраняем его здесь один раз,
чтобы последующие копирования датасета не могли его потерять.

Запуск:
    python src/manifest.py "<путь к папке части>" --part 4
"""
import argparse
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

# Калининград круглый год UTC+2 (без перехода на летнее время) — фиксированный сдвиг, одинаковый результат на любом компьютере.
KGD = timezone(timedelta(hours=2))
IMAGE_EXT = (".jpeg", ".jpg")


def parse_name(name):
    """Разбор имени: 'PARADN2#11_2026_10_26_16_44_20.jpeg' -> ('PARADN2#11', 'PARADN2')."""
    stem = name.rsplit(".", 1)[0]
    parts = stem.split("_")
    camera_id = "_".join(parts[:-6])          # последние 6 кусков — фейковая дата
    group = camera_id.split("#")[0] if "#" in camera_id else "NUM"
    return camera_id, group


def build_manifest(raw_dir, part):
    rows = []
    with os.scandir(raw_dir) as entries:
        for entry in entries:
            if not entry.name.lower().endswith(IMAGE_EXT):
                continue                       # пропускаем .DS_Store и прочий мусор
            camera_id, group = parse_name(entry.name)
            st = entry.stat()
            rows.append({
                "path": entry.name,
                "camera_id": camera_id,
                "group": group,
                "part": part,
                "mtime": datetime.fromtimestamp(st.st_mtime, tz=KGD).isoformat(timespec="seconds"),
                "size_bytes": st.st_size,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_dir", help="папка одной части выгрузки")
    parser.add_argument("--part", type=int, required=True, help="номер части выгрузки (1-6)")
    args = parser.parse_args()

    df = build_manifest(args.raw_dir, args.part)
    df = df.sort_values(["camera_id", "mtime"]).reset_index(drop=True)

    out = Path(__file__).resolve().parent.parent / "data" / f"manifest_part{args.part}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)

    print(f"files: {len(df)}, cameras: {df['camera_id'].nunique()}, groups: {df['group'].nunique()}")
    print(f"time: {df['mtime'].min()} -> {df['mtime'].max()}")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
