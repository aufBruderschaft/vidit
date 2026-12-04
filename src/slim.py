"""Копирует из части выгрузки только кадры, выбранные sample.py, — чтобы полную часть можно было удалить.

Весь конвейер (layer_a, model predict, stripes, findings) читает только кадры из data/sample_part{N}.csv,
это ~12 кадров на камеру (~2,7 ГБ на часть вместо ~11 ГБ).

Запуск:
    python src/slim.py "<папка части>" --part 3 --to "<новая папка>"
Можно прервать и запустить снова — уже скопированные файлы пропускаются.
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--to", required=True)
    args = ap.parse_args()

    src, dst = Path(args.raw_dir), Path(args.to)
    dst.mkdir(parents=True, exist_ok=True)
    paths = pd.read_csv(DATA / f"sample_part{args.part}.csv").path.unique()
    missing, done = [], 0
    for i, p in enumerate(paths, 1):
        a, b = src / p, dst / p
        if not a.exists():
            missing.append(p)
        elif not b.exists() or b.stat().st_size != a.stat().st_size:
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a, b)
        done += 1
        if i % 500 == 0:
            print(f"{i}/{len(paths)}", flush=True)
    print(f"готово: {done - len(missing)} кадров в {dst}; не найдено в исходной папке: {len(missing)}")
    if missing:
        print("первые пропавшие:", missing[:5])


if __name__ == "__main__":
    main()
