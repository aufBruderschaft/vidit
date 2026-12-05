"""Модель дефектов по одному кадру (без эталона и без истории камеры).

Идея: готовая модель CLIP превращает кадр в вектор признаков, сверху — простой классификатор
(logistic regression). Учим его на чистых кадрах наших камер, испорченных генератором synth.py:
разметка бесплатная, мы сами знаем, какой дефект и какой силы наложили.

Признаки кадра:
  clip_full — CLIP по всему кадру: общая картина (туман, темнота, засветка)
  clip_crop — CLIP по центральному квадрату: мелкие детали (лёгкий расфокус, капли)
  metrics   — 8 чисел слоя А (яркость, контраст, резкость, ...)

Честная проверка: train/test делим ПО КАМЕРАМ — модель не видела тестовые сцены.

Запуск по шагам:
    python src/model.py features "<папка части>" --part 4   # синтетика + признаки -> data/model_feats_part4.npz
    python src/model.py hard-normals "<папка части>" --part 4  # проверенные глазами «нормы» -> data/model_hard_part4.npz
    python src/model.py train --part 4                       # обучение + отчёт -> data/model.pkl, data/model_report.txt
    python src/model.py train --part 1,2,3,4 --tag v3 --compare model_v2.pkl   # на всех частях, рядом со старой
    python src/model.py predict "<папка части>" --part 4    # реальные кадры -> data/model_part4.csv
"""
import argparse
import hashlib
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer_a import frame_metrics  # noqa: E402
from synth import LABEL, center_view, degrade, resize_to_work  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# shift сюда не входит: сдвиг по одному кадру не увидеть, он только для слоя Б (нужен эталон)
TYPES = ["blur", "dirt", "frost", "fog", "spatter", "overexposed", "low_res_stream", "too_dark", "stripes", "branches", "cobweb"]
METRICS = ["brightness", "contrast", "dark_share", "bright_share", "sharpness", "saturation", "magenta", "black_cols"]
EXTRA_NORMALS = 3          # ещё кадры той же камеры как «норма» (другие моменты серии)
TEST_SHARE = 0.25
TRAIN_LEVELS = 2           # сколько случайных уровней силы на каждый дефект в train (в test — все 5)
# камеры, которые мы глазами признали дефектными / подозрительными: в «чистые» их не берём
KNOWN_BAD = {
    "SKYANTARNIY#308", "SKYANTARNIY#143", "POBEDI32#82", "MAMONOVO#6", "MAMONOVO#9", "MAMONOVO#12",
    "KALININGRADSKAY#3", "MAMONOVO#7", "POBEDI32#37", "PARADN2#37", "ZELENOGRADSK#109",
    "SKYANTARNIY#13", "SKYANTARNIY#211", "SKYANTARNIY#27", "KALININGRADSKAY#13",
}
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def split_of(cam):
    """Стабильное разбиение по камерам: камера всегда целиком в train или целиком в test."""
    h = int(hashlib.md5(str(cam).encode()).hexdigest(), 16) % 100
    return "test" if h < TEST_SHARE * 100 else "train"


def load_work(path):
    """Кадр -> RGB рабочей ширины (960 px) или None, если файл не читается."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    return resize_to_work(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def views(rgb):
    """Два входа для CLIP: весь кадр (сжатый в квадрат 224) и центральный квадрат (детали крупнее)."""
    h, w = rgb.shape[:2]
    full = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    s = int(min(h, w) * 0.6)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = cv2.resize(rgb[y0:y0 + s, x0:x0 + s], (224, 224), interpolation=cv2.INTER_AREA)
    return full, crop


def describe(img):
    """Всё, что нужно модели от одного кадра: метрики слоя А + два вида для CLIP."""
    full, crop = views(img)
    m = frame_metrics(img)
    return [m[k] for k in METRICS], full, crop


def make_samples(task):
    """Одна чистая камера -> примеры: норма (несколько кадров) + каждый дефект на нескольких уровнях."""
    cam, split, key_path, extra_paths, seed, types, with_normals = task
    rng = np.random.default_rng(seed)
    out = []
    rgb = load_work(key_path)
    if rgb is None:
        return out
    ref = center_view(rgb)                      # тот же вид, что у эталонов в synth.make_pair
    if with_normals:
        out.append((cam, split, "normal", "normal", 0, *describe(ref)))
    for p in (extra_paths if with_normals else []):
        x = load_work(p)
        if x is not None:
            out.append((cam, split, "normal", "normal", 0, *describe(center_view(x))))
    for t in types:
        levels = [1, 2, 3, 4, 5] if split == "test" else rng.choice(5, TRAIN_LEVELS, replace=False) + 1
        for s in levels:
            bad = degrade(ref, t, int(s), seed=int(seed * 10 + s))
            out.append((cam, split, LABEL[t], t, int(s), *describe(bad)))
    return out


def load_clip():
    """CLIP ViT-B/32 (open_clip, веса LAION-2B). Работает локально, кадры никуда не уходят."""
    import open_clip
    import torch
    torch.set_num_threads(4)
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.eval()
    return model, open_clip.get_tokenizer("ViT-B-32")


def embed(model, imgs):
    """Список RGB 224x224 -> нормированные векторы CLIP (n x 512)."""
    import torch
    x = (np.stack(imgs).astype(np.float32) / 255 - CLIP_MEAN) / CLIP_STD
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    with torch.no_grad():
        e = model.encode_image(x)
    e = e / e.norm(dim=-1, keepdim=True)
    return e.numpy().astype(np.float32)


def clean_cameras(part):
    """Камеры без флагов слоя А и не из списка KNOWN_BAD — из них делаем синтетику."""
    la = pd.read_csv(DATA / f"layer_a_part{part}.csv", dtype={"camera_id": str})
    flags = [c for c in la.columns if c.startswith("f_")]
    flagged = la[flags].fillna(False).astype(bool).any(axis=1) | la["unreadable"].fillna(False).astype(bool)
    return sorted(set(la.loc[~flagged, "camera_id"]) - KNOWN_BAD)


def cmd_features(args):
    """Синтетика + признаки. Считается кусками и умеет продолжать с места остановки
    (если прервать или упереться в --budget, повторный запуск досчитает остальное)."""
    sample = pd.read_csv(DATA / f"sample_part{args.part}.csv", dtype={"camera_id": str})
    cams = clean_cameras(args.part)
    raw = Path(args.raw_dir)
    types = args.types.split(",") if args.types else TYPES
    tasks = []
    for i, cam in enumerate(cams):
        fr = sample[sample.camera_id == cam].sort_values("idx")
        key = fr.loc[fr.role == "key", "path"].iloc[0]
        others = fr.loc[fr.role != "key", "path"].tolist()
        pick = [others[j] for j in np.linspace(0, len(others) - 1, EXTRA_NORMALS).astype(int)] if others else []
        tasks.append((cam, split_of(cam), str(raw / key), [str(raw / p) for p in pick], i, types, not args.tag))

    tag = f"_{args.tag}" if args.tag else ""
    chunk_dir = DATA / f"model_chunks_part{args.part}{tag}"
    chunk_dir.mkdir(exist_ok=True)
    step = args.workers * 2
    todo = [c for c in range(0, len(tasks), step) if not (chunk_dir / f"{c:05d}.npz").exists()]
    print(f"чистых камер: {len(cams)} (test: {sum(t[1] == 'test' for t in tasks)}), "
          f"кусков осталось: {len(todo)} из {len(range(0, len(tasks), step))}", flush=True)

    if todo:
        model, _ = load_clip()
        t0 = time.time()
        with Pool(args.workers) as pool:
            for c in todo:
                if args.budget and time.time() - t0 > args.budget:
                    print("бюджет времени исчерпан — запустите ещё раз, продолжит с места остановки")
                    return
                samples = [s for res in pool.map(make_samples, tasks[c:c + step]) for s in res]
                pd.DataFrame([s[:5] for s in samples], columns=["camera_id", "split", "label", "synth", "severity"]
                             ).to_csv(chunk_dir / f"{c:05d}.csv", index=False)
                np.savez(chunk_dir / f"{c:05d}.npz",          # npz пишем последним: он отмечает, что кусок готов
                         full=embed(model, [s[6] for s in samples]), crop=embed(model, [s[7] for s in samples]),
                         metrics=np.array([s[5] for s in samples], np.float32))
                print(f"кусок {c}: {min(c + step, len(tasks))}/{len(tasks)} камер, {time.time() - t0:.0f} с", flush=True)

    # все куски готовы -> склеиваем в один файл признаков
    parts = sorted(chunk_dir.glob("*.npz"))
    arrs = [np.load(f) for f in parts]
    np.savez_compressed(DATA / f"model_feats_part{args.part}{tag}.npz",
                        **{k: np.concatenate([a[k] for a in arrs]) for k in ("full", "crop", "metrics")})
    pd.concat([pd.read_csv(f.with_suffix(".csv"), dtype={"camera_id": str}) for f in parts]).to_csv(
        DATA / f"model_meta_part{args.part}{tag}.csv", index=False)
    print("сохранено:", DATA / f"model_feats_part{args.part}{tag}.npz")


def cmd_hard_normals(args):
    """«Трудные нормы»: камеры, которые слой А отметил, а проверка глазами признала нормальными
    (тёмный стадион ночью, стеклянные двери...). Без них модель не видит такие сцены как норму."""
    sample = pd.read_csv(DATA / f"sample_part{args.part}.csv", dtype={"camera_id": str})
    cams = sorted(set(sample.camera_id) - set(clean_cameras(args.part)) - KNOWN_BAD)
    raw = Path(args.raw_dir)
    rows, metr, imgs_f, imgs_c = [], [], [], []
    for cam in cams:
        fr = sample[sample.camera_id == cam].sort_values("idx")
        paths = fr.path.tolist()
        for j in np.linspace(0, len(paths) - 1, EXTRA_NORMALS + 1).astype(int):
            img = load_work(raw / paths[j])
            if img is None:
                continue
            m, full, crop = describe(center_view(img))
            rows.append((cam, split_of(cam), "normal", "hard_normal", 0))
            metr.append(m), imgs_f.append(full), imgs_c.append(crop)
    model, _ = load_clip()
    np.savez(DATA / f"model_hard_part{args.part}.npz", full=embed(model, imgs_f), crop=embed(model, imgs_c),
             metrics=np.array(metr, np.float32))
    pd.DataFrame(rows, columns=["camera_id", "split", "label", "synth", "severity"]).to_csv(
        DATA / f"model_hard_part{args.part}.csv", index=False)
    print(f"трудных норм: {len(cams)} камер, {len(rows)} кадров")


def feature_matrix(full, crop, metrics):
    """Склеиваем признаки. Резкость — в логарифм: у неё разброс на порядки."""
    m = metrics.copy()
    i = METRICS.index("sharpness")
    m[:, i] = np.log1p(m[:, i])
    return np.hstack([full, crop, m])


def cmd_train(args):
    """Обучение. Порог тревоги подбираем на отдельных камерах (validation), а не на test:
    так цифра ложных тревог на test остаётся честной."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    parts = [int(x) for x in str(args.part).split(",")]
    tag = f"_{args.tag}" if args.tag else ""
    # по каждой части: основной набор + доп. наборы новых дефектов (model_feats_partN_<имя>.npz) + трудные нормы
    files = []
    for part in parts:
        files.append((part, DATA / f"model_feats_part{part}.npz", DATA / f"model_meta_part{part}.csv"))
        for extra in sorted(DATA.glob(f"model_feats_part{part}_*.npz")):
            files.append((part, extra, DATA / extra.name.replace("model_feats", "model_meta").replace(".npz", ".csv")))
        hard = DATA / f"model_hard_part{part}.npz"
        if hard.exists():
            files.append((part, hard, hard.with_suffix(".csv")))
    Xs, metas = [], []
    for part, fx, fm in files:
        f = np.load(fx)
        Xs.append(feature_matrix(f["full"], f["crop"], f["metrics"]))
        m = pd.read_csv(fm, dtype={"camera_id": str})
        m["part"] = part
        metas.append(m)
    X, meta = np.vstack(Xs), pd.concat(metas, ignore_index=True)
    keep = ~meta.camera_id.isin(KNOWN_BAD).values          # камеры, где глазами нашли дефект, «нормой» быть не могут
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    tr = (meta.split == "train").values
    te = (meta.split == "test").values
    val = tr & meta.camera_id.map(lambda c: int(hashlib.md5((c + "val").encode()).hexdigest(), 16) % 5 == 0).values
    fit = tr & ~val

    scaler = StandardScaler().fit(X[fit])
    clf = LogisticRegression(max_iter=3000, C=args.C, class_weight="balanced")
    # «трудные нормы» (тёмный стадион, фары — проверены глазами) с весом: при обучении на многих частях их доля
    # иначе падает, и модель снова путает тёмные ночные сцены с поломкой
    w = np.where(meta.synth.values == "hard_normal", args.hard_weight, 1.0)
    clf.fit(scaler.transform(X[fit]), meta.label[fit], sample_weight=w[fit])
    ni = list(clf.classes_).index("normal")

    # порог: на чистых кадрах validation-камер тревога не чаще, чем в args.fpr случаев
    p_val = 1 - clf.predict_proba(scaler.transform(X[val]))[:, ni]
    thr = float(np.quantile(p_val[meta.label[val].values == "normal"], 1 - args.fpr))
    # сила дефекта 1..5 — отдельная простая регрессия по тем же признакам (только испорченные кадры)
    from sklearn.linear_model import Ridge
    d = fit & (meta.label != "normal").values
    sev = Ridge(alpha=10.0).fit(scaler.transform(X[d]), meta.severity[d])
    with open(DATA / f"model{tag}.pkl", "wb") as fh:
        pickle.dump({"scaler": scaler, "clf": clf, "severity": sev, "metrics": METRICS, "threshold": thr}, fh)

    t = meta[te].copy()
    P = clf.predict_proba(scaler.transform(X[te]))
    t["p_defect"] = 1 - P[:, ni]
    t["found"] = t.p_defect > thr
    P[:, ni] = -1                                           # тип = самый вероятный из дефектов
    t["pred_type"] = np.array(clf.classes_)[P.argmax(axis=1)]

    lines = [f"камеры: обучение {meta[fit].camera_id.nunique()}, подбор порога {meta[val].camera_id.nunique()}, "
             f"проверка {t.camera_id.nunique()} (все три набора — разные камеры)",
             f"порог тревоги p_defect > {thr:.2f} (цель: ложных тревог ~{args.fpr:.0%})", ""]
    norm, bad = t[t.label == "normal"], t[t.label != "normal"]
    lines.append(f"ЛОЖНЫЕ ТРЕВОГИ на чистых кадрах проверочных камер: {norm.found.mean():.1%} "
                 f"({norm.found.sum()} из {len(norm)})")
    hn = norm[norm.synth == "hard_normal"]
    if len(hn):
        lines.append(f"  из них на «трудных нормах» (тёмный стадион и т.п.): {hn.found.mean():.1%} "
                     f"({hn.found.sum()} из {len(hn)})")
    found = bad[bad.found]
    lines.append(f"ТИП верный среди пойманных дефектов: {(found.pred_type == found.label).mean():.1%}")
    d_te = te & (meta.label != "normal").values
    err = np.abs(np.clip(np.round(sev.predict(scaler.transform(X[d_te]))), 1, 5) - meta.severity[d_te])
    lines.append(f"СИЛА дефекта: точно в {(err == 0).mean():.0%}, ошибка не больше 1 уровня в {(err <= 1).mean():.0%}")
    lines.append("")
    lines.append("ОБНАРУЖЕНИЕ, % по силе дефекта 1..5:")
    tab = bad.pivot_table(index="synth", columns="severity", values="found", aggfunc="mean").mul(100).round(0)
    tab.loc["ВСЕ ВМЕСТЕ"] = bad.groupby("severity").found.mean().mul(100).round(0)
    lines.append(tab.to_string())
    lines.append("")
    lines.append("С какого уровня ловим (обнаружение >= 80%):")
    for name, row in tab.iterrows():
        ok = [lvl for lvl, v in row.items() if v >= 80]
        lines.append(f"  {name:15s} {('с уровня ' + str(min(ok))) if ok else 'не ловим уверенно'}")
    lines.append("")
    lines.append("ТИП среди пойманных: строки — правда, столбцы — ответ модели (доля, %):")
    lines.append((pd.crosstab(found.label, found.pred_type, normalize="index") * 100).round(0).to_string())
    if len(parts) > 1:                                      # та же проверка — отдельно по каждой части
        lines.append("")
        lines.append("ПО ЧАСТЯМ (проверочные камеры каждой части):")
        for part, g in t.groupby("part"):
            lines.append(f"  часть {part}: {summary(g, 'found', 'pred_type')}")
    if args.compare:                                        # старая модель на тех же проверочных кадрах
        with open(DATA / args.compare, "rb") as fh:
            old = pickle.load(fh)
        Po = old["clf"].predict_proba(old["scaler"].transform(X[te]))
        oi = list(old["clf"].classes_).index("normal")
        t["old_found"] = (1 - Po[:, oi]) > old["threshold"]
        Po[:, oi] = -1
        t["old_type"] = np.array(old["clf"].classes_)[Po.argmax(axis=1)]
        lines.append("")
        lines.append(f"СРАВНЕНИЕ на тех же проверочных кадрах: {args.compare} -> model{tag}.pkl")
        for name, g in [("все части", t)] + [(f"часть {p}", g) for p, g in t.groupby("part")]:
            lines.append(f"  {name}:")
            lines.append(f"    было:  {summary(g, 'old_found', 'old_type')}")
            lines.append(f"    стало: {summary(g, 'found', 'pred_type')}")
    report = "\n".join(lines)
    (DATA / f"model_report{tag}.txt").write_text(report, encoding="utf-8")
    print(report)


def summary(g, found, ptype):
    """Одна строка: ложные тревоги на чистых кадрах, доля пойманных дефектов, верный тип среди пойманных."""
    n, b = g[g.label == "normal"], g[g.label != "normal"]
    c = b[b[found]]
    return (f"ложных {n[found].mean():.1%} ({int(n[found].sum())} из {len(n)}), "
            f"поймано {b[found].mean():.0%}, тип верный {(c[ptype] == c.label).mean():.1%}")


def pick_frames(fr, n):
    """n кадров камеры, разнесённых по всей серии (~12 минут): ключевой + равномерно остальные.
    Зачем: дефект камеры держится всю серию, а дождь, фары, человек или грузовик — нет."""
    fr = fr.sort_values("mtime")
    key = fr[fr.role == "key"].head(1)
    if n <= 1 or len(fr) <= n:
        return key if n <= 1 else fr
    rest = fr[fr.role != "key"]
    pos = np.unique(np.linspace(0, len(rest) - 1, n - 1).round().astype(int))
    return pd.concat([key, rest.iloc[pos]])


def aggregate(frames, threshold, need):
    """Кадры -> одна строка на камеру. Тревога только если дефект есть минимум на need кадрах серии."""
    rows = []
    for cam, g in frames.groupby("camera_id"):
        al = g[g.alarm]
        # тип — тот, что чаще всего на тревожных кадрах (если тревог нет — на всех), при равенстве — увереннее
        src = al if len(al) else g
        top = src.groupby("top_defect").p_defect.agg(["size", "sum"]).sort_values(["size", "sum"]).index[-1]
        t = pd.to_datetime(g.mtime)
        rows.append({"camera_id": cam, "p_defect": round(float(g.p_defect.median()), 3),
                     "alarm": bool(len(al) >= min(need, len(g))), "top_defect": top,
                     "p_top": round(float(g[g.top_defect == top].p_top.median()), 3),
                     "severity": int(round(src.severity.median())), "p_outdoor": round(float(g.p_outdoor.median()), 3),
                     "n_frames": len(g), "n_alarm": len(al), "n_suspect": int((g.p_defect > 0.5).sum()),
                     "p_defect_min": round(float(g.p_defect.min()), 3),
                     "span_min": round((t.max() - t.min()).total_seconds() / 60, 1)})
    return pd.DataFrame(rows)


def cmd_predict(args):
    import torch
    tag = f"_{args.tag}" if args.tag else ""
    with open(DATA / f"model{tag}.pkl", "rb") as fh:
        m = pickle.load(fh)
    sample = pd.read_csv(DATA / f"sample_part{args.part}.csv", dtype={"camera_id": str})
    todo = pd.concat([pick_frames(fr, args.frames) for _, fr in sample.groupby("camera_id")]).reset_index(drop=True)
    # покадровые результаты копятся в файле: прогон можно прервать (--budget) и продолжить с того же места
    fpath = DATA / f"model_frames_part{args.part}{tag}.csv"
    done = set(pd.read_csv(fpath).path) if fpath.exists() else set()
    todo = todo[~todo.path.isin(done)]
    print(f"кадров к проверке: {len(todo)} (уже готово: {len(done)})", flush=True)
    raw = Path(args.raw_dir)
    t0 = time.time()

    if len(todo):
        model, tok = load_clip()
        # zero-shot «улица / помещение» той же моделью CLIP, без обучения
        prompts = ["a photo from an outdoor street security camera", "a photo from an indoor security camera"]
        with torch.no_grad():
            txt = model.encode_text(tok(prompts))
        txt = (txt / txt.norm(dim=-1, keepdim=True)).numpy()
        batch = []

        def flush():
            F = embed(model, [b[2] for b in batch])
            C = embed(model, [b[3] for b in batch])
            X = feature_matrix(F, C, np.array([b[1] for b in batch], np.float32))
            Xs = m["scaler"].transform(X)
            P = m["clf"].predict_proba(Xs)
            S = np.clip(np.round(m["severity"].predict(Xs)), 1, 5).astype(int)
            cls = list(m["clf"].classes_)
            logits = 100 * F @ txt.T
            p_out = np.exp(logits[:, 0] - logits.max(axis=1)) / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)
            rows = []
            for b, p, po, sv in zip(batch, P, p_out, S):
                top = [cls[i] for i in np.argsort(-p) if cls[i] != "normal"][0]
                pd_ = 1 - p[cls.index("normal")]
                rows.append({"camera_id": b[0][0], "path": b[0][1], "mtime": b[0][2], "role": b[0][3],
                             "p_defect": round(float(pd_), 3), "alarm": bool(pd_ > m["threshold"]), "top_defect": top,
                             "p_top": round(float(p[cls.index(top)]), 3), "severity": int(sv), "p_outdoor": round(float(po), 3)})
            pd.DataFrame(rows).to_csv(fpath, mode="a", header=not fpath.exists(), index=False)
            batch.clear()

        n = 0
        for _, r in todo.iterrows():
            img = load_work(raw / r.path)
            if img is not None:
                batch.append(((r.camera_id, r.path, r.mtime, r.role), *describe(center_view(img))))
            n += 1
            if len(batch) >= 32:
                flush()
                print(f"  {n}/{len(todo)} кадров, {n / (time.time() - t0):.2f} кадр/с", flush=True)
                if args.budget and time.time() - t0 > args.budget:
                    print("остановка по --budget, запустите ещё раз — продолжит", flush=True)
                    return
        if batch:
            flush()
        print(f"проверено {n} кадров за {time.time() - t0:.0f} с ({n / max(1e-9, time.time() - t0):.2f} кадр/с)")

    frames = pd.read_csv(fpath, dtype={"camera_id": str})
    out = aggregate(frames, m["threshold"], args.need)
    out = out.merge(sample.drop_duplicates("camera_id")[["camera_id", "group"]], on="camera_id")
    out.to_csv(DATA / f"model_part{args.part}{tag}.csv", index=False)
    print(f"сохранено: data/model_part{args.part}{tag}.csv, камер: {len(out)}; тревога = дефект минимум на {args.need} кадрах серии")
    print(f"тревог: {out.alarm.sum()} из {len(out)}")
    print(out[out.camera_id.isin(KNOWN_BAD)].sort_values("p_defect", ascending=False).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("features")
    a.add_argument("raw_dir")
    a.add_argument("--part", type=int, required=True)
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--budget", type=int, default=0, help="остановиться через N секунд (потом продолжить)")
    a.add_argument("--types", default="", help="только эти дефекты через запятую (например stripes,branches)")
    a.add_argument("--tag", default="", help="имя дополнительного набора: без нормальных кадров, файлы с суффиксом _tag")
    b = sub.add_parser("train")
    b.add_argument("--part", required=True, help="номер части или несколько через запятую: 1,2,3,4")
    b.add_argument("--tag", default="", help="имя версии: model_<tag>.pkl, model_report_<tag>.txt (без него — model.pkl)")
    b.add_argument("--hard-weight", type=float, default=1.0, help="вес «трудных норм» при обучении (1 — как остальные)")
    b.add_argument("--compare", default="", help="старая модель для сравнения на тех же кадрах, например model_v2.pkl")
    b.add_argument("--C", type=float, default=0.05, help="сила регуляризации (меньше = проще модель)")
    b.add_argument("--fpr", type=float, default=0.05, help="допустимая доля ложных тревог на чистых кадрах")
    h = sub.add_parser("hard-normals")
    h.add_argument("raw_dir")
    h.add_argument("--part", type=int, required=True)
    c = sub.add_parser("predict")
    c.add_argument("raw_dir")
    c.add_argument("--part", type=int, required=True)
    c.add_argument("--frames", type=int, default=5, help="кадров на камеру, разнесённых по серии")
    c.add_argument("--need", type=int, default=4, help="тревога, только если дефект минимум на стольких кадрах")
    c.add_argument("--budget", type=int, default=0, help="остановиться через N секунд (потом продолжить)")
    c.add_argument("--tag", default="", help="какую модель взять: model_<tag>.pkl; файлы результата с суффиксом _<tag>")
    args = ap.parse_args()
    {"features": cmd_features, "hard-normals": cmd_hard_normals, "train": cmd_train, "predict": cmd_predict}[args.cmd](args)
