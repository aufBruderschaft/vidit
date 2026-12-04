"""Проверка одного кадра «как есть»: правила слоя А + модель (src/model.py).
Нужна серверу для открытых камер: там нет серии, метаданных и времени съёмки — только картинка."""
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import DATA, describe, embed, feature_matrix, load_clip  # noqa: E402
from synth import center_view, resize_to_work  # noqa: E402

_cache = {}


def _models():
    """CLIP и наш классификатор грузим один раз, при первой проверке (несколько секунд)."""
    if not _cache:
        clip, _ = load_clip()
        with open(DATA / "model.pkl", "rb") as fh:
            _cache.update(clip=clip, m=pickle.load(fh))
    return _cache["clip"], _cache["m"]


def check_jpeg(data: bytes):
    """JPEG-байты -> {status, defect, severity, confidence, brightness}. Статусы те же, что в findings.json."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"status": "unknown", "defect": None, "confidence": None, "note": "кадр не читается"}
    img = center_view(resize_to_work(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    metrics, full, crop = describe(img)
    clip, m = _models()
    X = m["scaler"].transform(feature_matrix(embed(clip, [full]), embed(clip, [crop]), np.array([metrics], np.float32)))
    p = m["clf"].predict_proba(X)[0]
    cls = list(m["clf"].classes_)
    p_def = float(1 - p[cls.index("normal")])
    p[cls.index("normal")] = -1
    top = cls[int(p.argmax())]
    sev = int(np.clip(np.round(m["severity"].predict(X)[0]), 1, 5))
    brightness = metrics[0]
    if brightness < 8:
        return {"status": "red", "defect": "too_dark", "severity": 5, "confidence": 0.85, "brightness": brightness}
    if p_def > m["threshold"]:
        status = "red" if sev >= 3 else "yellow"
    elif p_def > 0.7:
        status = "yellow"
    else:
        return {"status": "green", "defect": None, "severity": 0, "confidence": round(1 - p_def, 2), "brightness": brightness}
    return {"status": status, "defect": top, "severity": sev, "confidence": round(p_def, 2), "brightness": brightness}
