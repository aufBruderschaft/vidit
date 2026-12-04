"""Синтетические дефекты камер: degrade(кадр, дефект, сила) -> испорченный кадр.

Каждому типу дефекта из словаря в README соответствует физически осмысленная порча.
Большая часть берётся из `imagecorruptions` (бенчмарк ImageNet-C, 5 уровней силы);
то, чего там нет (сдвиг, темнота, ослабленный иней), реализовано здесь.
Ветки / паутина / зависание добавятся позже (нужны реальные наложения / серии кадров).
"""
import cv2
import numpy as np

# imagecorruptions 1.1.2 всё ещё использует np.float_, удалённый в NumPy 2.0 -> возвращаем псевдоним
if not hasattr(np, "float_"):
    np.float_ = np.float64

from imagecorruptions import corrupt  # noqa: E402

# рабочая ширина: кадры камер от 720 до 3840 px, а порча настроена примерно на 1000 px
WORK_WIDTH = 960

# наш тип дефекта -> имя порчи в imagecorruptions (None = реализовано ниже)
DEFECTS = {
    "blur": "defocus_blur",          # расфокус
    "dirt": "contrast",              # пыль / плёнка на объективе -> падает контраст
    "frost": None,                   # лёд / иней на объективе (ослабленное наложение frost из IC)  (тип droplets_frost)
    "fog": "fog",                    # конденсат / запотевший объектив   (тип droplets_frost)
    "spatter": "spatter",            # капли воды (1-3) / грязь (4-5) (тип droplets_frost / dirt)
    "overexposed": "brightness",     # блик / засветка
    "low_res_stream": "pixelate",    # дополнительный поток / плохое разрешение
    "too_dark": None,                # отказ ИК-подсветки / нет освещения ночью
    "shift": None,                   # ракурс ушёл от эталона
}

# каким типом дефекта из README считается каждая синтетическая порча (правильный ответ для проверки)
LABEL = {
    "blur": "blur", "dirt": "dirt", "frost": "droplets_frost", "fog": "droplets_frost",
    "spatter": "droplets_frost", "overexposed": "overexposed",
    "low_res_stream": "low_res_stream", "too_dark": "too_dark", "shift": "shift",
}


def resize_to_work(img):
    h, w = img.shape[:2]
    if w == WORK_WIDTH:
        return img
    scale = WORK_WIDTH / w
    return cv2.resize(img, (WORK_WIDTH, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _too_dark(img, severity, rng):
    factor = [0.6, 0.45, 0.3, 0.2, 0.12][severity - 1]      # меньше света
    sigma = [3, 5, 8, 10, 12][severity - 1]                 # больше шума сенсора (усиление)
    out = img.astype(np.float32) * factor + rng.normal(0, sigma, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


CROP = 0.8   # эталонный вид = центральные 80% кадра; сдвинутые виды — другие вырезки по 80%


def center_view(img):
    """Эталонный вид для синтетических пар: центральная вырезка CROP, растянутая обратно до полного размера."""
    h, w = img.shape[:2]
    ch, cw = int(h * CROP), int(w * CROP)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_AREA)


def _shifted_view(img, severity, rng):
    """Тот же кадр, но камера «сдвинулась»: небольшой поворот + смещённая вырезка. Только реальные пиксели, без краёв."""
    h, w = img.shape[:2]
    angle = 0.6 * severity * rng.choice([-1, 1])                  # 0.6 градуса на уровень
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    ch, cw = int(h * CROP), int(w * CROP)
    dx = int(w * 0.012 * severity) * rng.choice([-1, 1])          # 1,2% ширины на уровень
    dy = int(h * 0.006 * severity) * rng.choice([-1, 1])
    y0, x0 = (h - ch) // 2 + dy, (w - cw) // 2 + dx
    return cv2.resize(rotated[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_AREA)


def _frost(img, severity):
    alpha = [0.15, 0.3, 0.45, 0.6, 0.75][severity - 1]           # насколько объектив покрыт льдом
    frosted = np.asarray(corrupt(img, corruption_name="frost", severity=min(severity, 3)))
    if frosted.shape[:2] != img.shape[:2]:
        frosted = cv2.resize(frosted, (img.shape[1], img.shape[0]))
    out = img.astype(np.float32) * (1 - alpha) + frosted.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade(img, defect, severity, seed=0):
    """Наложить негеометрический дефект на img (RGB uint8, WORK_WIDTH). severity 1..5.
    Для 'shift' используйте make_pair(): сдвинутой камере нужен полный исходный кадр."""
    if defect not in DEFECTS:
        raise ValueError(f"unknown defect: {defect}")
    if not 1 <= severity <= 5:
        raise ValueError("severity must be 1..5")
    if defect == "shift":
        raise ValueError("use make_pair() for 'shift'")
    rng = np.random.default_rng(seed)
    np.random.seed(seed)                                    # imagecorruptions берёт глобальный генератор случайных чисел
    if defect == "too_dark":
        return _too_dark(img, severity, rng)
    if defect == "frost":
        return _frost(img, severity)
    out = np.asarray(corrupt(img, corruption_name=DEFECTS[defect], severity=severity))
    if out.shape[:2] != img.shape[:2]:                      # некоторые виды порчи меняют размер
        out = cv2.resize(out, (img.shape[1], img.shape[0]))
    return out.astype(np.uint8)


def make_pair(frame, defect, severity, seed=0):
    """frame: чистый RGB-кадр шириной WORK_WIDTH -> (эталон, испорченный), оба одного размера.
    Эталон всегда center_view(frame), поэтому все пары сравниваются в одинаковых условиях."""
    reference = center_view(frame)
    if defect == "shift":
        rng = np.random.default_rng(seed)
        return reference, _shifted_view(frame, severity, rng)
    return reference, degrade(reference, defect, severity, seed)
