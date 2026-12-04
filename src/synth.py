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
    "stripes": None,                 # горизонтальные полосы-помехи (питание / наводки), чаще ночью
    "branches": None,                # ветки и листва прямо перед объективом
    "cobweb": None,                  # паутина на куполе: по словам эксплуатации — самая частая жалоба
}

# каким типом дефекта из README считается каждая синтетическая порча (правильный ответ для проверки)
LABEL = {
    "blur": "blur", "dirt": "dirt", "frost": "droplets_frost", "fog": "droplets_frost",
    "spatter": "droplets_frost", "overexposed": "overexposed",
    "low_res_stream": "low_res_stream", "too_dark": "too_dark", "shift": "shift",
    "stripes": "stripes", "branches": "branches", "cobweb": "cobweb",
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


def _stripes(img, severity, rng):
    """Горизонтальные полосы-помехи: яркость гуляет по строкам с периодом 1/12–1/4 высоты кадра.
    Так выглядят наводки по питанию на ночных кадрах (MAMONOVO#12, KALININGRADSKAY#3)."""
    h = img.shape[0]
    amp = [0.12, 0.2, 0.3, 0.42, 0.55][severity - 1]
    wave = np.sin(2 * np.pi * np.arange(h) / rng.uniform(h / 12, h / 4) + rng.uniform(0, 2 * np.pi))
    if rng.random() < 0.5:
        wave = np.tanh(3 * wave)                                 # иногда полосы с резкими краями
    wave = wave[:, None, None]
    out = img.astype(np.float32) * (1 + 0.5 * amp * wave) + 60 * amp * wave   # работает и на тёмных кадрах
    out += rng.normal(0, 2 + severity, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _grow(mask, x, y, ang, length, thick, depth, rng, leaves):
    """Рекурсивно рисуем ветку: отрезки с небольшим изгибом, толщина убывает, иногда — ответвление."""
    steps = max(3, int(length / 25))
    for _ in range(steps):
        nx, ny = x + np.cos(ang) * length / steps, y + np.sin(ang) * length / steps
        cv2.line(mask, (int(x), int(y)), (int(nx), int(ny)), 1.0, max(1, int(thick)), cv2.LINE_AA)
        if leaves and rng.random() < 0.35:                       # листья — эллипсы вдоль ветки
            cv2.ellipse(mask, (int(nx), int(ny)), (int(thick * 2.5 + 4), int(thick + 2)),
                        float(rng.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA)
        if depth > 0 and rng.random() < 0.25:
            _grow(mask, nx, ny, ang + rng.choice([-1, 1]) * rng.uniform(0.4, 1.0), length * 0.5, thick * 0.6, depth - 1, rng, leaves)
        x, y, ang, thick = nx, ny, ang + rng.normal(0, 0.18), thick * 0.93


def _branches(img, severity, rng):
    """Ветки перед объективом. Ночью их засвечивает ИК-подсветка (светлые), днём — тёмные силуэты.
    Близко к объективу они почти всегда не в фокусе, поэтому силу размытия выбираем случайно."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    leaves = rng.random() < 0.5
    for _ in range([1, 2, 3, 4, 6][severity - 1]):
        side = rng.integers(3)                                   # растут сверху или с боков
        x, y = (rng.uniform(0, w), 0.0) if side == 0 else ((0.0 if side == 1 else float(w)), rng.uniform(0, h * 0.7))
        ang = np.arctan2(h / 2 - y, w / 2 - x) + rng.normal(0, 0.5)
        thick = rng.uniform(6, 16) * w / 960 * [1, 1.2, 1.5, 1.8, 2.2][severity - 1]
        _grow(mask, x, y, ang, rng.uniform(0.35, 0.8) * w, thick, 3, rng, leaves)
    sigma = rng.choice([0.8, 3, 6, 10]) * w / 960
    if sigma > 1:                                                # размытые ветки — мягкие пятна, но не прозрачные
        mask = cv2.GaussianBlur(mask, (0, 0), sigma)
        mask = mask / max(float(mask.max()), 1e-6) * 1.3
    alpha = (np.clip(mask, 0, 1) * rng.uniform(0.85, 1.0))[..., None]
    night = img.mean() < 90
    color = rng.uniform(190, 245) if night else rng.uniform(15, 60)
    out = img.astype(np.float32) * (1 - alpha) + color * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _web_line(mask, a, b, sag, thick, rng, value=1.0):
    """Нить от a до b: провисает (sag — доля длины) и чуть дрожит, как настоящая, а не по линейке."""
    t = np.linspace(0, 1, 12)[:, None]
    p = np.array(a) * (1 - t) + np.array(b) * t
    d = np.array(b) - np.array(a)
    nrm = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-6)
    p = p + nrm * (sag * np.hypot(*d) * 4 * t * (1 - t)) + rng.normal(0, 1.2, p.shape)
    cv2.polylines(mask, [p.astype(np.int32)], False, value, thick, cv2.LINE_AA)


def _cobweb(img, severity, rng):
    """Паутина перед объективом. Нити расходятся от точки крепления (у края или в углу купола), между ними —
    провисающая рваная спираль, в центре — белёсый сгусток. Нити у самого стекла, поэтому не в фокусе.
    Ночью ИК-подсветка отражается от нитей, и они светятся с ореолом; днём — светлые серебристые линии.
    Сила: 1 — пара отдельных нитей через кадр, 2 — небольшая паутина у края, 5 — паутина почти на весь кадр."""
    h, w = img.shape[:2]
    k = w / 960
    mask = np.zeros((h, w), np.float32)
    thick = max(1, int(round(rng.uniform(1.5, 3.0) * k)))
    for _ in range(int(rng.integers(1, 4)) if severity == 1 else int(rng.integers(0, 3))):
        # отдельные нити через весь кадр (паук спускается, нить колышется на ветру)
        _web_line(mask, (rng.uniform(0, w), rng.uniform(-0.1, 0.3) * h), (rng.uniform(0, w), rng.uniform(0.7, 1.1) * h),
                  rng.uniform(-0.05, 0.05), thick, rng)
    haze = None
    if severity >= 2:
        cx, cy = [(0, 0), (w, 0), (0, h), (w, h), (rng.uniform(0.2, 0.8) * w, 0)][int(rng.integers(5))]
        cx, cy = cx + rng.normal(0, 0.1 * w), cy + rng.normal(0, 0.1 * h)
        R = [0, 0.35, 0.55, 0.8, 1.1][severity - 1] * max(w, h) * rng.uniform(0.85, 1.15)
        angles = np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(9, 16))))
        lens = R * rng.uniform(0.6, 1.1, len(angles))
        ends = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a, r in zip(angles, lens)]
        for e in ends:                                               # радиальные нити
            _web_line(mask, (cx, cy), e, rng.uniform(-0.03, 0.03), thick, rng)
        step = rng.uniform(22, 45) * k                               # спираль: провисающие отрезки между нитями, часть порвана
        for ring in range(1, int(R / step)):
            pts = [(cx + min(ring * step * rng.uniform(0.92, 1.08), L) * np.cos(a),
                    cy + min(ring * step * rng.uniform(0.92, 1.08), L) * np.sin(a)) for a, L in zip(angles, lens)]
            for q in range(len(pts)):
                if rng.random() < 0.75:
                    _web_line(mask, pts[q], pts[(q + 1) % len(pts)], rng.uniform(0.04, 0.15), max(1, thick - 1), rng, 0.85)
        if severity >= 3:                                            # сгусток в центре паутины
            yy, xx = np.mgrid[0:h, 0:w]
            haze = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (0.3 * R) ** 2)).astype(np.float32)
            haze *= [0, 0, 0.3, 0.5, 0.65][severity - 1]
    sigma = rng.choice([1.2, 2.0, 3.0, 4.5]) * k                     # у стекла нить не в фокусе
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    mask = np.clip(mask * (1.2 + 0.9 * sigma / k), 0, 1)             # размытая нить бледнеет — возвращаем яркость
    night = img.mean() < 90
    if night:                                                        # ИК: нити светятся, вокруг ореол
        glow = cv2.GaussianBlur(mask, (0, 0), 8 * k) * 0.6
        alpha, color = np.clip(mask * rng.uniform(0.85, 1.0) + glow, 0, 1), rng.uniform(225, 255)
    else:
        alpha, color = mask * rng.uniform(0.55, 0.85), rng.uniform(205, 240)
    if haze is not None:
        alpha = np.maximum(alpha, haze)
    out = img.astype(np.float32) * (1 - alpha[..., None]) + color * alpha[..., None]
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
    if defect == "stripes":
        return _stripes(img, severity, rng)
    if defect == "branches":
        return _branches(img, severity, rng)
    if defect == "cobweb":
        return _cobweb(img, severity, rng)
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
