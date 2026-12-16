"""Сравнение изображений и проверка переноса рамок YOLO."""

import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment


def extract_features(paths, cache, batch_size=24, progress=None):
    """Признаки pool3 в порядке входных файлов. Кеш зависит от содержимого изображения."""
    import torch

    cache = Path(cache) / "inception_pool3_v1"
    cache.mkdir(parents=True, exist_ok=True)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = None
    vectors = np.empty((len(paths), 2048), dtype=np.float32)
    todo = []
    for i, path in enumerate(paths):
        file = cache / (sha256(path.read_bytes()).hexdigest() + ".npy")
        if file.exists():
            vectors[i] = np.load(file)
        else:
            todo.append((i, path, file))

    with torch.inference_mode():
        for start in range(0, len(todo), batch_size):
            if model is None:
                from pytorch_fid.inception import InceptionV3
                from torchvision.transforms.functional import to_tensor

                model = InceptionV3([3], resize_input=False).eval().to(device)
            batch = todo[start : start + batch_size]
            inputs = []
            for _, path, _ in batch:
                with Image.open(path) as im:
                    x = to_tensor(im.convert("RGB")).unsqueeze(0)
                inputs.append(
                    torch.nn.functional.interpolate(
                        x, size=(299, 299), mode="bilinear", align_corners=False
                    )
                )
            features = model(torch.cat(inputs).to(device))[0].flatten(1).cpu().numpy()
            if not np.isfinite(features).all():
                raise ValueError(
                    "В признаках InceptionV3 встретились нечисловые значения."
                )
            for (i, _, file), vector in zip(batch, features):
                vectors[i] = vector
                tmp = file.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("wb") as stream:
                    np.save(stream, vector)
                tmp.replace(file)
            if progress:
                progress(start + len(batch), len(todo), device)
    return vectors


CLASSES = {
    6: "Maker-Name",
    4: "Distinct Logo",
    10: "TypeWine Type",
    1: "Appellation AOC DOC AVARegion",
}


# В новом экспорте Глеба четыре класса имеют номера 0–3.
YOLO_TO_SOURCE = {0: 6, 1: 4, 2: 10, 3: 1}


def pairs_table(original, synthetic):
    """Связываем PNG и TXT с исходным снимком через manifest.csv."""
    manifest = pd.read_csv(synthetic / "manifest.csv")
    if manifest.empty or not manifest.image.is_unique or not manifest.label.is_unique:
        raise ValueError("Проверьте уникальность изображений и меток в manifest.csv.")
    for column, pattern in [("image", "photos/*.png"), ("label", "labels/*.txt")]:
        found = {p.relative_to(synthetic).as_posix() for p in synthetic.glob(pattern)}
        if found != set(manifest[column]):
            raise ValueError(f"Файлы {pattern} не совпадают с manifest.csv.")

    rows = []
    for r in manifest.itertuples():
        src = original / r.source
        dst, label = synthetic / r.image, synthetic / r.label
        src_txt = src.parents[1] / "labels" / (src.stem + ".txt")
        if dst.stem != label.stem or not src.is_file() or not src_txt.is_file():
            raise ValueError(f"Ошибка сопоставления для {r.image}")
        params = json.loads(r.parameters)
        matrix = params.get("matrix")
        if matrix is None:
            geom = {"dx", "dy", "angle", "scale", "shear_x", "shear_y"}
            if r.method == "geometry" or any(
                op in geom for op, _ in params.get("ops", [])
            ):
                raise ValueError(f"Нет матрицы для {r.image}")
            matrix = np.eye(2, 3)
        rows.append(
            {
                "id": dst.stem,
                "split": src.parents[1].name,
                "method": r.method,
                "original": src,
                "synthetic": dst,
                "src_txt": src_txt,
                "aug_txt": label,
                "matrix": np.asarray(matrix, dtype=float),
            }
        )
    return pd.DataFrame(rows)


def boxes(path, size, matrix=None, *, synthetic=False):
    """Переносим четыре угла каждой рамки, затем берём охватывающий прямоугольник."""
    grouped = {label: [] for label in CLASSES}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        category, cx, cy, w, h = map(float, line.split())
        if synthetic:
            category = YOLO_TO_SOURCE[category]
        if category not in grouped:
            continue
        points = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [w / 2, h / 2]
        points = (points + [cx, cy]) * size
        if matrix is not None:
            points = points @ matrix[:, :2].T + matrix[:, 2]
        grouped[int(category)].append(np.r_[points.min(axis=0), points.max(axis=0)])
    return {key: np.asarray(value).reshape(-1, 4) for key, value in grouped.items()}


def iou_matrix(a, b):
    left_top = np.maximum(a[:, None, :2], b[None, :, :2])
    right_bottom = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod(np.maximum(0, right_bottom - left_top), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return intersection / (area_a[:, None] + area_b - intersection)


def projected_boxes(row):
    with Image.open(row.original) as src, Image.open(row.synthetic) as dst:
        expected = boxes(row.src_txt, src.size, row.matrix)
        for value in expected.values():
            np.clip(value, 0, np.tile(dst.size, 2), out=value)
        actual = boxes(row.aug_txt, dst.size, synthetic=True)
    return expected, actual


def measure(pairs):
    """Сопоставление один к одному внутри класса с максимальной суммой IoU."""
    records = []
    for row in pairs.itertuples():
        expected, actual = projected_boxes(row)
        for key, label in CLASSES.items():
            scores = iou_matrix(expected[key], actual[key])
            ii, jj = linear_sum_assignment(scores, maximize=True)
            for i, j in zip(ii, jj):
                records.append((row.id, label, scores[i, j], "matched"))
            for _ in range(len(expected[key]) - len(ii)):
                records.append((row.id, label, np.nan, "missing"))
            for _ in range(len(actual[key]) - len(jj)):
                records.append((row.id, label, np.nan, "extra"))
    return pd.DataFrame(records, columns=["id", "label", "iou", "status"])


def fid(real, synthetic):
    """Эквивалентная симметричная запись FID через собственные значения."""
    x = real.astype(np.float64)
    y = synthetic.astype(np.float64)
    d = x.mean(axis=0) - y.mean(axis=0)
    a, b = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    values, vectors = np.linalg.eigh(a)
    root = (vectors * np.sqrt(values.clip(min=0))) @ vectors.T
    product = root @ b @ root
    trace = np.sqrt(np.linalg.eigvalsh(product).clip(min=0)).sum()
    return float(d @ d + np.trace(a) + np.trace(b) - 2 * trace)
