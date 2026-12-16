"""Сравнение изображений и проверка переноса рамок YOLO."""

import os
import re
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

import cv2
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
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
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


def pairs_table(original, synthetic):
    sources = {
        p.stem: p
        for s in ("train", "valid", "test")
        for p in (original / s / "images").glob("*.jpg")
    }
    images = {p.stem: p for p in (synthetic / "images").glob("*.png")}
    labels = {p.stem: p for p in (synthetic / "labels").glob("*.txt")}
    if not images or set(images) != set(labels):
        raise ValueError(
            f"Проверьте комплектность PNG и TXT в {synthetic}. "
            f"Без пары файлов: {len(images.keys() ^ labels.keys())}."
        )
    rows = []
    for key in sorted(images):
        stem = re.sub(r"__aug\d+$", "", key)
        src = sources[stem]
        split = src.parents[1]
        rows.append(
            (
                key,
                split.name,
                src,
                images[key],
                split / "labels" / (stem + ".txt"),
                labels[key],
            )
        )
    return pd.DataFrame(
        rows, columns=["id", "split", "original", "synthetic", "src_txt", "aug_txt"]
    )


def estimate_transform(a, b, side=400):
    """Находим поворот, общий масштаб и сдвиг только по пикселям."""
    sift = cv2.SIFT_create(nfeatures=650, contrastThreshold=0.025)
    scale = side / max(*a.shape, *b.shape)
    small = [
        cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        for im in (a, b)
    ]
    (ka, da), (kb, db) = [sift.detectAndCompute(im, None) for im in small]
    if da is None or db is None or len(db) < 2:
        return None
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in matches if m.distance < 0.72 * n.distance]
    if len(good) < 6:
        return None
    x = np.float32([ka[m.queryIdx].pt for m in good])
    y = np.float32([kb[m.trainIdx].pt for m in good])
    matrix, mask = cv2.estimateAffinePartial2D(
        x, y, method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if matrix is None or mask.sum() < 6:
        return None
    # Корреляция интенсивностей на общей области позволяет отсеять ложные совмещения.
    size = small[1].shape[::-1]
    pred = cv2.warpAffine(small[0], matrix, size, borderValue=0)
    valid = cv2.warpAffine(
        np.ones_like(small[0]), matrix, size, flags=cv2.INTER_NEAREST
    )
    inside = cv2.erode(valid, np.ones((5, 5), np.uint8)).astype(bool)
    if inside.sum() < 0.2 * small[0].size:
        return None
    u, v = [
        cv2.GaussianBlur(im, (5, 5), 1.0)[inside].astype(np.float32)
        for im in (pred, small[1])
    ]
    u -= u.mean()
    v -= v.mean()
    corr = (u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-8)
    if not np.isfinite(corr):
        return None
    # Переход от координат центров пикселей SIFT к исходному разрешению.
    matrix[:, 2] = (
        matrix[:, 2] + (np.eye(2) - matrix[:, :2]) @ np.full(2, 0.25)
    ) / scale
    return matrix, float(corr), int(mask.sum())


def register(pair, cache):
    src, dst = pair
    key = sha256(src.read_bytes() + dst.read_bytes()).hexdigest()
    file = cache / f"{key}.npy"
    if file.exists():
        return np.load(file)
    a, b = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in pair]
    first = None
    for side in (400, max(*a.shape, *b.shape)):
        fit = estimate_transform(a, b, side)
        if fit is not None:
            matrix, corr, n = fit
            # При слабой корреляции яркости проверяем стабильность геометрии
            # на двух разрешениях без использования исходных или синтетических меток.
            if corr < 0.90:
                if n < 30:
                    continue
                if first is None:
                    first = matrix
                    continue
                h, w = a.shape
                corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]])
                delta = corners @ (matrix - first).T
                if np.linalg.norm(delta, axis=1).max() > 1:
                    continue
            data = np.array([*matrix.ravel(), corr, n, *a.shape[::-1], *b.shape[::-1]])
            tmp = file.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("wb") as stream:
                np.save(stream, data)
            tmp.replace(file)
            return data
    return np.array([np.nan] * 8 + [*a.shape[::-1], *b.shape[::-1]])


def register_pairs(pairs, cache, workers=4, progress=None):
    cache = Path(cache) / "sift_v1"
    cache.mkdir(parents=True, exist_ok=True)
    inputs = zip(pairs.original, pairs.synthetic)
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    results = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, fit in enumerate(
                pool.map(partial(register, cache=cache), inputs), 1
            ):
                results.append(fit)
                if progress and (i % 250 == 0 or i == len(pairs)):
                    progress(i, len(pairs))
    finally:
        cv2.setNumThreads(old_threads)
    return np.array(results)


def boxes(path, size, matrix=None):
    """Переносим четыре угла каждой рамки, затем берём охватывающий прямоугольник."""
    grouped = {label: [] for label in CLASSES}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        category, cx, cy, w, h = map(float, line.split())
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


def projected_boxes(row, fit):
    expected = boxes(row.src_txt, fit[8:10], fit[:6].reshape(2, 3))
    for value in expected.values():
        np.clip(value, 0, np.tile(fit[10:12], 2), out=value)
    actual = boxes(row.aug_txt, fit[10:12])
    return expected, actual


def measure(pairs, transforms):
    """Сопоставление один к одному внутри класса с максимальной суммой IoU."""
    records = []
    for row, fit in zip(pairs.itertuples(), transforms, strict=True):
        if not np.isfinite(fit[0]):
            continue
        expected, actual = projected_boxes(row, fit)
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
