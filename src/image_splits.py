"""Подготовка шести наборов YOLO для пяти фолдов и финальной оценки."""

import json
import os
import posixpath
import random
from collections import Counter
from hashlib import sha256
from itertools import cycle
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from .image_quality import CLASSES, YOLO_TO_SOURCE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work/image_experiments"
AGREED = ROOT / "annotations/agreed/images/wine_labels_averaged.json"
SYNTH = ROOT / "data/synthetic_data/images"
SEED = 42
NAMES = [CLASSES[c] for c in YOLO_TO_SOURCE.values()]
SOURCE_ID = {s: i for i, s in YOLO_TO_SOURCE.items()}
FOLDS = (1, 2, 3, 4, 5)
METHODS = ("color", "geometry", "randaugment")
VARIANTS = {
    "baseline": (False, "none"),
    "manual": (True, "none"),
    "small_synthetic": (False, "small"),
    "small_combined": (True, "small"),
    "synthetic": (False, "all"),
    "combined": (True, "all"),
}


def source_dir():
    base = ROOT / "data/original_datasets"
    paths = [base, *sorted(base.glob("*/")), ROOT / "work/eda/hf_wine_labels"]
    if "WINE_SOURCE_DIR" in os.environ:
        paths = [Path(os.environ["WINE_SOURCE_DIR"]).expanduser()]
    return next(p for p in paths if (p / "train/images").is_dir())


def phash(path):
    # Тот же хеш, что и при подготовке аугментаций.
    with Image.open(path) as im:
        gray = im.convert("RGB").resize((32, 32)).convert("L")
    coef = cv2.dct(np.asarray(gray, dtype=np.float32))[:8, :8].ravel()[1:]
    return sum(int(bit) << i for i, bit in enumerate(coef > np.median(coef)))


def original_groups(base, manifest):
    """Исключаем из общего набора train и valid только группы, связанные с test."""
    files = sorted(base.glob("*/images/*.jpg"))
    files = [p for p in files if p.parents[1].name in ("test", "train", "valid")]
    sources = [p.relative_to(base).as_posix() for p in files]
    ids = {src: i for i, src in enumerate(sources)}
    parent = list(range(len(files)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    # У синтетической копии тот же идентификатор, что у исходного снимка.
    names = {}
    hashes = []
    for i, path in enumerate(files):
        name = path.name.split(".rf.")[0]
        join(i, names.setdefault(name, i))
        hashes.append((phash(path), i))
    hashes.extend((int(row.phash), ids[row.source]) for row in manifest.itertuples())
    for i, (h, src) in enumerate(hashes):
        for other, dst in hashes[:i]:
            if (h ^ other).bit_count() <= 4:
                join(src, dst)

    table = pd.DataFrame(
        {
            "source": sources,
            "split": [p.parents[1].name for p in files],
            "group": [find(i) for i in range(len(files))],
        }
    )
    test = table.split == "test"
    remove = ~test & table.group.isin(table.loc[test, "group"])
    excluded = table.loc[remove, ["source", "split", "group"]].copy()
    excluded["kept_split"] = "test"
    return table.loc[~remove].copy(), excluded


def agreed_labels():
    tasks = json.loads(AGREED.read_text(encoding="utf-8"))
    labels = {}
    for task in tasks:
        name = task["data"]["filename"]
        if name != Path(name).name or name in labels:
            raise ValueError(f"Проверьте имя ручного файла {name}")
        (ann,) = [a for a in task["annotations"] if not a.get("was_cancelled")]
        boxes = []
        with Image.open(ROOT / "data/images" / name) as im:
            for item in ann["result"]:
                v = item["value"]
                (label,) = v["rectanglelabels"]
                if (
                    item.get("image_rotation", 0)
                    or v.get("rotation", 0)
                    or im.size != (item["original_width"], item["original_height"])
                ):
                    raise ValueError(f"Проверьте размеры и поворот {name}")
                x, y, w, h = [v[k] / 100 for k in ("x", "y", "width", "height")]
                boxes.append((NAMES.index(label), x + w / 2, y + h / 2, w, h))
        labels[name] = boxes
    return labels


def yolo_labels(path, original):
    boxes = []
    for line in path.read_text().splitlines():
        if line.strip():
            k, *coords = line.split()
            k = int(k)
            if original and k not in SOURCE_ID:
                continue
            boxes.append((SOURCE_ID[k] if original else k, *map(float, coords)))
    return boxes


def assign_folds(originals):
    """Перемешиваем целые группы и раздаём их по кругу пяти фолдам."""
    pool = originals[originals.split != "test"]
    groups = sorted(pool.group.unique())
    random.Random(SEED).shuffle(groups)
    assigned = dict(zip(groups, cycle(FOLDS)))
    return {r.source: assigned[r.group] for r in pool.itertuples()}


def make_pool():
    base = source_dir()
    manifest = pd.read_csv(SYNTH / "manifest.csv")
    originals, excluded = original_groups(base, manifest)
    folds = assign_folds(originals)
    if not set(manifest.source) <= folds.keys():
        raise ValueError("Источник синтетики отсутствует в обучающем наборе")
    manifest["group"] = manifest.source.map(originals.set_index("source").group)
    manifest["exclude_fold"] = manifest.source.map(folds)
    rows, files = [], {}

    def add(origin, path, boxes, source, group, method="", digest=""):
        rel = f"images/{origin}/{path.name}"
        if rel in files:
            raise ValueError(f"Повтор изображения {rel}")
        counts = Counter()
        lines = []
        for k, x, y, w, h in boxes:
            if k not in range(4) or not (
                w > 0
                and h > 0
                and min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) >= -1e-8
            ):
                raise ValueError(f"Некорректная рамка {rel}")
            lines.append(f"{k} {x:.10f} {y:.10f} {w:.10f} {h:.10f}\n")
            counts[k] += 1
        files[rel] = path, "".join(lines), digest
        rows.append(
            dict(
                image=rel,
                origin=origin,
                source=source,
                group=group,
                fold=folds.get(source, 0),
                method=method,
                **{name: counts[i] for i, name in enumerate(NAMES)},
            )
        )

    for r in originals.itertuples():
        path = base / r.source
        txt = path.parents[1] / "labels" / (path.stem + ".txt")
        add(
            "test" if r.split == "test" else "original",
            path,
            yolo_labels(txt, True),
            r.source,
            r.group,
        )
    for i, (name, boxes) in enumerate(sorted(agreed_labels().items()), 1):
        add("manual", ROOT / "data/images" / name, boxes, name, -i)
    for r in manifest.itertuples():
        if Path(r.image).stem != Path(r.label).stem or r.method not in METHODS:
            raise ValueError(f"Проверьте {r.image}")
        boxes = yolo_labels(SYNTH / r.label, False)
        if len(boxes) != r.n_boxes:
            raise ValueError(f"Число рамок расходится с реестром у {r.image}")
        add("synthetic", SYNTH / r.image, boxes, r.source, r.group, r.method, r.sha256)
    return pd.DataFrame(rows), files, excluded, manifest


def select_small(pool, fold):
    eligible = pool[(pool.origin == "synthetic") & (pool.fold != fold)]
    size = (pool.origin == "manual").sum()
    rng = random.Random(SEED)
    methods = list(METHODS)
    rng.shuffle(methods)
    selected, used = [], set()
    for i, method in enumerate(methods):
        n = size // 3 + int(i < size % 3)
        candidates = eligible[eligible.method == method].sort_values("image")
        candidates = candidates[~candidates.group.isin(used)].drop_duplicates("group")
        chosen = candidates.sample(n=n, random_state=SEED)
        selected.extend(chosen.index)
        used.update(chosen.group)
    return pool.index.isin(selected)


def prepare(directory=OUT):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pool, files, excluded, manifest = make_pool()
    summaries = []
    lists = {}
    test = pool[pool.origin == "test"]
    orig = pool.origin == "original"
    if (
        set(pool.loc[orig, "fold"]) != set(FOLDS)
        or pool.groupby("group").fold.nunique().max() > 1
    ):
        raise ValueError("Проверьте фолды исходников и их производных")
    for fold in (*FOLDS, 0):
        stage = f"fold_{fold}" if fold else "final"
        folder = f"splits/{stage}/"
        # На финальном этапе у всех оригиналов fold > 0, отложенной валидации нет.
        valid = pool[orig & (pool.fold == fold)]
        held = set(valid.group) | set(test.group)
        if set(valid.group) & set(test.group):
            raise ValueError("Валидация пересекается с тестом")
        pool[f"small_{fold}"] = select_small(pool, fold)
        if fold:
            lists[folder + "val.txt"] = valid.image
        else:
            # Служебный val для YOLO содержит только обучающие оригиналы.
            # Метрики по нему не используются для выбора модели или оценки.
            lists[folder + "train_monitor.txt"] = pool.loc[orig, "image"]
            lists[folder + "test.txt"] = test.image
        for name, (manual, amount) in VARIANTS.items():
            mask = orig.copy()
            if manual:
                mask |= pool.origin == "manual"
            if amount == "small":
                mask |= pool[f"small_{fold}"]
            if amount == "all":
                mask |= pool.origin == "synthetic"
            if fold:
                mask &= pool.fold != fold
            part = pool[mask].sample(frac=1, random_state=SEED)
            if set(part.group) & held or not set(
                part[part.origin == "synthetic"].source
            ) <= set(part[part.origin == "original"].source):
                raise ValueError(f"Пересечение или пропуск исходника в {stage}/{name}")
            counts = part.origin.value_counts()
            summaries.append(
                dict(
                    variant=name,
                    stage="cv" if fold else "final",
                    fold=fold,
                    original=counts["original"],
                    manual=counts.get("manual", 0),
                    synthetic=counts.get("synthetic", 0),
                    train=len(part),
                    validation=len(valid),
                    test=0 if fold else len(test),
                    **part[NAMES].sum().to_dict(),
                )
            )
            lists[folder + name + ".txt"] = part.image

    summary = pd.DataFrame(summaries)
    tables = {"index.csv": pool, "summary.csv": summary, "excluded.csv": excluded}
    tmp = directory / "image_experiments.zip.tmp"
    with ZipFile(tmp, "w") as z:

        def write(name, data):
            z.writestr("image_experiments/" + name, data, compress_type=ZIP_DEFLATED)

        for rel, (path, labels, digest) in files.items():
            raw = path.read_bytes()
            if digest and sha256(raw).hexdigest() != digest:
                raise ValueError(f"Контрольная сумма не совпала у {rel}")
            z.writestr("image_experiments/" + rel, raw)
            write(
                rel.replace("images/", "labels/", 1).rsplit(".", 1)[0] + ".txt", labels
            )
        for name, series in lists.items():
            write(name, "".join(f"./../../{p}\n" for p in series))
            if Path(name).stem in VARIANTS:
                spec = {
                    "train": Path(name).name,
                    "val": "val.txt",
                    "nc": 4,
                    "names": NAMES,
                }
                if name.startswith("splits/final/"):
                    spec["val"] = "train_monitor.txt"
                    spec["test"] = "test.txt"
                write(name[:-4] + ".yaml", yaml.safe_dump(spec, sort_keys=False))
        for name, frame in tables.items():
            write(name, frame.to_csv(index=False))
        write("sources.csv", (ROOT / "docs/images/sources.csv").read_bytes())
        write("manifest.csv", manifest.to_csv(index=False))
        write("README.md", INFO)
    for name, frame in tables.items():
        frame.to_csv(directory / name, index=False)
    tmp.replace(directory.with_suffix(".zip"))
    return summary


def load_cv(name, fold, directory=OUT):
    """Загружаем списки фото и пути к разметке по конфигурации YOLO."""
    if fold not in FOLDS or name not in VARIANTS:
        raise ValueError("Проверьте вариант эксперимента и номер фолда")
    folder = f"splits/fold_{fold}"
    with ZipFile(Path(directory).with_suffix(".zip")) as archive:
        root = "image_experiments/"
        with archive.open(root + "index.csv") as f:
            pool = pd.read_csv(f, index_col="image")
        config = yaml.safe_load(archive.read(f"{root}{folder}/{name}.yaml"))

        def read_split(key):
            rows = archive.read(f"{root}{folder}/{config[key]}").decode().splitlines()
            images = [posixpath.normpath(f"{folder}/{row}") for row in rows]
            data = pool.loc[images].reset_index()
            data["label"] = [
                str(Path(p.replace("images/", "labels/", 1)).with_suffix(".txt"))
                for p in images
            ]
            return data

        return read_split("train"), read_split("val")


INFO = """# Шесть вариантов детекции

Распакуйте архив целиком. В splits/fold_1 … fold_5 лежат конфигурации для кросс-валидации.
В splits/final лежат конфигурации для обучения после выбора настроек и отдельного теста.
Выбирайте файл <вариант>.yaml, передавая полный путь. Пути в списках отсчитываются от расположения TXT.
Объединены train и valid. Исключены 116 снимков из групп, представленных в тесте.
Группы похожих фотографий случайно распределены по пяти фолдам с seed=42.
Настройки и число эпох выбирайте по кросс-валидации до открытия теста. Используйте единые настройки.
Финальный этап включает все 3 897 оригиналов. Отдельной валидации на нём нет.
Служебное поле val в финальных YAML указывает на train_monitor.txt с обучающими оригиналами.
Отключите валидацию по эпохам и раннюю остановку (val=False, patience=0).
Не используйте метрики train_monitor для оценки или выбора весов.
На общем тесте (split="test", 630 снимков) оцените last.pt после фиксированного числа эпох.

baseline — оригиналы, manual — оригиналы с ручной разметкой дополнительных фото.
small_synthetic и small_combined добавляют малую синтетику без ручных фото и вместе с ними.
synthetic и combined используют всю допустимую синтетику без ручных фото и вместе с ними.

В index.csv указан фолд исходника и всех его производных. small_0 относится к финальному этапу.
В копии manifest.csv внутри архива group и exclude_fold пересчитаны для этого разбиения.
В summary.csv приведены числа фотографий и рамок, в excluded.csv — исходники, исключённые из-за сходства с тестовыми фото.
Порядок классов задан в YAML. TXT в labels содержат класс, центр x, центр y, ширину и высоту в долях кадра.

Исходные изображения и их преобразованные варианты — Wine Labels, Yilong Zheng, Roboflow 100 / LibreYOLO.
https://huggingface.co/datasets/LibreYOLO/wine-labels · CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Параметры преобразований указаны в manifest.csv. Источники и условия использования дополнительных фото — sources.csv.
"""
