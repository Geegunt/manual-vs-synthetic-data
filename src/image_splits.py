"""Подготовка двух серий YOLO с общими группами, фолдами и тестом."""

import argparse
import io
import json
import os
import posixpath
import random
from collections import Counter
from hashlib import sha256
from itertools import cycle
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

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
    for i, method in enumerate(METHODS):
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


# Вторая серия наследует разбиения из базового архива.
MIX_DIR = ROOT / "work/mix2000"
MIX_SUMMARY_SHA256 = "2f81a3def954455984154df98b15a5c4e1f78f546bcf9ba44073175a991c5370"
MIX_CONTENT = "d5d538c676a2b97bce4bcccb1c05b567bcac4a1333c1f6788acb592ab26ff7c6"
OLD_CONTENT = "835d69b1e47a5126449a997f47fbbeebcfa1522814af0ae88440eec84adaf15a"
AI_CONTENT = "206992037b706be8591148309e9b0da64a4bd803de5f360f6380d4ba0927c5a1"


def mixed_plan(validation_sizes):
    """План 36 запусков по фактическим размерам пяти групп валидации."""
    sizes = list(validation_sizes)
    if len(sizes) != len(FOLDS) or min(sizes) < 1 or sum(sizes) != 3897:
        raise ValueError("Разбиение должно покрывать 3 897 оригиналов в пяти фолдах")
    rows = []
    for fold, valid in zip((*FOLDS, 0), [*sizes, 0]):
        for variant, (manual, size) in VARIANTS.items():
            ai, aug = {"none": (0, 0), "small": (50, 17), "all": (1500, 400 if fold else 500)}[size]
            count = 67 if manual else 0
            rows.append(dict(
                variant=variant, stage="cv" if fold else "final", fold=fold,
                original=3897-valid, manual=count, synthetic=ai+aug,
                train=3897-valid+count+ai+aug, validation=valid,
                test=0 if fold else 630, ai=ai, aug=aug,
            ))
    return pd.DataFrame(rows)


def read_mixed_summary(raw):
    """Сверяем таблицу из архива данных или выгрузки YOLO с проверенной серией."""
    if sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != MIX_SUMMARY_SHA256:
        raise ValueError("Состав выборок отличается от проверенного")
    return pd.read_csv(io.BytesIO(raw))


def content_hash(file):
    """Проверяем содержимое ZIP независимо от дат упаковки и степени сжатия."""
    h = sha256()
    with ZipFile(file) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Повтор имён в ZIP")
        for name in sorted(names):
            h.update(name.encode("utf-8") + b"\0")
            h.update(sha256(z.read(name)).digest())
    return h.hexdigest()


def digest(file):
    h = sha256()
    with file.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def label_path(n):
    return str(Path(n.replace("images/", "labels/", 1)).with_suffix(".txt"))


def validate(raw):
    counts = [0] * 4
    for line in raw.decode().splitlines():
        if line.strip():
            k, *box = line.split()
            x, y, w, h = map(float, box)
            if not (
                int(k) in range(4)
                and w > 0
                and h > 0
                and all(np.isfinite([x, y, w, h]))
            ):
                raise ValueError("Некорректный класс или размер рамки YOLO")
            if not (min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) >= -1e-6):
                raise ValueError("Рамка выходит за границы кадра")
            counts[int(k)] += 1
    return counts


def select_augmentations(src):
    candidates = src[src.origin == "synthetic"]
    chosen = []
    used = set()
    rng = random.Random(42)
    # В каждом фолде 33 снимка каждого метода и один дополнительный по очереди.
    for f in range(1, 6):
        for j, m in enumerate(METHODS):
            subset = candidates[(candidates.fold == f) & (candidates.method == m)]
            indices = sorted(subset.index)
            rng.shuffle(indices)
            need = 33 + int(j == (f - 1) % 3)
            for i in indices:
                group = int(subset.loc[i, "group"])
                if group in used:
                    continue
                chosen.append(i)
                used.add(group)
                need -= 1
                if not need:
                    break
            if need:
                raise ValueError(
                    "Для выбранного метода и фолда недостаточно разных групп"
                )
    aug = src.loc[sorted(chosen)].copy()
    if not (len(aug) == aug.group.nunique() == 500):
        raise ValueError("Требуется по одной производной из 500 разных групп")
    return aug


def prepare_mixed(
    old=ROOT / "work/image_experiments.zip",
    ai=ROOT / "data/new_synthetic/wine_labels_1500.zip",
    dest=MIX_DIR,
):
    """Фиксируем исходные группы, пересобираем только варианты с синтетикой."""
    root = "image_experiments/"
    old, ai, dest = map(Path, (old, ai, dest))
    old_id = digest(old)
    ai_id = digest(ai)
    if content_hash(old) != OLD_CONTENT:
        raise ValueError(
            "Содержимое базового архива отличается от серии 1. Проверьте разбиения и версию исходных данных."
        )
    if content_hash(ai) != AI_CONTENT:
        raise ValueError("Изменились файлы архива с 1 500 генерациями.")
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "mixed.tmp"
    with ZipFile(old) as z, ZipFile(ai) as g, ZipFile(tmp, "w") as out:

        def write(n, b):
            info = ZipInfo(root + n, (2026, 1, 1, 0, 0, 0))
            if not n.startswith("images/"):
                info.compress_type = ZIP_DEFLATED
            out.writestr(info, b)

        def read(n):
            return z.read(root + n)

        def csv(n):
            return pd.read_csv(io.BytesIO(read(n)))

        src = csv("index.csv")
        base = src[src.origin != "synthetic"].copy()
        rec = pd.read_csv(g.open("records.csv")).sort_values("image")
        names = g.read("classes.txt").decode().splitlines()
        if not (names == yaml.safe_load(read("splits/final/baseline.yaml"))["names"]):
            raise ValueError("Порядок классов ИИ отличается от исходного YOLO")
        if not (
            len(rec) == rec.image.nunique() == 1500
            and len(set(rec.image.map(lambda s: Path(s).stem))) == 1500
        ):
            raise ValueError(
                "В реестре должно быть 1 500 уникальных имён без повторений основы"
            )
        if not (
            set(g.namelist())
            == {"classes.txt", "README.md", "records.csv"}
            | {"images/" + s for s in rec.image}
            | {label_path("images/" + s) for s in rec.image}
        ):
            raise ValueError("Состав архива генераций не совпадает с records.csv")
        aug = select_augmentations(src)
        mf = csv("manifest.csv")
        mf = mf[
            mf.image.map(lambda n: "images/synthetic/" + Path(n).name).isin(aug.image)
        ].copy()
        if not (len(mf) == 500):
            raise ValueError("Не найдены параметры всех 500 аугментаций")
        sha = {Path(r.image).name: r.sha256 for r in mf.itertuples()}
        gen = []
        for i, r in enumerate(rec.itertuples()):
            if not (
                Path(r.image).name == r.image and r.image.endswith((".jpg", ".png"))
            ):
                raise ValueError("Некорректное имя изображения ИИ")
            name = "images/generated/" + r.image
            gen.append(
                dict(
                    image=name,
                    origin="generated",
                    source="ai/" + r.image,
                    group=-10000 - i,
                    fold=-1,
                    method="ai",
                    **dict.fromkeys(names, 1),
                )
            )
        pool = pd.concat([base, aug, pd.DataFrame(gen)], ignore_index=True)
        if not (
            pool.image.is_unique and pool.groupby("group").fold.nunique().max() == 1
        ):
            raise ValueError(
                "Обнаружен повтор изображения или разделение группы между фолдами"
            )
        if not (len(pool) == 6594):
            raise ValueError("Неверное число изображений в общей выборке")
        orig = pool[pool.origin == "original"]
        test = pool[pool.origin == "test"]
        manual = pool[pool.origin == "manual"]
        if not ((len(orig), len(test), len(manual)) == (3897, 630, 67)):
            raise ValueError(
                "Нарушена численность исходной, тестовой или ручной выборки"
            )
        if not (set(aug.source) <= set(orig.source)):
            raise ValueError("Отсутствует исходник аугментации")
        if set(test.group) & set(pool[pool.origin != "test"].group):
            raise ValueError("Одна из групп теста попала в обучение")
        for _, r in pool.iterrows():
            n = r.image
            if r.origin == "generated":
                a = "images/" + Path(n).name
                raw = g.read(a)
                label = g.read(label_path(a))
            else:
                raw = read(n)
                label = read(label_path(n))
                if (
                    r.origin == "synthetic"
                    and sha256(raw).hexdigest() != sha[Path(n).name]
                ):
                    raise ValueError(n)
            if not (validate(label) == [int(r[k]) for k in names]):
                raise ValueError(n)
            write(n, raw)
            write(label_path(n), label)
        summary = []
        for f in [1, 2, 3, 4, 5, 0]:
            sub = "splits/" + (f"fold_{f}/" if f else "final/")
            valid = orig[orig.fold == f]
            held = set(valid.group) | set(test.group)
            for s in ["val.txt"] if f else ["train_monitor.txt", "test.txt"]:
                write(sub + s, read(sub + s))
            a = aug[aug.fold != f]
            if not (len(a) == (400 if f else 500)):
                raise ValueError("Нарушено число допустимых аугментаций")
            # Фиксируем 50 генераций. Выбираем 17 производных среди допустимых.
            small = pd.DataFrame(gen).sample(n=50, random_state=42).image.tolist()
            for m, k in zip(METHODS, (6, 6, 5)):
                small.extend(a[a.method == m].sample(n=k, random_state=42).image)
            pool[f"small_{f}"] = pool.image.isin(small)
            for name in VARIANTS:
                m = (pool.origin == "original") & (pool.fold != f)
                if name in ["manual", "small_combined", "combined"]:
                    m |= pool.origin == "manual"
                if name.startswith("small_"):
                    m |= pool[f"small_{f}"]
                if name in ["synthetic", "combined"]:
                    m |= (pool.origin == "generated") | pool.image.isin(a.image)
                part = pool[m].sample(frac=1, random_state=42)
                if set(part.group) & held:
                    raise ValueError(
                        "Группы обучения пересекаются с валидацией или тестом"
                    )
                if not (
                    set(part[part.origin == "synthetic"].source)
                    <= set(part[part.origin == "original"].source)
                ):
                    raise ValueError("Производная включена без исходной фотографии")
                c = part.origin.value_counts().to_dict()
                ai_n, aug_n = c.get("generated", 0), c.get("synthetic", 0)
                summary.append(
                    dict(
                        variant=name,
                        stage="cv" if f else "final",
                        fold=f,
                        original=c["original"],
                        manual=c.get("manual", 0),
                        synthetic=ai_n + aug_n,
                        train=len(part),
                        validation=len(valid),
                        test=0 if f else len(test),
                        ai=ai_n,
                        aug=aug_n,
                        **part[names].sum().to_dict(),
                    )
                )
                rows = "".join("./../../" + s + "\n" for s in part.image).encode()
                if name in ("baseline", "manual") and rows != read(sub + name + ".txt"):
                    raise ValueError(f"Изменилась контрольная выборка {sub}{name}")
                write(sub + name + ".txt", rows)
                write(sub + name + ".yaml", read(sub + name + ".yaml"))
        summary = pd.DataFrame(summary)
        plan = mixed_plan([int((orig.fold == f).sum()) for f in FOLDS])
        pd.testing.assert_frame_equal(summary[plan.columns], plan, check_dtype=False)
        for n, table in [
            ("index.csv", pool),
            ("summary.csv", summary),
            ("manifest.csv", mf),
        ]:
            data = table.to_csv(index=False, lineterminator="\n")
            write(n, data)

        for n in ("sources.csv", "excluded.csv"):
            write(n, read(n))
        for n in ("records.csv", "README.md", "classes.txt"):
            write("generated/" + n, g.read(n))
        write(
            "README.md",
            """YOLO26n. Новая серия с 1 500 генерациями и 500 аугментациями.
В index.csv origin=generated означает генерацию ИИ, origin=synthetic означает производную исходного фото.
В summary.csv synthetic = ai + aug. Малая добавка состоит из 50 генераций и 17 аугментаций.
Для пяти фолдов исключены производные валидационных фото. При финальном обучении доступны все 500.
Разбиения оригиналов, baseline, manual, списки валидации и теста перенесены из исходного опыта.
В generated/ сохранён исходный реестр Глеба. Ближайшее фото по pHash не является родителем.
В manifest.csv записаны параметры 500 преобразований и номера исключаемых фолдов.
Wine Labels, Yilong Zheng, Roboflow 100 / LibreYOLO, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
https://huggingface.co/datasets/LibreYOLO/wine-labels
Источники дополнительных фотографий приведены в sources.csv.
""",
        )
    target = dest / "image_experiments_mix2000.zip"
    if content_hash(tmp) != MIX_CONTENT:
        raise ValueError(
            "Содержимое готовой смеси отличается от эталона. Проверьте версии библиотек."
        )
    tmp.replace(target)
    with ZipFile(target) as verified:
        for name in ("index.csv", "summary.csv", "manifest.csv"):
            (dest / name).write_bytes(verified.read(root + name))
    ids = {target.name: digest(target), old.name: old_id, ai.name: ai_id}
    (dest / "checksums.json").write_text(json.dumps(ids, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", choices=("augmentation", "mixed"), required=True)
    parser.add_argument(
        "old", nargs="?", type=Path, default=ROOT / "work/image_experiments.zip"
    )
    parser.add_argument(
        "ai",
        nargs="?",
        type=Path,
        default=ROOT / "data/new_synthetic/wine_labels_1500.zip",
    )
    parser.add_argument("--dest", type=Path, default=MIX_DIR)
    args = parser.parse_args()
    if args.series == "augmentation":
        result = prepare()
    else:
        result = prepare_mixed(args.old, args.ai, args.dest)
    print(result.tail(6).to_string(index=False))
