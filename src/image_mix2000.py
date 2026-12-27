"""Подготовка шести вариантов обучения с 1 500 генерациями и 500 аугментациями."""

import argparse
import io
import json
import random
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pandas as pd
import yaml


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


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work/mix2000"
MIX_CONTENT = "d5d538c676a2b97bce4bcccb1c05b567bcac4a1333c1f6788acb592ab26ff7c6"
OLD_CONTENT = "835d69b1e47a5126449a997f47fbbeebcfa1522814af0ae88440eec84adaf15a"
AI_CONTENT = "206992037b706be8591148309e9b0da64a4bd803de5f360f6380d4ba0927c5a1"
root = "image_experiments/"
variants = [
    "baseline",
    "manual",
    "small_synthetic",
    "small_combined",
    "synthetic",
    "combined",
]
methods = ["color", "geometry", "randaugment"]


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
        for j, m in enumerate(methods):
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


def build(
    old=ROOT / "work/image_experiments.zip",
    ai=ROOT / "data/new_synthetic/wine_labels_1500.zip",
    dest=WORK,
):
    """Фиксируем исходные группы, пересобираем только варианты с синтетикой."""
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
            for m, k in zip(methods, (6, 6, 5)):
                small.extend(a[a.method == m].sample(n=k, random_state=42).image)
            pool[f"small_{f}"] = pool.image.isin(small)
            for name in variants:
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "old", nargs="?", type=Path, default=ROOT / "work/image_experiments.zip"
    )
    parser.add_argument(
        "ai",
        nargs="?",
        type=Path,
        default=ROOT / "data/new_synthetic/wine_labels_1500.zip",
    )
    parser.add_argument("--dest", type=Path, default=WORK)
    args = parser.parse_args()
    print(build(args.old, args.ai, args.dest).tail(6).to_string(index=False))
