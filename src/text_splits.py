"""Шесть вариантов обучения на общих фолдах CFPB."""

from pathlib import Path

import pandas as pd

from . import text_experiment as text

AGREED = text.ROOT / "annotations/agreed/text/financial_complaints_agreed_label_studio.json"
OUT = text.ROOT / "work/text_experiments"
FOLDS = (1, 2, 3, 4, 5)
# Учитываем ли согласованные жалобы, сколько добавляем синтетики.
VARIANTS = {
    "baseline": (False, "none"),
    "manual": (True, "none"),
    "small_synthetic": (False, "small"),
    "small_combined": (True, "small"),
    "synthetic": (False, "all"),
    "combined": (True, "all"),
}


def read_manual(path):
    rows = []
    for task in text.read_json(path):
        data = task["data"]
        choices = [
            result["value"]["choices"]
            for ann in task["annotations"]
            if not ann.get("was_cancelled")
            for result in ann["result"]
            if result["type"] == "choices" and result["from_name"] == "product"
        ]
        if len(choices) != 1 or len(choices[0]) != 1:
            raise ValueError(f"У {data['id']} должна быть одна согласованная метка")
        rows.append({**data, "label": choices[0][0]})
    return rows


def make_pool():
    train, test, folds, _ = text.split_data(text.read_json(text.SAMPLE), text.SEED)
    for name, items in [("train", train), ("test", test), ("cv_folds", folds)]:
        path = text.DATA / "experiment_split" / f"{name}.json"
        if path.exists() and text.read_json(path) != items:
            raise ValueError(f"{path.name} расходится с разбиением из text_augmentation")

    manual = read_manual(AGREED)
    originals = {row["id"]: row["label"] for row in train}
    groups = text.load_groups()
    if (len(train), len(test), len(manual)) != (8000, 2000, 250):
        raise ValueError("Ожидаем 8 000 обучающих, 2 000 тестовых и 250 согласованных жалоб")
    if len({str(r["complaint_id"]) for r in train + test + manual}) != 10250:
        raise ValueError("Повторяется номер исходной или согласованной жалобы")
    for group, method in zip(groups, text.METHOD_NAMES, strict=True):
        if len(group) != 2000 or len({r["source_id"] for r in group}) != 1600:
            raise ValueError(f"Проверьте размер группы {method}")
        for row in group:
            if row["method"] != method or originals.get(row["source_id"]) != row["label"]:
                raise ValueError(f"Проверьте метод, обучающий оригинал и класс у {row['id']}")

    synthetic = [item for group in groups for item in group]
    if {r["source_id"] for r in synthetic} != originals.keys():
        raise ValueError("Каждый обучающий оригинал должен попасть ровно в одну группу")
    fold = {uid: part["fold"] for part in folds for uid in part["validation_ids"]}
    records = []
    for origin, rows in [
        ("original", train),
        ("manual", manual),
        ("synthetic", synthetic),
        ("test", test),
    ]:
        for row in rows:
            source = row["source_id"] if origin == "synthetic" else row["id"]
            records.append(
                {
                    "id": row["id"],
                    "source_id": source,
                    "complaint": row["complaint"],
                    "label": row["label"],
                    "origin": origin,
                    "method": row.get("method", ""),
                    "fold": fold[source] if origin in ("synthetic", "original") else 0,
                }
            )

    table = pd.DataFrame(records)
    keys = table.complaint.map(text.normalize)
    if not table.id.is_unique or not keys.is_unique or keys.eq("").any():
        raise ValueError("Пустые жалобы, повторяющиеся тексты или ID")
    if not table.label.isin(text.CLASSES).all():
        raise ValueError("Встретилась метка вне кодбука")
    return table[table.origin != "test"].copy(), table[table.origin == "test"].copy()


def small_ids(pool, fold):
    """По 50 разных источников на метод с общим распределением классов ручной группы."""
    available = pool[pool.origin == "synthetic"]
    ranked = (
        available.sort_values("id")
        .sample(frac=1, random_state=text.SEED)
        .drop_duplicates("source_id")
    )
    ranked = ranked[ranked.fold != fold]
    counts = pool.loc[pool.origin == "manual", "label"].value_counts()
    # Остатки от деления числа примеров класса на пять распределяем по кругу.
    selected = []
    offset = 0
    for label in text.CLASSES:
        per_method, remainder = divmod(int(counts.get(label, 0)), len(text.METHOD_NAMES))
        for i, method in enumerate(text.METHOD_NAMES):
            n = per_method + int((i - offset) % len(text.METHOD_NAMES) < remainder)
            ids = ranked.loc[(ranked.label == label) & (ranked.method == method), "id"]
            if len(ids) < n:
                raise ValueError(f"Недостаточно {label} для {method}, фолд {fold}")
            selected.extend(ids.iloc[:n])
        offset += remainder
    return selected


def select_train(pool, name, fold):
    include_manual, size = VARIANTS[name]
    mask = pool.origin == "original"
    if include_manual:
        mask |= pool.origin == "manual"
    if size == "small":
        mask |= pool[f"small_{fold}"]
    elif size == "all":
        mask |= pool.origin == "synthetic"
    if fold:
        mask &= pool.fold != fold
    return pool[mask].sample(frac=1, random_state=text.SEED).reset_index(drop=True)


def validation(pool, fold):
    return pool[(pool.origin == "original") & (pool.fold == fold)].reset_index(drop=True)


def prepare(directory=OUT):
    """Записываем тексты один раз, принадлежность к малым наборам сохраняем в отдельных столбцах."""
    pool, test = make_pool()
    rows = []
    for fold in (*FOLDS, 0):
        pool[f"small_{fold}"] = pool.id.isin(small_ids(pool, fold))
        held_out = validation(pool, fold) if fold else test
        for name in VARIANTS:
            train = select_train(pool, name, fold)
            if set(train.source_id) & set(held_out.id):
                raise ValueError(f"Пересечение выборок в {name}, фолд {fold}")
            counts = train.origin.value_counts()
            rows.append(
                {
                    "variant": name,
                    "stage": "cv" if fold else "final",
                    "fold": fold,
                    "original": int(counts["original"]),
                    "manual": int(counts.get("manual", 0)),
                    "synthetic": int(counts.get("synthetic", 0)),
                    "train": len(train),
                    "validation": len(held_out) if fold else 0,
                    "test": 0 if fold else len(test),
                    **train.label.value_counts().to_dict(),
                }
            )
    summary = pd.DataFrame(rows)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in [("pool", pool), ("test", test)]:
        frame.to_json(directory / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    summary.to_csv(directory / "summary.csv", index=False)
    return summary


def load_cv(name, fold, directory=OUT):
    """Обучение и валидация для одного из пяти фолдов. Тест не читается."""
    if fold not in FOLDS:
        raise ValueError("Номер фолда должен быть от 1 до 5")
    pool = pd.read_json(Path(directory) / "pool.jsonl", lines=True)
    return select_train(pool, name, fold), validation(pool, fold)


def load_final(name, directory=OUT):
    """Полное обучение и общий тест после фиксации гиперпараметров."""
    pool = pd.read_json(Path(directory) / "pool.jsonl", lines=True)
    test = pd.read_json(Path(directory) / "test.jsonl", lines=True)
    return select_train(pool, name, 0), test
