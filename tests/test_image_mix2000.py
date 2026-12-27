"""Проверки правил выборки без фотографий, CUDA и сетевых запросов."""

import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from src import image_mix2000 as mix


class MixTests(unittest.TestCase):
    def test_hash_depends_on_content_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "data.zip"
            with ZipFile(file, "w") as archive:
                archive.writestr("a", "1")
                archive.writestr("b", "2")
            expected = mix.content_hash(file)
            with ZipFile(file, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr("b", "2")
                archive.writestr("a", "1")
            self.assertEqual(expected, mix.content_hash(file))
            with ZipFile(file, "w") as archive:
                archive.writestr("a", "2")
                archive.writestr("b", "1")
            self.assertNotEqual(expected, mix.content_hash(file))

    def test_selection(self):
        rows = [
            ("synthetic", fold, method, 1000 * fold + i)
            for fold in range(1, 6)
            for method in mix.methods
            for i in range(130)
        ]
        pool = pd.DataFrame(rows, columns=["origin", "fold", "method", "group"])
        chosen = mix.select_augmentations(pool)
        pd.testing.assert_frame_equal(chosen, mix.select_augmentations(pool))
        self.assertEqual(chosen.group.nunique(), 500)
        self.assertEqual(chosen.groupby("fold").size().tolist(), [100] * 5)
        self.assertEqual(chosen.groupby("method").size().tolist(), [167, 167, 166])
        with self.assertRaises(ValueError):
            mix.select_augmentations(pool[pool.fold != 5])

    def test_boxes(self):
        self.assertEqual(
            mix.validate(b"0 0.5 0.5 1 1\n3 0.5 0.5 0.2 0.2"), [1, 0, 0, 1]
        )
        for bad in (b"0 nan 0.5 1 1", b"4 0.5 0.5 1 1", b"1 0 0 1 1"):
            with self.assertRaises(ValueError):
                mix.validate(bad)

    def test_published_counts(self):
        plan = pd.read_csv(mix.ROOT / "docs/images/mix2000_summary.csv")
        self.assertEqual(len(plan.drop_duplicates(["variant", "fold"])), 36)
        self.assertTrue((plan.synthetic == plan.ai + plan.aug).all())
        self.assertTrue(
            (plan.train == plan.original + plan.manual + plan.synthetic).all()
        )
        self.assertTrue((plan.original + plan.validation == 3897).all())
        self.assertEqual(plan.loc[plan.fold == 0, "test"].tolist(), [630] * 6)
        for row in plan.itertuples():
            if row.variant.startswith("small_"):
                expected = (50, 17)
            elif row.variant in ("combined", "synthetic"):
                expected = (1500, 400 if row.fold else 500)
            else:
                expected = (0, 0)
            self.assertEqual((row.ai, row.aug), expected)
