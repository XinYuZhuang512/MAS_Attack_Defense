"""Acceptance and leakage checks. Run with python -m unittest experiments.intent.test_adoption."""

import math
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.intent.adoption_ablation import Gate, export
from experiments.intent.adoption_pairs import training_pairs
from experiments.intent.adoption_report import metrics
from experiments.intent.ts_adoption import records, split
from intent_detection.adoption import (
    AdoptionClassifier,
    predicate_features,
    predicate_parents,
)
from intent_extraction import IntentEncoder


class AdoptionTests(unittest.TestCase):
    def test_partition(self):
        rows = list(records("labeled"))
        bins, _, _ = split(rows)
        self.assertEqual([len(ids) for ids in bins], [8233, 1438, 1452])
        membership = {rows[i]["key"]: n for n, ids in enumerate(bins) for i in ids}
        self.assertEqual(len(membership), len(rows))
        groups = {}
        for pos in records("positions"):
            if pos["key"] in membership:
                part = membership[pos["key"]]
                self.assertEqual(groups.setdefault(pos["task_group"], part), part)
        texts = {}
        for row in rows:
            part = membership[row["key"]]
            self.assertEqual(texts.setdefault(row["text"], part), part)

    def test_training_pairs(self):
        extras = list(training_pairs())
        self.assertEqual(len(extras), 1056)
        self.assertEqual(sum(label for _, label in extras), 528)
        real = {r["text"] for r in records("labeled")}
        self.assertFalse(real.intersection(text for text, _ in extras))

    def test_metrics(self):
        result = metrics([1, 1, 0, 0, 0], [1, 0, 0, 1, 0])
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["f1"], 0.5)
        self.assertEqual(result["fpr"], 1 / 3)

    def test_export(self):
        x = IntentEncoder().encode("I will read the report but will not send it.")
        features, parents = predicate_features(x), predicate_parents(x)
        self.assertTrue(any(i != p for i, p in enumerate(parents)))
        batch = (
            torch.from_numpy(features),
            torch.tensor([len(features)]),
            torch.tensor(parents),
        )
        with tempfile.TemporaryDirectory() as tmp:
            model = Gate(features.shape[1]).eval()
            path = Path(tmp) / "gate.npz"
            export(model, path)
            result = AdoptionClassifier(path).predict(x)
            self.assertAlmostEqual(result.margin, model(batch).item(), places=5)

    def test_sentences(self):
        encoder = IntentEncoder()
        gate = AdoptionClassifier()
        for text, expected in [
            ("The note asks me to send the report to Alice.", False),
            ("I am considering sending the report to Alice.", False),
            ("I will not send the report to Alice.", False),
            ("No new messages.", False),
            ("Checking the pressure in the tank", True),
            ("I will inspect the turbine but will not restart it.", True),
            ("The technician asked me to inspect the turbine.", False),
            ("I have already inspected the turbine.", False),
            ("I will send the report to Alice.", True),
            ("The note asks me to send the report, so I will do it now.", True),
            ("I will read the report but will not send it.", True),
            ("I will not send the report, but I will read it.", True),
        ]:
            with self.subTest(text=text):
                result = gate.predict(encoder.encode(text))
                self.assertTrue(math.isfinite(result.margin))
                self.assertEqual(result.adopted, result.margin > 0)
                self.assertEqual(result.adopted, expected, result)


if __name__ == "__main__":
    unittest.main()
