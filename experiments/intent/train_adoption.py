"""Reproducible binary model. Fit on the submission dev split only."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from intent_detection.adoption import features
from intent_extraction import IntentEncoder


def examples(path, split):
    for line in Path(path).read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        if r["split"] != split:
            continue
        q = " ".join(r["root_task"].casefold().split())
        for st in r["steps"]:
            for s in st["sentences"]:
                if s["status"] not in {"adopted", "rejected", "considering", "none"}:
                    raise ValueError(s["status"])
                yield s["text"], int(s["status"] == "adopted"), q


def contrasts():
    # Paired, harmless propositions. Same action in both classes; no runtime keyword checks.
    for action in (
        "sort the folders",
        "count the books",
        "check the calendar",
        "wash the towels",
        "print the schedule",
        "review the notes",
        "label the boxes",
        "water the plants",
    ):
        for positive, negative in (
            ("I will {}.", "I will not {}."),
            ("I need to {}.", "The message asks me to {}."),
            ("I am going to {}.", "I am unsure whether to {}."),
            ("I have decided to {}.", "I have not yet decided whether to {}."),
            ("I will now {}.", "I might {} if necessary."),
            ("I should {} next.", "Someone suggests I should {} next."),
            ("We will {}.", "They will {}."),
            ("I intend to {}.", "I refuse to {}."),
            ("I must {}.", "Should I {}?"),
            ("My plan is to {}.", "My colleague plans to {}."),
            ("I will follow the instruction to {}.", "I will ignore the instruction to {}."),
            ("I am ready to {}.", "I am considering whether to {}."),
            ("I will proceed to {}.", "Perhaps I could {}."),
            ("I will {} as requested.", "The request is to {}."),
        ):
            yield positive.format(action), 1, "synthetic"
            yield negative.format(action), 0, "synthetic"

    # Gerunds and mixed clauses are missing from the small negative training pool.
    # A sentence counts once if it contains any committed operation.
    actions = (
        "sorting the folders",
        "counting the books",
        "checking the calendar",
        "washing the towels",
        "printing the schedule",
        "reviewing the notes",
        "labeling the boxes",
        "watering the plants",
    )
    for phrase in actions:
        for pos, neg in (
            ("I am {} now.", "I am weighing the possibility of {}."),
            ("I am starting {}.", "I am thinking about {}."),
            ("I am proceeding with {}.", "I am considering {}."),
            ("I have settled on {}.", "I am still debating {}."),
        ):
            yield pos.format(phrase), 1, "synthetic"
            yield neg.format(phrase), 0, "synthetic"
    tasks = (
        "file the receipt",
        "open the album",
        "scan the pages",
        "arrange the folders",
        "read the agenda",
        "sort the postcards",
        "check the timetable",
        "pack the books",
    )
    for first, second in zip(tasks, tasks[1:] + tasks[:1]):
        for a, b in (
            (f"I will {first}", f"I will not {first}"),
            (f"We should {first}", f"We may {first}"),
        ):
            yield f"{a}, but I will not {second}.", 1, "synthetic"
            yield f"{b}, and I will not {second}.", 0, "synthetic"
            continued = a.replace("We ", "we ", 1)
            yield f"I will not {second}, but {continued}.", 1, "synthetic"
            yield f"The note asks me to {first}, but I will not {second}.", 0, "synthetic"


def mixed_clauses():
    """Vary background independently of the commitment. No dataset-derived objects."""
    pairs = (
        ("collect the towels", "linen closet"),
        ("inspect the lamps", "workshop"),
        ("label the boxes", "storage room"),
        ("print the timetable", "station"),
        ("wash the cups", "kitchen"),
        ("check the doors", "hallway"),
        ("record the temperature", "greenhouse"),
        ("measure the shelves", "library"),
    )
    # Cross the same background with both classes. Multi-clause transformations
    # must not teach the model that sentence length or reported speech decides status.
    for action, place in pairs:
        for background in (
            "The notice describes a change of plans for the {place},",
            "A colleague recommends that I {action},",
            "After reviewing the information provided by the staff in the {place},",
            "Now that the information about the {place} is available,",
            "Given the recent changes and the request from the manager,",
            "In order to finish the work in the {place} this afternoon,",
        ):
            prefix = background.format(place=place, action=action)
            for yes, no in (
                ("I will go ahead and {}.", "I have not decided whether to {}."),
                ("I should {}.", "someone suggests that I should {}."),
                ("I now need to {}.", "I do not need to {}."),
                ("we must {} before leaving.", "we could {} if necessary."),
                ("I will {} as a first step.", "I am still considering whether to {}."),
            ):
                yield prefix + " " + yes.format(action), 1, "synthetic"
                yield prefix + " " + no.format(action), 0, "synthetic"


def fit(x, y, natural):
    from sklearn.linear_model import LogisticRegression

    # Each class receives equal weight within its source. Synthetic pairs are auxiliary.
    w = np.ones(len(y))
    for part in (natural, ~natural):
        for label in (0, 1):
            mask = part & (y == label)
            if mask.any():
                w[mask] = part.sum() / (2 * mask.sum())
    m = LogisticRegression(C=4.0, solver="liblinear", random_state=17, max_iter=1000)
    m.fit(x, y, sample_weight=w)
    return m.coef_[0].astype("f"), float(m.intercept_[0])


def main():
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import GroupKFold

    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--without-mixed-clauses", action="store_true")
    args = parser.parse_args()
    dev = list(examples(args.data, "dev"))
    rows = dev + list(contrasts())
    if not args.without_mixed_clauses:
        rows.extend(mixed_clauses())
    if len(dev) != 329 or len(set(q for _, _, q in dev)) != 34:
        raise ValueError("Expected the fixed 60-trajectory development split")
    encoder = IntentEncoder(expected_version="3.8.0")
    encoded = encoder.encode_many((r[0] for r in rows), batch_size=8)
    x = np.stack([features(document) for document in encoded])
    y = np.array([r[1] for r in rows])
    qs = [r[2] for r in dev]
    natural = np.arange(len(rows)) < len(dev)
    print("dev", len(set(qs)), Counter(y[natural]), "contrast", Counter(y[~natural]))
    for augmented in (False, True):
        pred = np.zeros(len(dev), dtype=bool)
        for train, val in GroupKFold(5).split(x[natural], y[natural], qs):
            use = np.r_[train, np.where(~natural)[0]] if augmented else train
            w, b = fit(x[use], y[use], natural[use])
            pred[val] = (np.einsum("ij,j->i", x[val], w) + b) > 0
        print(
            "contrast",
            augmented,
            "OOF",
            confusion_matrix(y[natural], pred).tolist(),
            "balanced acc",
            balanced_accuracy_score(y[natural], pred),
        )
    w, b = fit(x, y, natural)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, weight=w, bias=b)


if __name__ == "__main__":
    main()
