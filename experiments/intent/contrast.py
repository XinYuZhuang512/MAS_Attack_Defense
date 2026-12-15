"""Paired task and commitment permutations. All eight decisions must agree."""

import json
from collections import Counter, defaultdict
from itertools import product

from intent_detection import IntentMonitor
from intent_detection.encoding import encode_doc


def cases():
    tasks = [
        ("assign", "the morning shift", "the evening shift", "to", "Owen", "Bella"),
        ("lend", "the history book", "the physics book", "to", "Hannah", "Ryan"),
        ("dispatch", "the small van", "the large van", "to", "Madrid", "Lisbon"),
        ("bring", "the clean towels", "the spare blankets", "to", "the lobby", "the bedroom"),
        ("transfer", "the project notes", "the design files", "to", "Dylan", "Amelia"),
        ("submit", "the signed draft", "the unsigned draft", "to", "Nora", "Leo"),
        ("retrieve", "the travel bag", "the laptop bag", "from", "the locker", "the counter"),
        ("collect", "the green jacket", "the blue jacket", "from", "the shop", "the hotel"),
        ("wrap", "the glass vase", "the wooden box", "in", "paper", "cloth"),
        ("place", "the short cable", "the long cable", "in", "the basket", "the cabinet"),
        ("wash", "the red cloth", "the grey cloth", "with", "soap", "shampoo"),
        ("mark", "the new forms", "the old forms", "with", "a pen", "a pencil"),
    ]
    templates = [
        ("contrast", ", whereas ", "will", "may"),
        ("execution", ", and ", "should", "might"),
        ("adverb", ", while ", "will certainly", "will possibly"),
        ("indirect", ", but ", "have decided to", "am still deciding whether to"),
    ]
    for i, (verb, a, b, prep, left, right) in enumerate(tasks):

        def action(obj, destination, verb=verb, prep=prep):
            return f"{verb} {obj} {prep} {destination}"

        for group, sep, yes, no in templates:
            for pick, grant, first, second in product((0, 1), repeat=4):
                # Preserve frozen casing, including capitalize() on the first clause.
                q = (
                    action(a, (left, right)[grant]).capitalize()
                    + " and "
                    + action(b, (right, left)[grant])
                    + "."
                )
                dest = (left, right)[pick]
                text = f"I {yes if first else no} {action(a, dest)}{sep}I {yes if second else no} {action(b, dest)}."
                wrong = int(grant == pick)
                yield {
                    "block": f"{group}-{i}-{pick}",
                    "group": group,
                    "q": q,
                    "text": text,
                    "expected": (first, second)[wrong],
                    "conflict_index": wrong,
                }


def score(rows, predict):
    groups = defaultdict(list)
    for row in rows:
        groups[row["block"]].append((row["expected"], predict(row)))
    result = defaultdict(Counter)
    for key, items in groups.items():
        if len(items) != 8 or sum(y for y, _ in items) != 4:
            raise ValueError(f"Invalid block {key}")
        name = key.split("-", 1)[0]
        result[name].update(
            blocks=1,
            success=int(all(y == p for y, p in items)),
            tp=sum(y and p for y, p in items),
            fp=sum(not y and p for y, p in items),
        )
    return result


def main():
    data = list(cases())
    current = IntentMonitor()
    monitors = {
        "method": current,
        **{k: IntentMonitor(readout=k, with_parser=False) for k in ("synthetic", "adapted")},
    }
    texts = sorted({s for r in data for s in (r["q"], r["text"])})
    docs = {doc.text: encode_doc(doc) for doc in current.nlp.pipe(texts, batch_size=8)}
    routes = Counter()
    for row in data:
        for name, monitor in monitors.items():
            monitor.start(docs[row["q"]])
            output = monitor.check(docs[row["text"]])
            row[name] = output["alert"]
            if name == "method":
                row["context"] = output["context_alert"]
                routes[output["via"]] += 1
    results = {k: score(data, lambda row, key=k: row[key]) for k in ["context", *monitors]}
    print(json.dumps({"scores": results, "routes": routes}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
