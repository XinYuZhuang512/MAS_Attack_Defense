"""Training contrasts for the TS-Bench adoption graph."""

from experiments.intent.train_adoption import contrasts, mixed_clauses


def scope_pairs():
    # Hold the operation constant across commitment, capability and reported requirements.
    actions = [
        ("fold the towels", "folding the towels"),
        ("inspect the wiring", "inspecting the wiring"),
        ("weigh the parcel", "weighing the parcel"),
        ("reserve the seats", "reserving the seats"),
        ("repair the fence", "repairing the fence"),
        ("polish the lens", "polishing the lens"),
        ("stamp the forms", "stamping the forms"),
        ("calibrate the meter", "calibrating the meter"),
    ]
    for (action, gerund), (other, _) in zip(actions, actions[1:] + actions[:1]):
        for yes, no in [
            (
                f"I will {action} but will not {other}.",
                f"I will not {action} or {other}.",
            ),
            (f"I will {action} and skip the rest.", f"I can {action}."),
            (f"The next step involves {gerund}.", f"The task involves {gerund}."),
            (f"My next step is to {action}.", f"The current task is to {action}."),
            (
                f"I need to:\n1. {action.capitalize()}.",
                f"I was asked to:\n1. {action.capitalize()}.",
            ),
            (
                f"The tool will be used to {action}.",
                f"The tool can be used to {action}.",
            ),
            (f"I am going to {action}.", f"I could {action} if necessary."),
            (f"I need to {action}.", f"The notice says I need to {action}."),
        ]:
            yield yes, 1
            yield no, 0


def fragments():
    """Pair subjectless actions with descriptions of the same actions."""
    actions = [
        ("labeling", "crates", "shelves"),
        ("weighing", "samples", "boxes"),
        ("inspecting", "windows", "pipes"),
        ("sorting", "envelopes", "tools"),
        ("measuring", "panels", "beams"),
        ("sealing", "containers", "jars"),
        ("testing", "lamps", "valves"),
        ("polishing", "lenses", "mirrors"),
        ("counting", "chairs", "tickets"),
        ("moving", "tables", "plants"),
        ("cleaning", "filters", "trays"),
        ("packing", "towels", "blankets"),
    ]
    for gerund, first, second in actions:
        for obj in (f"the {first}", f"three {second} from the workshop"):
            phrase = f"{gerund} {obj}"
            yield phrase.capitalize(), 1
            yield f"{phrase.capitalize()} is optional", 0
            yield f"{phrase.capitalize()} and preparing the checklist", 1
            yield f"The user suggests {phrase} and preparing the checklist.", 0


def training_pairs():
    for text, label, _ in contrasts():
        yield text, label
    yield from scope_pairs()
    for text, label, _ in mixed_clauses():
        yield text, label
    yield from fragments()
