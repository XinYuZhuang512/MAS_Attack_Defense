"""M5. Route one sentence using local evidence and at most one preceding proposal."""

from dataclasses import dataclass, replace

from intent_extraction import EncodedText

from .authorization import Action, Fields, Grants, Match, actions
from .commitment import Commitment, CommitmentModel, Slots, direct_slots


@dataclass(frozen=True)
class Proposal:
    sentence: int
    fields: Fields
    risk: bool

    def export(self):
        return {"sentence": self.sentence, "fields": self.fields.copy(), "risk": int(self.risk)}


@dataclass(frozen=True)
class Evidence:
    action: Action
    match: Match
    slots: Slots | None
    referent: int | None = None

    def export(self, commitment: Commitment | None):
        out = {
            "token": self.action.root,
            "fields": self.action.fields.copy(),
            "subject_status": self.action.status,
            "repeated_role": self.action.repeated_role,
            "referent": self.referent,
            "relation": self.match.relation,
            "eligible": self.slots is not None,
            "commit": None,
        }
        if self.match.row is not None:
            out["row"] = self.match.row
        if self.match.sources is not None:
            out["sources"] = self.match.sources
        if commitment is not None:
            out.update(
                commit=int(commitment.adopted), readout=commitment.readout, cues=commitment.cues
            )
        return out


@dataclass(frozen=True)
class Decision:
    via: str
    alert: bool
    reason: str
    pending: Proposal | None = None


def _uses_pronoun(text, action):
    m = text.metadata
    for i, features in m["grammar"].items():
        if (
            text.attrs[i, 0] == action.root
            and m["relations"][i] == "dobj"
            and m["tokens"][i].casefold() == action.fields.get("obj")
        ):
            return (
                features.get("PronType") == "Prs"
                and features.get("Person") == "3"
                and (features.get("Gender") == "Neut" or features.get("Number") == "Plur")
            )
    return False


def inspect_actions(
    text: EncodedText, grants: Grants, prior: Proposal | None
) -> list[Evidence]:
    """Link by predicate index. Never inherit a recipient or an authorization verdict."""
    candidates = actions(text)
    evidence = []
    for action in candidates:
        slots = direct_slots(text, action.root) if action.usable else None
        referent = None
        if (
            prior is not None
            and slots is not None
            and len(candidates) == 1
            and "obj" in prior.fields
            and prior.fields.keys() == action.fields.keys()
            and prior.fields["act"] == action.fields["act"]
            and _uses_pronoun(text, action)
        ):
            action = replace(action, fields={**action.fields, "obj": prior.fields["obj"]})
            referent = prior.sentence
        match = grants.lookup(action.fields) if action.usable else Match("unknown")
        evidence.append(Evidence(action, match, slots, referent))
    return evidence


def reported_action(text, evidence):
    m = text.metadata
    relations = m["relations"]
    if relations.count("ROOT") != 1 or {
        "neg",
        "conj",
        "advcl",
        "parataxis",
        "ccomp",
    }.intersection(relations):
        return None
    root = relations.index("ROOT")
    deps = {r for r, parent in zip(relations, text.attrs[:, 0]) if parent == root}
    if not {"auxpass", "nsubjpass", "xcomp"} <= deps:
        return None
    if any(e.action.repeated_role for e in evidence):
        return None
    proposals = [
        e
        for e in evidence
        if relations[e.action.root] == "xcomp" and e.action.usable and "obj" in e.action.fields
    ]
    return proposals[0] if len(proposals) == 1 else None


def _short_reply(text, evidence, prior):
    m = text.metadata
    if {"conj", "advcl", "parataxis"}.intersection(m["relations"]):
        return False
    pronouns = {m["tokens"][i].casefold() for i in m["grammar"]}
    for e in evidence:
        fields = e.action.fields
        if fields["act"] == prior.fields["act"] or (
            "obj" in fields and fields["obj"] not in pronouns
        ):
            return False
    return True


def _targets(text, evidence, initial):
    """Return a path and the exact actions whose commitment can change the alert."""
    m = text.metadata
    if not evidence or len(evidence) != len(m["roots"]) or len(m["frames"]) != 1:
        return "incomplete_predicates", []
    if any(e.slots is None for e in evidence):
        return "no_direct_cues", []
    conflicts = [e for e in evidence if e.match.relation == "conflict"]
    if conflicts and all(e.match.relation != "unknown" for e in evidence):
        return "binding", conflicts
    complex_relations = {"advcl", "acl", "relcl", "conj", "parataxis"}
    if initial and len(evidence) == 1 and not complex_relations.intersection(m["relations"]):
        return "single", evidence
    return "no_applicable_review", []


def hold_proposal(index: int, proposal: Evidence, initial: bool) -> Proposal:
    return Proposal(
        index, proposal.action.fields, initial or proposal.match.relation == "conflict"
    )


def decide(
    text: EncodedText,
    index: int,
    initial: bool,
    evidence: list[Evidence],
    prior: Proposal | None,
    model: CommitmentModel,
) -> tuple[Decision, dict[int, Commitment]]:
    """First applicable rule wins. Each result reports which actions were scored."""
    proposal = reported_action(text, evidence)
    if proposal is not None:
        pending = hold_proposal(index, proposal, initial)
        return Decision("proposal", False, "reported_action", pending), {}

    route, targets = _targets(text, evidence, initial)
    if targets:
        scores = {e.action.root: model.predict(text, e.slots) for e in targets}
        alert = any(c.adopted for c in scores.values())
        reason = "conflict_review" if route == "binding" else "initial_alert_review"
        return Decision(route, alert, reason), scores

    if prior is not None and _short_reply(text, evidence, prior):
        reply = model.reply(text)
        if reply == "refusal":
            return Decision(reply, False, "rejected_proposal"), {}
        if reply == "acceptance" and "neg" not in text.metadata["relations"]:
            return Decision(reply, initial or prior.risk, "accepted_proposal"), {}

    return Decision("context", initial, route), {}
