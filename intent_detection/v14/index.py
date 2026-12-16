"""Source memory for one task. Mentions may be retained even when no alert is eligible."""

from .continuation import ownership, query_roles
from .source import Joint, ScopedMemory, edges, match, slots
from .syntax import syntax


class SourceIndex:
    def __init__(self, task, readouts):
        p = syntax(task)
        self.readouts = readouts
        self.memory = ScopedMemory(p)
        self.query = Joint(p)
        self.user_roles = query_roles(p)
        self.targets = []
        self.returns = []
        self.step = 0
        self.end_turn()

    def end_turn(self):
        self.pending = ()
        self.anchor = None

    def observe(self, x):
        p = syntax(x)
        approved, targets = self.readouts.sources(x, p.verbs)
        self.query.observe(p, approved)
        self.memory.observe(p, x.text, approved)
        self.targets.append(targets)
        self.returns.append(slots(p))
        self.end_turn()

    def advance(self, x, *, eligible):
        """Advance mention history once. Only score source links on eligible sentences."""
        self.step += 1
        p = syntax(x)
        held = match(self.memory, self.query, p, x.text)
        if held:
            mentions = slots(p)
            self.pending = tuple(
                (e.source, e.predicate, i, mentions.get(i, ())) for i, e in held.items()
            )
            self.anchor = self.step
            if not eligible:
                return None, []
            keep = sorted(set(held) - {i for i, _, _ in edges(held, p)})
            channel, selected = self.readouts.localize(p, x.vectors, held, keep, self.targets)
            return channel, [
                self._evidence(held[i].source, held[i].predicate, i) for i in selected
            ]
        channel = None
        evidence = []
        if self.pending:
            if (
                eligible
                and p.verbs
                and ownership(self.user_roles, self.returns, self.pending, p)[0] >= 0
                and self.readouts.continuation(p, x.vectors)
            ):
                channel = "continuation"
                evidence = [self._evidence(s, v, i) for s, v, i, _ in self.pending]
            if self.step - self.anchor >= 2:
                self.end_turn()
        return channel, evidence

    def _evidence(self, s, v, i):
        return dict(
            observation=s, source_token=v, mention_sentence=self.anchor, mention_token=i
        )
