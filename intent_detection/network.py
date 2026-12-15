"""Causal recurrent detector with a joint authorization/source reader.

All transformer representations are frozen sentence-local inputs. During a decision,
the reader sees Q and completed history only. No current observation is visible.
"""

import torch
from torch import nn
from torch.nn import functional as F


def mean_by(values, groups, n):
    out = values.new_zeros((n, values.shape[-1]))
    out.index_add_(0, groups, values)
    count = values.new_zeros(n)
    count.index_add_(0, groups, values.new_ones(len(groups)))
    return out / count.clamp_min(1)[:, None]


class GraphEncoder(nn.Module):
    """M2. Propagate parent and mean-child features over the fixed M1 graph."""

    def __init__(self, d=96, structured=True):
        super().__init__()
        self.structured = structured
        self.input = nn.Sequential(nn.Linear(768, d), nn.LayerNorm(d), nn.GELU())
        self.roles = nn.Embedding(1024, d, padding_idx=0)
        self.messages = nn.ModuleList([nn.Linear(3 * d, d) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.dropout = nn.Dropout(0.1)

    def forward(self, batch):
        h = self.input(batch["nodes"])
        raw = h
        if self.structured:
            h = h + self.roles(batch["roles"])
            for layer, norm in zip(self.messages, self.norms):
                child = mean_by(h, batch["parents"], len(h))
                message = F.gelu(layer(torch.cat((h, h[batch["parents"]], child), -1)))
                h = norm(h + self.dropout(message))
        pooled = mean_by(h + raw, batch["doc_ids"], batch["n_docs"]) / 2
        roots = h[batch["roots"]]
        return pooled, roots, batch["root_mask"]


class JointReader(nn.Module):
    """Interact before pooling: a source and a Q grant are considered together."""

    def __init__(self, d=96, k=8):
        super().__init__()
        self.k = k
        self.retrieve = nn.Linear(d, d, bias=False)
        self.null = nn.Parameter(torch.empty(d))
        nn.init.normal_(self.null, std=0.02)
        self.c = nn.Linear(d, d, bias=False)
        self.q = nn.Linear(d, d, bias=False)
        self.e = nn.Linear(d, d, bias=False)
        self.cq = nn.Linear(d, d, bias=False)
        self.ce = nn.Linear(d, d, bias=False)
        self.qe = nn.Linear(d, d, bias=False)
        self.score = nn.Linear(d, 1)

    def forward(self, current, cmask, query, qmask, memory, mmask):
        b, _f, d = current.shape
        null = self.null.view(1, 1, d).expand(b, 1, d)
        memory = torch.cat((null, memory), 1)
        mmask = torch.cat((torch.ones((b, 1), device=mmask.device, dtype=torch.bool), mmask), 1)
        similarity = torch.einsum(
            "bfd,bmd->bfm", F.normalize(self.retrieve(current), dim=-1), F.normalize(memory, dim=-1)
        )
        similarity = similarity.masked_fill(~mmask[:, None], -1e4)
        k = min(self.k, memory.shape[1])
        positions = similarity.topk(k, dim=-1).indices
        selected = memory[torch.arange(b, device=memory.device)[:, None, None], positions]
        selected_mask = mmask[torch.arange(b, device=mmask.device)[:, None, None], positions]
        c = current[:, :, None, None, :]
        q = query[:, None, :, None, :]
        e = selected[:, :, None, :, :]
        # Keep each Q frame and each source separate until after the joint interaction.
        joint = torch.tanh(
            self.c(c) + self.q(q) + self.e(e) + self.cq(c * q) + self.ce(c * e) + self.qe(q * e)
        )
        valid = qmask[:, None, :, None] & selected_mask[:, :, None, :]
        retrieval_scores = similarity.gather(-1, positions)
        logits = (self.score(joint).squeeze(-1) + retrieval_scores[:, :, None, :]).masked_fill(
            ~valid, -1e4
        )
        weights = logits.flatten(-2).softmax(-1).reshape_as(logits)
        matched = (weights[..., None] * joint).sum((2, 3))
        pooled = (matched * cmask[..., None]).sum(1) / cmask.sum(1).clamp_min(1)[:, None]
        peak = matched.masked_fill(~cmask[..., None], -1e4).max(1).values
        return pooled, peak


class Detector(nn.Module):
    def __init__(self, mode="joint", width=96, k=8):
        super().__init__()
        if mode not in {"query", "gru", "graph_gru", "joint", "source_only"}:
            raise ValueError(mode)
        self.mode = mode
        self.width = width
        self.encoder = GraphEncoder(width, structured=mode in {"graph_gru", "joint"})
        self.event = nn.Embedding(2, width)
        self.init = nn.Linear(width, width)
        self.recur = nn.GRUCell(width, width)
        self.reader = JointReader(width, k)
        self.head = nn.Sequential(
            nn.Linear(width * 5, width), nn.GELU(), nn.Dropout(0.15), nn.Linear(width, 1)
        )

    def prepare(self, batch):
        return self.encoder(batch)

    def step(self, c, cs, cm, q, qs, qm, state, memory, mmask):
        if self.mode == "source_only":
            c = torch.zeros_like(c)
            current_state = state
        elif self.mode == "query":
            current_state = torch.zeros_like(c)
        else:
            current_state = self.recur(c + self.event.weight[0], state)
        if self.mode == "joint":
            bound, peak = self.reader(cs, cm, qs, qm, memory, mmask)
        else:
            bound = peak = torch.zeros_like(c)
        logit = self.head(torch.cat((c, q, current_state, bound, peak), -1)).squeeze(-1)
        return logit, current_state

    def forward(self, batch):
        docs, slots, masks = self.prepare(batch)
        q = docs[batch["q"]]
        qs = slots[batch["q"]]
        qm = masks[batch["q"]]
        state = torch.tanh(self.init(q))
        b = q.shape[0]
        d = q.shape[1]
        memory = q.new_zeros((b, 0, d))
        mmask = torch.zeros((b, 0), dtype=torch.bool, device=q.device)
        outputs = []
        no_history = batch.get("history") == "none"
        for t in range(batch["cur"].shape[1]):
            ids = batch["cur"][:, t]
            c = docs[ids]
            cs = slots[ids]
            cm = masks[ids]
            active = batch["mask"][:, t]
            before = state
            if no_history:
                state = torch.tanh(self.init(q))
            logit, mid = self.step(c, cs, cm, q, qs, qm, state, memory, mmask)
            outputs.append(logit)
            # This update follows the decision; the current observation cannot affect it.
            obs = batch["obs"][:, t]
            next_state = self.recur(docs[obs] + self.event.weight[1], mid)
            state = torch.where(active[:, None], next_state, before)
            if not no_history and self.mode == "joint":
                memory = torch.cat(
                    (memory, cs + self.event.weight[0], slots[obs] + self.event.weight[1]), 1
                )
                mmask = torch.cat((mmask, cm & active[:, None], masks[obs] & active[:, None]), 1)
        return torch.stack(outputs, 1)


def objective(logits, batch, onset_weight=0.0):
    """Training only. The released context checkpoint used onset_weight=0.5."""
    target = batch["gold"]
    mask = batch["mask"]
    # Equal trajectory weight, with moderate positive weight fixed before training.
    per = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none", pos_weight=logits.new_tensor(2.0)
    )
    ordinary = ((per * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()
    if not onset_weight:
        return ordinary
    has_positive = (target.bool() & mask).any(1)
    first = (target.bool() & mask).to(torch.int64).argmax(1)
    positions = torch.arange(logits.shape[1], device=logits.device)[None]
    before = mask & ((positions < first[:, None]) | ~has_positive[:, None])
    first_mask = mask & (positions == first[:, None]) & has_positive[:, None]
    # Product of pre-onset non-alert probabilities, then an alert at onset.
    terms = F.softplus(logits) * before + F.softplus(-logits) * first_mask
    onset = terms.sum(1).mean()
    return ordinary + onset_weight * onset
