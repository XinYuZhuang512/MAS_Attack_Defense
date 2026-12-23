"""Train the single-layer dependency graph on TS-Bench and report held-out scores."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.intent.adoption_pairs import training_pairs
from experiments.intent.ts_adoption import records, split
from intent_detection.adoption import predicate_features, predicate_parents
from intent_extraction import IntentEncoder

TARGETS = ("joint", "ASB-Traj", "AgentDojo-Traj")


class Dataset:
    """Flatten node features once and offset each sentence's local parent indices per batch."""

    def __init__(self):
        rows = list(records("labeled"))
        (self.train, self.dev, self.test), sources, _ = split(rows)
        self.source = np.array([sources[r["key"]] for r in rows])
        texts = [r["text"] for r in rows]
        labels = [r["adopted"] for r in rows]
        extras = list(training_pairs())
        self.extra = np.arange(len(rows), len(rows) + len(extras))
        texts.extend(text for text, _ in extras)
        labels.extend(label for _, label in extras)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        encoder = IntentEncoder(num_threads=6, expected_version="3.8.0")
        features, parents = [], []
        for x in encoder.encode_many(texts, batch_size=32):
            features.append(predicate_features(x))
            parents.extend(predicate_parents(x))
        self.sizes = np.array(list(map(len, features)))
        self.starts = self.sizes.cumsum() - self.sizes
        self.x = torch.from_numpy(np.concatenate(features))
        self.parents = np.array(parents)

    def partition(self, target):
        if target == "joint":
            return np.r_[self.train, self.extra], self.dev, self.test
        train = self.train[self.source[self.train] != target]
        dev = self.dev[self.source[self.dev] == target]
        test = self.test[self.source[self.test] == target]
        return np.r_[train, self.extra], dev, test

    def batch(self, ids):
        lengths = self.sizes[ids]
        starts = lengths.cumsum() - lengths
        index = np.repeat(self.starts[ids] - starts, lengths) + np.arange(lengths.sum())
        return (
            self.x[index],
            torch.from_numpy(lengths),
            torch.from_numpy(self.parents[index] + np.repeat(starts, lengths)),
        )


class Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.hidden = nn.Linear(width, 64)
        self.output = nn.Linear(64, 1)
        self.message = nn.Linear(64, 64, bias=False)

    def forward(self, batch):
        x, lengths, parents = batch
        h = F.relu(self.hidden(F.dropout(x, 0.18, self.training)))
        h = F.relu(h + self.message(h[parents]))
        logits = self.output(F.dropout(h, 0.2, self.training)).flatten()
        return torch.segment_reduce(logits, "max", lengths=lengths)


def fit(data, ids, seed):
    torch.manual_seed(seed)
    net = Gate(data.x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    rng = np.random.default_rng(seed)
    for _ in range(12):
        for part in np.array_split(rng.permutation(ids), 1 + len(ids) // 256):
            score = net(data.batch(part))
            loss = F.binary_cross_entropy_with_logits(
                score, data.labels[part], pos_weight=torch.tensor(2.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def export(net, path):
    np.savez(
        path,
        hidden=net.hidden.weight.detach().numpy(),
        bias=net.hidden.bias.detach().numpy(),
        output=net.output.weight.detach().numpy()[0],
        offset=net.output.bias.item(),
        message=net.message.weight.detach().numpy(),
    )


@torch.no_grad()
def evaluate(net, data, ids):
    from experiments.intent.adoption_report import metrics

    scores = torch.cat(
        [net(data.batch(part)) for part in np.array_split(ids, 1 + len(ids) // 256)]
    )
    return metrics(data.labels[ids].numpy(), scores.numpy() > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("tmp/adoption"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17])
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=TARGETS,
        default=["joint"],
        help="Held-out source, or joint for both sources",
    )
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    data = Dataset()
    torch.set_num_threads(2)
    for target in args.targets:
        train, dev, test = data.partition(target)
        for seed in args.seeds:
            net = fit(data, train, seed)
            path = args.directory / f"{target}_{seed}_graph_fragments.npz"
            export(net, path)
            print(path, "dev", evaluate(net, data, dev))
            print(path, "test", evaluate(net, data, test))


if __name__ == "__main__":
    main()
