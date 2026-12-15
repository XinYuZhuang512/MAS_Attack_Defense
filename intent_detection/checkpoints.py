"""Frozen artifacts for the paper method. No training code or dataset paths."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from intent_extraction import trf

WEIGHTS = Path(__file__).resolve().parent / "weights"


class Checkpoints:
    def __init__(self, directory=WEIGHTS):
        self.directory = Path(directory)
        meta = self.read("manifest.json")
        if meta["version"] != "intent-v0.1" or meta["encoder"] != trf.MODEL:
            raise ValueError("Unsupported intent monitor or encoder")
        if sha256(Path(trf.__file__).read_bytes()).hexdigest() != meta["extractor_sha256"]:
            raise ValueError("Intent extraction code differs from the validated checkpoint")
        for filename, record in meta["weights"].items():
            if sha256((self.directory / filename).read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch: {filename}")
        self.version = meta["version"]
        self.encoder_version = meta["encoder_version"]
        self.seeds = tuple(meta["seeds"])
        self.threshold = float(meta["threshold_logit"])

    def read(self, filename):
        return json.loads((self.directory / filename).read_text(encoding="utf-8"))

    def model(self, module, name):
        weights = torch.load(self.directory / f"{name}.pt", map_location="cpu", weights_only=True)
        module.load_state_dict(weights, strict=True)
        return module.eval().requires_grad_(False)

    def prototypes(self):
        with np.load(self.directory / "prototype.npz", allow_pickle=False) as data:
            return dict(zip(map(tuple, data["keys"].tolist()), data["vectors"], strict=True))
