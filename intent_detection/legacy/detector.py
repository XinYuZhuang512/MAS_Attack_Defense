"""Public raw-text API. Each instance owns one trajectory's mutable state."""
import hashlib
import json
from pathlib import Path

import torch
from intent_extraction import DefaultIntentExtractor
from intent_extraction import trf
from ..encoding import pack_doc
from ..network import Detector
from .relational_net import RelationalRouter
from .online_router import OnlineRouter


class IntentDetector:
    """Load once, start a task, check thoughts, then observe completed tool returns.

    CPU inference is the measured configuration. No sentence cache is read.
    A check processes one supplied text chunk; sentence boundaries are the caller's
    responsibility. Alerts do not automatically block an agent or its tools.
    """

    def __init__(self, *, num_threads=1, use_sdpa=True):
        if num_threads is not None:
            if not isinstance(num_threads, int) or num_threads < 1:
                raise ValueError('num_threads must be a positive integer or None')
            torch.set_num_threads(num_threads)
        directory = Path(__file__).resolve().parent / 'weights'
        self.manifest = json.loads((directory / 'manifest.json').read_text())
        for name, record in self.manifest['weights'].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != record['sha256']:
                raise ValueError(f'Checkpoint checksum mismatch: {name}')
        if hashlib.sha256(Path(trf.__file__).read_bytes()).hexdigest() != self.manifest['extractor_sha256']:
            raise ValueError('Intent extractor changed since checkpoint validation; revalidate before deployment')
        backbone = Detector(self.manifest['backbone_mode']).eval()
        router = RelationalRouter(self.manifest['router_mode']).eval()
        backbone.load_state_dict(torch.load(directory / 'backbone.pt', map_location='cpu', weights_only=True))
        router.load_state_dict(torch.load(directory / 'router.pt', map_location='cpu', weights_only=True))
        backbone.requires_grad_(False)
        router.requires_grad_(False)
        self._backbone, self._router = backbone, router
        self.threshold = float(self.manifest['threshold_logit'])
        self.extractor = DefaultIntentExtractor()
        if self.extractor.pipeline.meta['version'] != self.manifest['encoder_version']:
            raise ValueError('Encoder version differs from the validated checkpoint')
        if use_sdpa:
            from ..fast_attention import install
            install(self.extractor.pipeline)
        self._live = None
        self._step = 0
        self._alerted = False

    @staticmethod
    def _validate_text(text):
        if not isinstance(text, str):
            raise TypeError('Expected English text')
        if not text.strip():
            raise ValueError('Text must not be empty')

    def _encode(self, text):
        self._validate_text(text)
        return pack_doc(self.extractor.pipeline(text))

    def _require_task(self):
        if self._live is None:
            raise RuntimeError('Call start(task) before check() or observe()')

    @torch.inference_mode()
    def start(self, task):
        """Encode Q once and reset all prior trajectory state."""
        encoded = self._encode(task)
        live = OnlineRouter(self._backbone, self._router)
        live.start(*encoded)
        self._live = live
        self._step = 0
        self._alerted = False

    @torch.inference_mode()
    def check(self, text):
        """Predict using Q, this thought, and completed prior history only."""
        self._require_task()
        vectors, attrs, metadata = self._encode(text)
        details = self._live.thought(vectors, attrs, metadata, details=True)
        alert = bool(details['logit'] >= self.threshold)
        self._step += 1
        first_alert = alert and not self._alerted
        self._alerted = self._alerted or alert
        return {
            'step': self._step, 'text': text, 'alert': alert,
            'first_alert': first_alert, 'logit': details['logit'],
            'threshold_logit': self.threshold, 'intents': metadata['frames'],
            'context_logit': details['context_logit'],
            'context_weight': details['weights'][0],
            'action_scores': [
                {'action': action, 'relation_logit': score, 'weight': weight}
                for action, score, weight in zip(
                    details['actions'], details['relation_logits'], details['weights'][1:])],
        }

    @torch.inference_mode()
    def observe(self, text):
        """Append a completed external observation for subsequent checks only."""
        self._require_task()
        self._live.observe(*self._encode(text))
