"""
Sequential Concept Bottleneck Model (baseline champion, Round 0).

Lives in the Maker-editable workspace: the loop may later change the encoder,
the bottleneck, or how concepts reach the label head. It implements the model
contract the Verifier (protected/final_evaluator.py) expects:

    predict_labels(x)                 -> (N,) int
    predict_concepts(x)               -> {factor: (N,) int}
    predict_labels_from_concepts(c)   -> (N,) int      (concept intervention)

Architecture:  image -> CNN encoder -> 6 concept heads -> concept probs
               -> label head -> 8-class label.
The label head sees ALL concept probabilities, so with the 95% object_hue
shortcut in the biased training set it can (and does) lean on colour — the
hidden shortcut the loop must later diagnose and repair.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "protected"))
import task_spec as T

CONCEPT_ORDER = list(T.FACTOR_NAMES)                 # fixed concat order
CONCEPT_DIMS = {n: T.FACTOR_SIZES[T.FACTOR_INDEX[n]] for n in CONCEPT_ORDER}
CONCEPT_TOTAL = sum(CONCEPT_DIMS.values())           # 57


# Task-relevant concepts that are ALLOWED to reach the label head.
# The target is y = f(shape, scale); nuisance factors (the three hues,
# orientation) must NOT be able to decide the label. Restricting the label
# head's input to this subset removes the object_hue shortcut structurally.
LABEL_CONCEPTS_DEFAULT = ["shape", "scale"]


class SequentialCBM(nn.Module):
    def __init__(self, feat_dim: int = 256, label_hidden: int = 128,
                 label_input: str = "probs", label_concepts=None):
        super().__init__()
        self.feat_dim = feat_dim
        self.label_input = label_input               # 'probs' over label_concepts
        # Which concepts feed the label head (default: task-relevant only).
        self.label_concepts = (list(label_concepts) if label_concepts is not None
                               else list(LABEL_CONCEPTS_DEFAULT))
        self.label_in_dim = sum(CONCEPT_DIMS[n] for n in self.label_concepts)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(inplace=True),      # 64->32
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(inplace=True),     # 32->16
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(inplace=True),    # 16->8
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(inplace=True),   # 8->4
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, feat_dim), nn.ReLU(inplace=True),
        )
        self.concept_heads = nn.ModuleDict(
            {n: nn.Linear(feat_dim, CONCEPT_DIMS[n]) for n in CONCEPT_ORDER})
        self.label_head = nn.Sequential(
            nn.Linear(self.label_in_dim, label_hidden), nn.ReLU(inplace=True),
            nn.Linear(label_hidden, T.N_CLASSES))

    def encode(self, x):
        return self.encoder(x)

    def concept_logits(self, x):
        f = self.encoder(x)
        return {n: self.concept_heads[n](f) for n in CONCEPT_ORDER}

    def concept_probs_concat(self, logits: dict):
        return torch.cat([torch.softmax(logits[n], dim=1) for n in CONCEPT_ORDER], dim=1)

    def label_concept_vec(self, logits: dict):
        """Softmax probs of ONLY the task-relevant concepts, in label_concepts order."""
        return torch.cat([torch.softmax(logits[n], dim=1) for n in self.label_concepts], dim=1)

    def label_from_concept_vec(self, vec):
        return self.label_head(vec)

    def forward(self, x):
        logits = self.concept_logits(x)
        vec = self.label_concept_vec(logits)
        return logits, self.label_head(vec)


def concepts_to_onehot(concepts: dict, device, order=None):
    """{factor: (N,) int idx} -> (N, sum dims) one-hot over `order`.

    `order` defaults to the full CONCEPT_ORDER; pass model.label_concepts to
    build the restricted vector the (task-relevant) label head expects.
    """
    order = list(CONCEPT_ORDER) if order is None else list(order)
    parts = []
    N = len(next(iter(concepts.values())))
    for n in order:
        oh = torch.zeros(N, CONCEPT_DIMS[n], device=device)
        idx = torch.as_tensor(np.asarray(concepts[n]), dtype=torch.long, device=device)
        oh[torch.arange(N, device=device), idx] = 1.0
        parts.append(oh)
    return torch.cat(parts, dim=1)


class CBMHandle:
    """Inference wrapper implementing the Verifier model contract."""
    def __init__(self, model: SequentialCBM, device="cuda"):
        self.model = model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def predict_labels(self, x):
        x = x.to(self.device)
        _, label_logits = self.model(x)
        return label_logits.argmax(1).cpu().numpy()

    @torch.no_grad()
    def predict_concepts(self, x):
        x = x.to(self.device)
        logits = self.model.concept_logits(x)
        return {n: logits[n].argmax(1).cpu().numpy() for n in CONCEPT_ORDER}

    @torch.no_grad()
    def predict_labels_from_concepts(self, concepts: dict):
        # Only the task-relevant concepts reach the label head; nuisance
        # concepts in the passed dict are (correctly) ignored.
        vec = concepts_to_onehot(concepts, self.device, order=self.model.label_concepts)
        return self.model.label_from_concept_vec(vec).argmax(1).cpu().numpy()

    def save(self, path):
        torch.save({"state_dict": self.model.state_dict(),
                    "feat_dim": self.model.feat_dim,
                    "label_input": self.model.label_input,
                    "label_concepts": self.model.label_concepts,
                    "arch": "SequentialCBM"}, path)

    @staticmethod
    def load(path, device="cuda"):
        ck = torch.load(path, map_location=device, weights_only=False)
        # Back-compat: pre-round1 checkpoints fed ALL concepts to the label head.
        label_concepts = ck.get("label_concepts", list(CONCEPT_ORDER))
        m = SequentialCBM(feat_dim=ck["feat_dim"], label_input=ck["label_input"],
                          label_concepts=label_concepts)
        m.load_state_dict(ck["state_dict"])
        return CBMHandle(m, device=device)


if __name__ == "__main__":
    m = SequentialCBM()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"SequentialCBM params: {n_params/1e6:.2f}M  concept_total={CONCEPT_TOTAL}")
    x = torch.randn(2, 3, 64, 64)
    logits, lab = m(x)
    print("concept logit shapes:", {k: tuple(v.shape) for k, v in logits.items()})
    print("label logits:", tuple(lab.shape))
