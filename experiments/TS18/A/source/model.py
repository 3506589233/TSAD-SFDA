#!/usr/bin/env python3
"""TS17 model: exact TS1 TCN source, last-step L2 readout, one linear head."""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from protocol import load_config, load_pure_state_dict_file
from tcn_no_norm import TemporalConvNet


class TS1TemporalClassifier(nn.Module):
    def __init__(self, num_inputs, num_classes, channels, kernel_size, dilation_factor,
                 stride, dropout):
        super().__init__()
        self.encoder = TemporalConvNet(
            num_inputs=num_inputs,
            num_channels=list(channels),
            kernel_size=kernel_size,
            stride=stride,
            dilation_factor=dilation_factor,
            dropout=dropout,
        )
        self.classifier = nn.Linear(int(channels[-1]), int(num_classes), bias=True)

    def encode(self, sequence):
        features = self.encoder(sequence.transpose(1, 2))[:, :, -1]
        return F.normalize(features, p=2, dim=1)

    def forward(self, sequence):
        return self.classifier(self.encode(sequence))


def build_model(num_inputs, num_classes, *, channels=None, kernel_size=None,
                dilation_factor=None, stride=None, dropout=None, config=None):
    cfg = (config or load_config())["model"]
    return TS1TemporalClassifier(
        num_inputs=int(num_inputs),
        num_classes=int(num_classes),
        channels=cfg["tcn_channels"] if channels is None else channels,
        kernel_size=cfg["kernel_size"] if kernel_size is None else kernel_size,
        dilation_factor=cfg["dilation_factor"] if dilation_factor is None else dilation_factor,
        stride=cfg["stride"] if stride is None else stride,
        dropout=cfg["dropout"] if dropout is None else dropout,
    )


def load_model_checkpoint(path, num_inputs, num_classes, map_location="cpu"):
    """Load a pure state_dict checkpoint (no metadata wrapper)."""
    state = load_pure_state_dict_file(path)
    if "classifier.weight" not in state:
        raise ValueError("classifier.weight missing from checkpoint")
    if tuple(state["classifier.weight"].shape) != (int(num_classes), int(load_config()["model"]["tcn_channels"][-1])):
        raise ValueError("classifier shape mismatch in checkpoint")
    model = build_model(num_inputs, num_classes)
    model.load_state_dict(state, strict=True)
    return model, state
