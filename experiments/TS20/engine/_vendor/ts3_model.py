#!/usr/bin/env python3
"""TS3 model: exact TS1 TCN encoder and linear classifier; state_dict-only loading."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=2, stride=1, dilation_factor=2, dropout=0.2):
        super().__init__()
        layers = []
        for i in range(len(num_channels)):
            dilation_size = dilation_factor ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=stride,
                                     dilation=dilation_size, padding=(kernel_size - 1) * dilation_size,
                                     dropout=dropout)]
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class TS1TemporalClassifier(nn.Module):
    def __init__(self, num_inputs, num_classes, channels, kernel_size, dilation_factor, stride, dropout):
        super().__init__()
        self.encoder = TemporalConvNet(num_inputs=num_inputs, num_channels=list(channels),
                                       kernel_size=kernel_size, stride=stride,
                                       dilation_factor=dilation_factor, dropout=dropout)
        self.classifier = nn.Linear(int(channels[-1]), int(num_classes), bias=True)

    def encode(self, sequence):
        features = self.encoder(sequence.transpose(1, 2))[:, :, -1]
        return F.normalize(features, p=2, dim=1)

    def forward(self, sequence):
        return self.classifier(self.encode(sequence))


def build_model(protocol):
    c = protocol["model"]["temporal_conv"]
    ncls = int(protocol["model"].get("num_classes", int(protocol["model"]["anomaly_class"]) + 1))
    return TS1TemporalClassifier(c["num_inputs"], ncls,
                                 c["num_channels"], c["kernel_size"], c["dilation_factor"],
                                 c["stride"], c["dropout"])


def load_s1_model(protocol, state_dict):
    model = build_model(protocol)
    model.load_state_dict(state_dict, strict=True)
    return model


def encoder_parameters(model):
    return [p for p in model.encoder.parameters() if p.requires_grad]


def set_eval_frozen(module):
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module
