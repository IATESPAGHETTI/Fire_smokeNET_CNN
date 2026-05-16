"""
model.py
--------
FireSmokeNet — custom 4-block CNN trained entirely from scratch.
No pretrained weights, no transfer learning.

Architecture:
    Input (3×128×128)
    → Conv Block 1 (32 filters)  → 64×64
    → Conv Block 2 (64 filters)  → 32×32
    → Conv Block 3 (128 filters) → 16×16
    → Conv Block 4 (256 filters) → 8×8
    → Global Average Pooling     → 256
    → FC Head                    → 3 classes
"""

import torch
import torch.nn as nn


class FireSmokeNet(nn.Module):
    """
    Custom CNN for fire/smoke/neither classification.
    Built from scratch with Kaiming weight initialisation.
    """

    def __init__(self, num_classes: int = 3, dropout_conv: float = 0.25, dropout_fc: float = 0.5):
        super().__init__()

        # ── Convolutional backbone ────────────────────────────────────────────
        self.conv1 = self._conv_block(3,   32,  dropout_conv)   # 128→64
        self.conv2 = self._conv_block(32,  64,  dropout_conv)   # 64→32
        self.conv3 = self._conv_block(64,  128, dropout_conv)   # 32→16
        self.conv4 = self._conv_block(128, 256, dropout_conv)   # 16→8

        # ── Global Average Pooling ────────────────────────────────────────────
        # Collapses 8×8×256 → 1×1×256 → 256, far fewer params than Flatten
        self.gap = nn.AdaptiveAvgPool2d(1)

        # ── Fully connected head ──────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout_fc),
            nn.Linear(512, num_classes),
        )

        # Apply Kaiming initialisation
        self._init_weights()

    # ── Conv block helper ─────────────────────────────────────────────────────
    @staticmethod
    def _conv_block(in_ch: int, out_ch: int, dropout: float) -> nn.Sequential:
        """
        Two conv layers with BN + ReLU, then MaxPool and Dropout.
        Spatial size is halved by MaxPool(2×2).
        """
        return nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),

            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout),   # spatial dropout — drops entire feature maps
        )

    # ── Weight initialisation ─────────────────────────────────────────────────
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    # ── Forward pass ──────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)   # → B×32×64×64
        x = self.conv2(x)   # → B×64×32×32
        x = self.conv3(x)   # → B×128×16×16
        x = self.conv4(x)   # → B×256×8×8
        x = self.gap(x)     # → B×256×1×1
        x = x.flatten(1)    # → B×256
        x = self.classifier(x)  # → B×3
        return x            # raw logits — CrossEntropyLoss handles softmax

    # ── Utility ───────────────────────────────────────────────────────────────
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(num_classes: int = 3, device: torch.device = None) -> FireSmokeNet:
    """Convenience factory used by main.py and train.py."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FireSmokeNet(num_classes=num_classes).to(device)
    print(f"\n  FireSmokeNet built — {model.count_parameters():,} trainable parameters")
    print(f"  Running on: {device}\n")
    return model


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_model(device=device)
    dummy  = torch.randn(4, 3, 128, 128).to(device)
    out    = model(dummy)
    print(f"  Input shape  : {tuple(dummy.shape)}")
    print(f"  Output shape : {tuple(out.shape)}")
    assert out.shape == (4, 3), "Output shape mismatch!"
    print("  Smoke-test passed.")