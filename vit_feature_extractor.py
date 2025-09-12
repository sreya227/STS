# vit_feature_extractor.py
"""
Robust ViT feature extractor compatibility layer.

- Exposes class ViTFeatureExtractor(...) which returns embeddings of shape (B, D).
- Handles torchvision API differences (heads vs head).
- Optionally L2-normalizes embeddings inside forward (default False).
- Use as: from vit_feature_extractor import ViTFeatureExtractor
"""

import torch
import torch.nn as nn
from torchvision.models import vit_b_16

# Try to import modern weights enum; fall back if not available
try:
    from torchvision.models import ViT_B_16_Weights
    USE_WEIGHTS_ENUM = True
except Exception:
    ViT_B_16_Weights = None
    USE_WEIGHTS_ENUM = False


class ViTFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True, normalize_embeddings=False, device=None):
        """
        Args:
            pretrained (bool): if True, load ImageNet pretrained weights (uses modern API if available)
            normalize_embeddings (bool): if True, L2-normalize embeddings inside forward()
            device (torch.device or None): device to move model to; default: cuda if available
        """
        super().__init__()

        # load model with appropriate API
        if pretrained and USE_WEIGHTS_ENUM:
            weights = ViT_B_16_Weights.DEFAULT
            self.vit = vit_b_16(weights=weights)
        else:
            # older torchvision: pretrained arg (may warn) or no weights
            try:
                self.vit = vit_b_16(pretrained=pretrained)
            except TypeError:
                # fallback: call without pretrained (best effort)
                self.vit = vit_b_16()

        # Remove classification head
        # torchvision variations: model.heads or model.head
        if hasattr(self.vit, "heads"):
            self.vit.heads = nn.Identity()
        elif hasattr(self.vit, "head"):
            self.vit.head = nn.Identity()
        else:
            # unknown layout; try to find and set last child to Identity (best effort)
            children = list(self.vit.named_children())
            if children:
                # replace last module with identity
                name, module = children[-1]
                setattr(self.vit, name, nn.Identity())

        # feature dim (ViT-B/16 standard)
        self.feature_dim = getattr(self.vit, "hidden_dim", 768)

        self.normalize_embeddings = normalize_embeddings
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.to(self.device)

    def forward(self, x):
        """
        x: tensor (B, 3, H, W) normalized for ImageNet
        returns: embeddings (B, feature_dim)
        """
        feats = self.vit(x)  # should be (B, D)
        if self.normalize_embeddings:
            feats = torch.nn.functional.normalize(feats, p=2, dim=1)
        return feats

    def extract_numpy(self, x):
        """Helper: run input tensor on device and return numpy embeddings (CPU)."""
        self.eval()
        with torch.no_grad():
            x = x.to(self.device)
            feats = self.forward(x)
            return feats.cpu().numpy()


# Quick sanity test (only runs if executed directly)
if __name__ == "__main__":
    print("Testing ViTFeatureExtractor")
    m = ViTFeatureExtractor(pretrained=True, normalize_embeddings=False)
    # dummy input
    dummy = torch.randn(2, 3, 224, 224)
    out = m(dummy)
    print("Output shape:", out.shape, "dtype:", out.dtype)
    # expected: (2, 768)
