"""
Wrappers for vision and text encoders used in the pen→cup VLA task.

This module provides simple functions to construct and freeze popular
encoders such as CLIP, SigLIP or a timm vision transformer.  You can
easily swap backbones during experimentation.  All models should output
feature tensors of shape `(batch, channels, H', W')` for images and
`(batch, dim)` for text.

Student tasks:
  - You may choose to modify or extend these wrappers if you wish to
    experiment with different architectures.  However, for the main
    coursework you can treat them as black boxes.

Dependencies:
  - `timm` for vision backbones.
  - `transformers` for text models (optional).
"""

from typing import Tuple, Optional

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    timm = None

try:
    from transformers import CLIPProcessor, CLIPModel
except ImportError:
    CLIPProcessor = None
    CLIPModel = None


def build_vision_encoder(name: str = "vit_small") -> nn.Module:
    """Construct a vision encoder.

    Supported values:
      - 'vit_small': a small ViT backbone from timm
      - 'clip_vit': CLIP's ViT-B/32 visual encoder (frozen)

    Returns:
        torch.nn.Module that maps images to feature maps.
    """
    if name == "vit_small":
        assert timm is not None, "timm package is required for ViT backbones"
        model = timm.create_model("vit_small_patch16_224", pretrained=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model
    elif name == "clip_vit":
        assert CLIPModel is not None, "transformers package with CLIPModel is required"
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        # Wrap to return the visual feature tensor only
        class ClipVisionWrapper(nn.Module):
            def __init__(self, clip_model):
                super().__init__()
                self.clip = clip_model
            def forward(self, images):
                outputs = self.clip.get_image_features(pixel_values=images)
                return outputs  # shape (batch, dim)
        return ClipVisionWrapper(model)
    else:
        raise ValueError(f"Unsupported vision encoder: {name}")


def build_text_encoder(name: str = "clip_text") -> nn.Module:
    """Construct a text encoder.

    Supported values:
      - 'clip_text': CLIP's text encoder (frozen)
      - 'none': returns None (no language conditioning)
    """
    if name == "none":
        return None
    if name == "clip_text":
        assert CLIPModel is not None, "transformers package is required for CLIP"
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        class ClipTextWrapper(nn.Module):
            def __init__(self, clip_model):
                super().__init__()
                self.clip = clip_model
            def forward(self, text_inputs):
                # Expect list of strings; use processor inside your train loop
                raise NotImplementedError(
                    "You need to tokenize and process text outside the model."
                )
        return ClipTextWrapper(model)
    else:
        raise ValueError(f"Unsupported text encoder: {name}")
