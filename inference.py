
import os
from pathlib import Path

import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn


NUM_CLASSES = 7

CLASS_NAMES = [
    "crack",
    "vegetation",
    "spalling",
    "discolouration",
    "seepage",
    "unfilled joint"
]


def load_model():
    # Select the available device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Locate the trained checkpoint
    checkpoint_path = Path(
        os.getenv(
            "MODEL_PATH",
            Path(__file__).resolve().parent /"models"/ "test.pth"
        )
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    # Recreate the architecture
    model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=NUM_CLASSES
    )

    # Load trained weights
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    return model, device
