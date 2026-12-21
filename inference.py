
import os
from pathlib import Path

import io
from PIL import Image
import torchvision.transforms as T

import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
import numpy as np
from PIL import ImageDraw

import base64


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


def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes))
    image = image.convert("RGB")

    transform = T.ToTensor()
    image_tensor = transform(image)

    return image, image_tensor


def run_inference(model, image_tensor, device):
    """
    Run Mask R-CNN inference on a single image.
    """

    # Move image tensor to the selected device
    image_tensor = image_tensor.to(device)

    # Disable gradient computation during inference
    with torch.inference_mode():
        predictions = model([image_tensor])

    # Mask R-CNN returns a list of dictionaries
    return predictions[0]


def filter_predictions(prediction, threshold=0.1):
    """
    Keep only predictions whose confidence score
    meets the specified threshold.
    """

    scores = prediction["scores"]

    # Boolean mask identifying valid detections
    keep = scores >= threshold

    # Filter every prediction field consistently
    filtered = {
        "boxes": prediction["boxes"][keep],
        "labels": prediction["labels"][keep],
        "scores": prediction["scores"][keep],
        "masks": prediction["masks"][keep]
    }

    return filtered


def format_predictions(filtered):
    """
    Convert filtered predictions into
    JSON-serializable Python data.
    """

    results = []

    boxes = filtered["boxes"].cpu().tolist()
    labels = filtered["labels"].cpu().tolist()
    scores = filtered["scores"].cpu().tolist()

    # Convert probability masks into binary masks
    masks = (filtered["masks"] >= 0.5).squeeze(1)
    masks = masks.cpu().to(torch.uint8).tolist()

    for box, label, score, mask in zip(
        boxes, labels, scores, masks
    ):

        detection = {
            "label": CLASS_NAMES[label - 1],
            "confidence": round(score, 4),
            "box": {
                "x1": round(box[0], 2),
                "y1": round(box[1], 2),
                "x2": round(box[2], 2),
                "y2": round(box[3], 2)
            },
            "mask": mask
        }

        results.append(detection)

    return results

def draw_predictions(image, predictions):
    # Convert the original image to RGBA so we can add transparency.
    annotated = image.convert("RGBA")

    # Transparent layer for the predicted masks.
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))

    draw = ImageDraw.Draw(annotated)

    # Different colours for different defect classes.
    colors = [
        (255, 60, 60),    # Crack
        (60, 180, 75),    # Vegetation
        (60, 120, 255),   # Spalling
        (255, 180, 50),   # Discolouration
        (180, 80, 220),   # Seepage
        (255, 100, 180)   # Unfilled joint
    ]

    detections = []

    for i in range(len(predictions["scores"])):

        label = predictions["labels"][i].item()
        score = predictions["scores"][i].item()
        box = predictions["boxes"][i].detach().cpu().tolist()

        defect_type = CLASS_NAMES[label - 1]
        color = colors[label - 1]

        # Store the detection details.
        detections.append({
            "defect_type": defect_type,
            "confidence": round(score, 4)
        })

        # Extract the predicted mask.
        mask = predictions["masks"][i, 0].detach().cpu().numpy()
        mask = (mask >= 0.5).astype(np.uint8) * 255

        mask_image = Image.fromarray(mask)

        # Resize if the mask dimensions differ from the original image.
        if mask_image.size != image.size:
            mask_image = mask_image.resize(
                image.size,
                Image.Resampling.NEAREST
            )

        # Apply a translucent colour to the mask.
        alpha = mask_image.point(lambda p: int(p * 0.35))

        color_layer = Image.new(
            "RGBA",
            image.size,
            color + (0,)
        )

        color_layer.putalpha(alpha)
        overlay = Image.alpha_composite(overlay, color_layer)

        # Draw the bounding box.
        x1, y1, x2, y2 = box

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=3
        )

        # Draw the defect name and confidence.
        text = f"{defect_type}: {score:.2f}"

        text_bbox = draw.textbbox((x1, y1), text)
        draw.rectangle(text_bbox, fill=color)
        draw.text((x1, y1), text, fill="white")

    # Combine the original image, masks and annotations.
    annotated = Image.alpha_composite(annotated, overlay)

    return annotated.convert("RGB"), detections

def encode_image(image):
    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    image_bytes = buffer.getvalue()

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")

    return encoded_image