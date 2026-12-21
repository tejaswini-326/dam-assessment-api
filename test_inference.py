from inference import (
    load_model,
    preprocess_image,
    run_inference,
    filter_predictions,
    draw_predictions,
    encode_image
)

# Read test image
with open("44.jpg", "rb") as f:
    image_bytes = f.read()

# Preprocess image
image, image_tensor = preprocess_image(image_bytes)

print("Shape:", image_tensor.shape)
print("Data type:", image_tensor.dtype)
print("Minimum:", image_tensor.min().item())
print("Maximum:", image_tensor.max().item())

# Load model
model, device = load_model()

print("Model loaded successfully!")
print("Device:", device)
print("Architecture:", type(model).__name__)

# Run inference
prediction = run_inference(model, image_tensor, device)

# Filter predictions
filtered = filter_predictions(prediction)

# Draw predictions
annotated_image, detections = draw_predictions(image, filtered)

# Print results
print("Detections before filtering:", len(prediction["scores"]))
print("Detections after filtering:", len(filtered["scores"]))
print("Detection details:", detections)

# Save annotated image
annotated_image.save("annotated_output.png")

print("Annotated image saved!")

encoded_image = encode_image(annotated_image)

print("Encoded image length:", len(encoded_image))
print("Base64 preview:", encoded_image[:100])