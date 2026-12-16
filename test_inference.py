from inference import load_model

model, device = load_model()

print("Model loaded successfully!")
print("Device:", device)
print("Architecture:", type(model).__name__)