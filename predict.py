import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import sys
import os

# =========================
# Configuration
# =========================
MODEL_PATH = "waste_classifier.pth"
CLASSES = ['Dry', 'Wet']  # 0: Dry, 1: Wet (Alphabetical order of folders)

def load_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load EfficientNet-B0
    model = models.efficientnet_b0(pretrained=False)
    
    # Modify final layer for 2 classes (must match training)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    
    # Load weights
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Model loaded from {model_path}")
    else:
        print(f"Error: Model file '{model_path}' not found.")
        sys.exit(1)

    model = model.to(device)
    model.eval()
    return model, device

def predict_image(model, device, image_path):
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        return

    # Transformations (must match validation/test transforms in train.py)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    try:
        image = Image.open(image_path).convert('RGB')
        image = transform(image).unsqueeze(0)  # Add batch dimension
        image = image.to(device)

        with torch.no_grad():
            outputs = model(image)
            _, predicted = torch.max(outputs, 1)
            class_idx = predicted.item()
            class_name = CLASSES[class_idx]
            
            # Optional: Get probabilities
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidence = probs[0][class_idx].item() * 100

            print(f"\nImage: {image_path}")
            print(f"Prediction: {class_name} ({confidence:.2f}%)")
            return class_name
            
    except Exception as e:
        print(f"Error processing image: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        # Optional: Ask for input if not provided
        image_path = input("Enter path to image file: ").strip()
        if not image_path:
            sys.exit(1)
    else:
        image_path = sys.argv[1]

    model, device = load_model(MODEL_PATH)
    predict_image(model, device, image_path)
