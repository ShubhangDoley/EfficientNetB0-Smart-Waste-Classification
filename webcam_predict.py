import os
import sys

# Windows-specific fix for OpenMP (often needed for PyTorch)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np

# Configuration (must match predict.py)
MODEL_PATH = "waste_classifier.pth"
CLASSES = ['Dry', 'Wet']  # 0: Dry, 1: Wet

def load_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load EfficientNet-B0
    model = models.efficientnet_b0(pretrained=False)
    
    # Modify final layer for 2 classes
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    
    # Load weights
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"Model loaded from {model_path}")
        except Exception as e:
            print(f"Error loading model weights: {e}")
            exit(1)
    else:
        print(f"Error: Model file '{model_path}' not found.")
        exit(1)

    model = model.to(device)
    model.eval()
    return model, device

def predict_frame(model, device, frame):
    # Resize and normalize as done in training/prediction
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Add if used in training
    ])

    # Convert BGR (OpenCV) to RGB (PIL)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    
    # Transform
    input_tensor = transform(pil_image).unsqueeze(0)  # Add batch dimension
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
        class_idx = predicted.item()
        class_name = CLASSES[class_idx]
        confidence_score = confidence.item() * 100

        return class_name, confidence_score

def run_webcam(ip_address_url):
    model, device = load_model(MODEL_PATH)
    
    print(f"Connecting to IP Webcam at: {ip_address_url}")
    # OpenCV uses the URL to connect to IP camera streams
    cap = cv2.VideoCapture(ip_address_url)
    
    if not cap.isOpened():
        print("Error: Could not open video stream. Please check the URL and ensure the IP Webcam app is running.")
        return

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        # Run prediction
        class_name, confidence = predict_frame(model, device, frame)
        
        # Display prediction on frame
        # Green for Dry, Red for Wet (assuming Dry is 'good' or neutral, Wet is 'bad' or handled differently - adjust as needed)
        # Or just distinct colors: Dry=Green, Wet=Blue
        color = (0, 255, 0) if class_name == 'Dry' else (255, 0, 0) 
        
        label = f"{class_name}: {confidence:.2f}%"
        
        # Draw background rectangle for text readability
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (10, 10), (10 + w, 10 + h + 20), (0, 0, 0), -1)
        
        cv2.putText(frame, label, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Resize frame for display if it's too large (optional)
        # display_frame = cv2.resize(frame, (800, 600)) 
        cv2.imshow('Waste Classifier - IP Webcam', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("--- IP Webcam Waste Classifier ---")
    print("Ensure your phone and computer are on the same Wi-Fi network.")
    
    if len(sys.argv) > 1:
        url = sys.argv[1]
    else:
        print("Enter the URL shown in the IP Webcam app (e.g., http://192.168.1.5:8080/video)")
        url = input("Enter IP Webcam URL: ").strip()
    
    if not url:
        print("Error: URL cannot be empty.")
        sys.exit(1)
    else:
        # Check if http/https is missing
        if not url.startswith("http"):
            url = "http://" + url
        
        # Append /video if not present (heuristic for common apps)
        if "video" not in url and ":8080" in url:
             if len(sys.argv) <= 1: # Only ask interactively if not provided via CLI
                 print("Tip: If you are using the standard 'IP Webcam' Android app, the URL usually ends with /video")
                 use_suffix = input("Append '/video' to URL? (y/n): ").strip().lower()
                 if use_suffix == 'y':
                     url = url.rstrip('/') + "/video"
             else:
                 # Assume user knows what they are doing or default behavior
                 pass

        run_webcam(url)
