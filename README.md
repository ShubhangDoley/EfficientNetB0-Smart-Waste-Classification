# 🗑️ Waste Classification System (Computer Vision)

![Waste Classification](https://img.shields.io/badge/Computer%20Vision-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch)
![EfficientNet](https://img.shields.io/badge/Model-EfficientNet--B0-blue?style=for-the-badge)
![Classification](https://img.shields.io/badge/Task-Dry%20vs%20Wet-green?style=for-the-badge)

A robust, real-time waste classification system powered by modern **Computer Vision** and the **EfficientNet-B0** architecture. This project enables the automated sorting of waste into **Dry** and **Wet** categories, facilitating better waste management and recycling processes.

---

## 🚀 Features

- **EfficientNet-B0 Architecture**: Utilizes the state-of-the-art EfficientNet-B0 model for high-accuracy image classification with minimal computational overhead.
- **Real-time Detection**: Support for live video streams (Webcam/IP Camera) using OpenCV.
- **Dry/Wet Classification**: Specifically tuned to distinguish between recyclable dry waste and organic wet waste.
- **Comprehensive Metrics**: Built-in evaluation scripts with Accuracy, Confusion Matrix, and Classification Reports.
- **IP Webcam Integration**: Seamlessly connect your mobile device as a camera source for real-time inference.

---

## 🛠️ Technology Stack

- **Framework**: [PyTorch](https://pytorch.org/)
- **Model**: EfficientNet-B0 (Transfer Learning)
- **Image Processing**: OpenCV & PIL (Pillow)
- **Data Augmentation**: Torchvision Transforms
- **Metrics**: Scikit-learn
- **Language**: Python 3.x

---

## 📂 Project Structure

```bash
.
├── dataset/                # Training, Validation, and Test data
├── predict.py              # Script for single image inference
├── requirements.txt         # Project dependencies
├── test.py                 # Evaluation script for test dataset
├── train.py                # Model training logic
├── waste_classifier.pth    # Trained model weights
└── webcam_predict.py       # Real-time inference via webcam/IP camera
```

---

## 📥 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Kamlesh-Creates/Waste-Classification-System-CEP.git
   cd Waste-Classification-System-CEP
   ```

2. **Set up a virtual environment (Optional but Recommended)**:
   ```bash
   python -m venv waste_env
   source waste_env/bin/activate  # On Windows: waste_env\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Usage

### 1. Training the Model
If you wish to retrain the model on your own data:
```bash
python train.py
```

### 2. Single Image Prediction
Analyze a specific image file:
```bash
python predict.py path/to/your/image.jpg
```

### 3. Real-time Webcam Prediction
Start the live classifier using your computer's webcam or an IP camera feed:
```bash
python webcam_predict.py
```
*Note: If using an IP Webcam app, provide the URL when prompted (e.g., `http://192.168.1.5:8080/video`).*

---

## 🧠 Model Architecture: EfficientNet-B0

This system leverages **EfficientNet-B0**, which uses a unique compound scaling method that uniformly scales all dimensions of depth/width/resolution. This results in a model that is both significantly smaller and faster than traditional models like ResNet, while achieving superior accuracy on image recognition tasks.

We employ **Transfer Learning**, starting with ImageNet weights and fine-tuning the final classifier layer for our specific `Dry` and `Wet` waste classes.

---

## 📊 Results & Performance

The model is evaluated using:
- **Accuracy Score**: Overall classification correctness.
- **Confusion Matrix**: Visualizing true vs. predicted labels.
- **Classification Report**: Precision, Recall, and F1-score for each class.

---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request if you have ideas for improvements.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
