" PnemoAI_Chest_Xray_Detection "" PnemoAI_Chest_Xray_Detection " is a deep learning project designed to detect pneumonia from chest X-ray images using state-of-the-art neural network models.
PneumoAI – Chest X-ray Pneumonia Detection

An AI-powered chest X-ray classification system that uses deep learning to identify images as NORMAL or PNEUMONIA.

Project Overview

PneumoAI is a deep learning-based web application developed to analyse chest X-ray images and assist in pneumonia image classification. It integrates three CNN architectures and an ensemble approach to combine their predictions.

Key Features

- Chest X-ray image upload and classification.
- Individual predictions using three deep learning models.
- Ensemble prediction and majority voting.
- Grad-CAM heatmap visualization for model interpretability.
- Model performance comparison and evaluation.
- Interactive dashboard for displaying results.
- SQLite-based prediction history.
- CSV export of prediction records.

Technologies Used

Category| Technologies
Programming Language| Python
Deep Learning| TensorFlow, Keras
Models| ResNet50, DenseNet121, EfficientNetB0
Image Processing| Pillow, NumPy
Data Visualization| Matplotlib, Seaborn
Model Evaluation| Scikit-learn
Backend| Flask
Frontend| HTML, CSS, JavaScript
Database| SQLite
Development Tool| Visual Studio Code

Model Performance

Model| Accuracy| Precision| Recall| F1-score
ResNet50| 78.69%| 86.20%| 78.46%| 82.15%
DenseNet121| 88.94%| 90.43%| 92.05%| 91.23%
EfficientNetB0| 88.14%| 87.80%| 94.10%| 90.84%
Ensemble| 89.42%| 90.10%| 93.33%| 91.69%

Performance values are based on the project's recorded evaluation results.

Project Structure

PneumoAI/
│
├── dataset/
├── models/
├── results/
├── static/
├── templates/
├── app.py
├── evaluate_resnet.py
├── evaluate_densenet.py
├── evaluate_efficientnet.py
├── evaluate_ensemble.py
└── requirements.txt

How It Works

1. Upload a chest X-ray image through the web application.
2. The image is processed and passed to the trained deep learning models.
3. ResNet50, DenseNet121 and EfficientNetB0 generate individual predictions.
4. Ensemble learning and majority voting combine the model outputs.
5. The application displays the prediction and supporting visual information.
6. Prediction records are stored in SQLite and can be exported as CSV.

Future Enhancements

- Improve model generalization using diverse datasets.
- Optimize inference speed.
- Enhance model explainability.
- Evaluate the application on independent clinical datasets.

Disclaimer

PneumoAI is an academic research prototype developed for educational purposes. It is not a medically validated diagnostic tool and should not replace professional medical evaluation.

---

Developed as an Artificial Intelligence and Machine Learning project.
