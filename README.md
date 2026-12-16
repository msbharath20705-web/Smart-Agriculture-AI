🌱 Smart Agriculture AI – Leaf Disease Detection

An AI-powered plant leaf disease detection system using Deep Learning and Computer Vision.

Overview

Smart Agriculture AI is designed to identify plant leaf diseases from images using a Convolutional Neural Network (CNN).

The current version supports Tomato and Potato crops with six disease classification categories.

Supported Crops and Diseases

Crop| Classification
Tomato| Early Blight
Tomato| Late Blight
Tomato| Healthy
Potato| Early Blight
Potato| Late Blight
Potato| Healthy

Model Performance

- Model: Convolutional Neural Network (CNN)
- Input image size: 128 × 128 pixels
- Number of classes: 6
- Test dataset: 999 images
- Reported test accuracy: 93.39%

Performance may vary on real-world images. Test accuracy does not guarantee the same performance under all field conditions.

Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn
- Streamlit (if used in the application interface)

Project Structure

Smart-Agriculture-AI/
│
├── app/
│   ├── app.py
│   └── disease_info.py
│
├── models/
│   ├── best_leaf_model.keras
│   ├── leaf_disease_model.keras
│   └── class_names.json
│
├── prediction/
│   └── test_model.py
│
├── training/
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── prepare_dataset.py
│
├── class_counts.csv
├── requirements.txt
├── test_environment.py
└── .gitignore

Installation

1. Clone the repository:

git clone https://github.com/msbharath20705-web/Smart-Agriculture-AI.git

2. Open the project directory:

cd Smart-Agriculture-AI

3. Create a virtual environment:

python -m venv ai_env

4. Activate the environment on Windows:

ai_env\Scripts\activate

5. Install dependencies:

pip install -r requirements.txt

Running the Prediction Script

python prediction/test_model.py

Enter the image path when prompted to receive a disease prediction.

Current Development Status

- [x] Dataset preparation
- [x] CNN model training
- [x] Six-class disease classification
- [x] Model evaluation
- [x] Image prediction
- [x] GitHub repository setup
- [ ] Improve real-world prediction reliability
- [ ] Enhance the user interface
- [ ] Expand crop and disease coverage

Future Scope

- Support additional crops and diseases.
- Improve prediction reliability using transfer learning.
- Add more real-world field image testing.
- Develop a user-friendly agricultural assistance platform.
- Explore integration with IoT-based smart agriculture systems.

Disclaimer

This project is developed for educational and research purposes. AI predictions should be treated as decision-support information and not as a replacement for professional agricultural diagnosis.

Author

Smart Agriculture AI Project

GitHub: https://github.com/msbharath20705-web/Smart-Agriculture-AI
