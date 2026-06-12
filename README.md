# 🎵 Music Genre Classification using CNN

## 📌 Overview

This project is a deep learning-based Music Genre Classification system that predicts the genre of a music track from an uploaded audio file.

The model is trained on the GTZAN Music Genre Dataset using Mel Spectrograms and a Convolutional Neural Network (CNN). A Streamlit web application is provided for real-time genre prediction from MP3 and WAV files.

---

## 🚀 Features

- Music genre prediction using Deep Learning
- Mel Spectrogram based feature extraction
- CNN architecture built with TensorFlow/Keras
- Streamlit web application
- Supports MP3 and WAV files
- Real-time prediction results

---

## 🎯 Genres Supported

- Blues
- Classical
- Country
- Disco
- Hip-Hop
- Jazz
- Metal
- Pop
- Reggae
- Rock

---

## 📂 Dataset

The model was trained using the GTZAN Music Genre Dataset.

Dataset Statistics:

- 10 Music Genres
- 100 Audio Files per Genre
- 1000 Audio Files Total
- 30 Seconds per Audio File

---

## 🔄 Data Preprocessing Pipeline

1. Load audio files using Librosa.
2. Split each song into overlapping 4-second chunks.
3. Generate Mel Spectrograms for each chunk.
4. Resize spectrograms to 150 × 150.
5. Convert spectrograms into NumPy arrays.
6. Encode genre labels.
7. Train CNN model.

---

## 🧠 CNN Architecture

Input Shape:

```text
150 × 150 × 1
```

Architecture:

```text
Conv2D(32)
↓
Conv2D(32)
↓
MaxPooling
↓
Conv2D(64)
↓
Conv2D(64)
↓
MaxPooling
↓
Conv2D(128)
↓
Conv2D(128)
↓
MaxPooling
↓
Dropout(0.3)
↓
Conv2D(256)
↓
Conv2D(256)
↓
MaxPooling
↓
Conv2D(512)
↓
Conv2D(512)
↓
MaxPooling
↓
Flatten
↓
Dense(1200)
↓
Dense(10, Softmax)
```

---

## ⚙️ Training Configuration

| Parameter     | Value                    |
| ------------- | ------------------------ |
| Optimizer     | Adam                     |
| Learning Rate | 0.0001                   |
| Batch Size    | 32                       |
| Epochs        | 30                       |
| Loss Function | Categorical Crossentropy |

---

## 📊 Workflow

```text
Audio File
    ↓
Audio Chunking
    ↓
Mel Spectrogram
    ↓
Resize (150×150)
    ↓
CNN Model
    ↓
Genre Prediction
```

---

## 📁 Project Structure

```text
music-genre-classification-cnn/
│
├── app.py
├── Trained_model.h5
├── requirements.txt
├── README.md
└── Music_Genre_Classification.ipynb
```

---

## 🛠️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/music-genre-classification-cnn.git
```

Move into the project directory:

```bash
cd music-genre-classification-cnn
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Application

```bash
streamlit run app.py


---

## 📥 Trained Model

Trained model file link:

**Google Drive Link:**
https://drive.google.com/file/d/19hUsumCIuXkCI30i7AMgTDggPKKntVYk/view?usp=sharing


---

## 🧰 Technologies Used

* Python
* TensorFlow
* Keras
* Librosa
* NumPy
* Scikit-Learn
* Matplotlib
* Streamlit

---

## 🔮 Future Improvements

* Increase model accuracy
* Add confidence scores
* Support more genres
* Cloud deployment
* Transfer Learning based architectures

---

## 👨‍💻 Author

Developed as a Deep Learning project for Music Genre Classification using Mel Spectrograms and Convolutional Neural Networks (CNN).
```
