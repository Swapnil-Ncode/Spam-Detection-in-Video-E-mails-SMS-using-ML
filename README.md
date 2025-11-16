# Spam Detection in Video Emails, SMS using Machine Learning

A machine learning project that detects spam and fraud in communications across multiple mediums including emails, SMS, and video calls using trained models and natural language processing.

## Overview

This project implements spam/fraud detection using Support Vector Machine (SVM) classification with text preprocessing, feature engineering, and hybrid scoring combining machine learning predictions with keyword-based heuristics. It supports both text-based classification and real-time speech recognition for audio input.

## Project Structure

```
Major_Project/
├── newapp.py                  # Main application for spam classification with speech recognition
├── spam_classifier.tflite     # TensorFlow Lite model for spam classification
├── spamcall.csv              # Dataset containing labeled spam/normal messages
├── word_index.json           # Word vocabulary index mapping
├── svm_model.pkl             # Trained SVM classifier model
├── SVC_cv.pkl                # Count Vectorizer for text preprocessing
├── tokenizer.pkl             # Tokenizer for sequence processing
├── Untitled.ipynb            # Main training notebook with model development and evaluation
├── Untitled2.ipynb           # Secondary notebook for data analysis and model comparison
└── README.md                 # This file
```

## Features

### 1. **Data**
- **Dataset**: `spamcall.csv` containing 5,929 labeled messages
- **Classes**: 
  - `fraud` - Spam/fraud messages
  - `normal` - Legitimate messages
- **Features**:
  - Text content
  - Numerical features (digit count, capital letters, exclamations, message length)
  - Keyword matching with weighted spam indicators

### 2. **Models**
- **SVM Classifier** (`svm_model.pkl`): Support Vector Machine trained on preprocessed text
- **TensorFlow Lite Model** (`spam_classifier.tflite`): Lightweight neural network model for mobile deployment
- **Vectorizer** (`SVC_cv.pkl`): Count Vectorizer for converting text to numerical features

### 3. **Text Processing**
- NLTK-based preprocessing including:
  - Tokenization
  - Stopword removal
  - Lemmatization
  - Lowercasing
  - Alphanumeric filtering

### 4. **Hybrid Classification**
- **Component 1 (70%)**: ML Model Probability - SVM prediction confidence
- **Component 2 (30%)**: Keyword Heuristics - Weighted spam keyword detection
- **Weighted Scoring**: Combines both components for robust classification

### 5. **Spam Keyword Weights**
Key indicators monitored:
- Banking terms: `account`, `bank`, `transfer` (weight: 4-5)
- Urgency indicators: `urgent`, `limited` (weight: 2)
- Prize/reward terms: `congratulations`, `won`, `lottery`, `prize` (weight: 2-4)
- Suspicious actions: `click`, `claim`, `verify` (weight: 3-4)
- Financial terms: `cash`, `money`, `offer` (weight: 2-3)
- OTP indicators: `otp` (weight: 5)

### 6. **Real-Time Speech Recognition**
- Google Speech Recognition API integration
- Microphone input with ambient noise adjustment
- Real-time classification of spoken messages

## Dependencies

```python
import joblib          # Model persistence
import nltk            # Natural language toolkit
import speech_recognition as sr  # Audio processing
import re              # Regular expressions
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
```

### Installation

```bash
pip install joblib nltk SpeechRecognition
```

### NLTK Data Downloads
The application automatically downloads required NLTK data:
- `punkt` - Tokenization models
- `stopwords` - English stopword lists
- `wordnet` - Word lemmatization resource

## Usage

### Basic Text Classification

```python
from newapp import predict_text

# Classify a message
result = predict_text("Congratulations! You've won a free prize. Click here to claim.")
print(result)  # Output: "Fraud/Spam" or "Normal"
```

### Real-Time Speech Recognition

```bash
python newapp.py
```

Steps:
1. Listens to microphone input for up to 10 seconds
2. Recognizes speech using Google Speech Recognition API
3. Preprocesses recognized text
4. Applies hybrid classification model
5. Outputs prediction result

## Model Architecture

### Preprocessing Pipeline
```
Raw Text
    ↓
Lowercase conversion
    ↓
Tokenization
    ↓
Stopword removal & Lemmatization
    ↓
Feature extraction (digits, capitals, length)
    ↓
Count Vectorization
    ↓
SVM Classification
```

### Classification Logic
```
Input Text → Preprocess → Extract Features
                             ↓
                    ┌─────────┴─────────┐
                    ↓                   ↓
            ML Model Score       Keyword Score
            (probability)       (weighted sum)
                    ↓                   ↓
                    └─────────┬─────────┘
                              ↓
                    Final Score = (ML × 0.7) + (Keywords/20 × 0.3)
                              ↓
                    Final Score > 0.5? → SPAM
                    OR Keywords > 10? → SPAM
                    ELSE → NORMAL
```

## Notebooks

### Untitled.ipynb (Main Training)
- Data loading and exploration
- Text preprocessing and tokenization
- Feature engineering
- Model training and evaluation
- Visualization of results
- Confusion matrix and performance metrics

### Untitled2.ipynb (Data Analysis)
- Statistical analysis of datasets
- Visualization of spam vs. normal distribution
- Model comparison and evaluation
- Performance metrics analysis

## Performance Metrics

The models evaluate performance using:
- **Accuracy**: Overall correct predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Breakdown of classification results

## Key Thresholds

- **Classification threshold**: 0.5 (final score)
- **Keyword score threshold**: 10 (cumulative weights)
- **Microphone timeout**: 10 seconds of silence
- **Speech phrase limit**: 15 seconds maximum per phrase

## Error Handling

The application handles:
- `WaitTimeoutError`: No speech detected within timeout
- `UnknownValueError`: Audio not recognized by API
- `RequestError`: API connection or authentication issues
- File not found errors for missing model files
- Unexpected runtime errors with detailed logging

## Files Description

| File | Purpose |
|------|---------|
| `newapp.py` | Main application with preprocessing, classification, and speech recognition |
| `spam_classifier.tflite` | Lightweight TensorFlow model for edge deployment |
| `spamcall.csv` | Training dataset with 5,929 labeled messages |
| `svm_model.pkl` | Trained SVM classifier (primary model) |
| `SVC_cv.pkl` | Text vectorizer for feature extraction |
| `word_index.json` | Vocabulary mapping (6,323 words) |
| `tokenizer.pkl` | Sequence tokenizer for neural network models |
| `Untitled.ipynb` | Complete model development pipeline |
| `Untitled2.ipynb` | Data analysis and visualization |

## Requirements

- Python 3.7+
- NumPy
- Scikit-learn
- NLTK
- SpeechRecognition
- TensorFlow (optional, for TFLite models)
- joblib
- pandas (for notebook analysis)

## Example Output

```
🎤 Speak something (listening)...
🔁 Recognizing speech...
📝 You said: "you have won a lottery prize click here to claim"
📊 Prediction: Fraud/Spam
```

## Future Enhancements

1. **Multi-language Support**: Extend to handle non-English spam detection
2. **Ensemble Methods**: Combine multiple models for improved accuracy
3. **Real-time Learning**: Update models with new spam patterns
4. **Video Content Analysis**: Implement spam detection in video emails
5. **Mobile App**: Deploy TFLite model to mobile platforms
6. **API Server**: Create REST API for remote classification
7. **Custom Thresholds**: Allow user-defined classification thresholds

## License

This project is part of a spam detection initiative. All rights reserved.

## Authors

Developed as a major project for spam detection across multiple communication mediums.

## Disclaimer

This project is for educational and research purposes. Always verify important information through official channels. The model's predictions should be reviewed by humans for critical decisions.
