# CNN Image Classification

## Project Overview
This project uses a Convolutional Neural Network (CNN) to classify images from the CIFAR-10 dataset using TensorFlow.

## Dataset
CIFAR-10 contains 60,000 color images belonging to 10 different classes.

## Technologies Used
- Python
- TensorFlow
- NumPy
- Matplotlib
- Scikit-learn
- Seaborn

## CNN Architecture
The model contains:
- Three Convolutional layers
- ReLU activation
- Max Pooling layers
- Fully Connected layers
- Dropout for regularization
- Softmax output layer

## Data Augmentation
- Random horizontal flipping
- Random rotation
- Random zoom

## Training
- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- Epochs: 10
- Early Stopping: Enabled

## Evaluation
The model is evaluated using:
- Test accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## How to Run

Install dependencies:

pip install -r requirements.txt

Train the model:

python train.py

Evaluate the model:

python evaluate.py

## Author
Student Project
