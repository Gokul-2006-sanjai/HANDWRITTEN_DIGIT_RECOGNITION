# Handwritten Digit Recognition Using CNN

This project is a handwritten digit recognition system built using **Python, TensorFlow/Keras, OpenCV, and Pygame**.  
The model is trained on the **MNIST dataset** using a Convolutional Neural Network (CNN) and predicts digits drawn by the user in real time.

## Features

- Recognizes handwritten digits in real time
- Interactive drawing board using Pygame
- CNN model trained on MNIST dataset
- Displays predicted digit with confidence score
- Image preprocessing for better prediction accuracy

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- Pygame
- NumPy

## Project Structure

```
Handwritten-Digit-Recognition/
│
├── app.py              # Application for drawing and prediction
├── train_model.py      # CNN model training script
├── requirements.txt    # Required libraries
├── ScreenShots/        # Project output screenshots
├── .gitignore
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Training the Model

Run:

```bash
python train_model.py
```

This will train the CNN model using the MNIST dataset and generate the trained model file.

## Run the Application

```bash
python app.py
```

### Controls

- Mouse drag → Draw digit
- N → Clear drawing
- ESC → Exit application

## Screenshots

### Prediction Sample 1

![Prediction Sample 1](ScreenShots/Prediction_Sample_1.png)

### Prediction Sample 2

![Prediction Sample 2](ScreenShots/Prediction_Sample_2.png)

## Model Details

- Dataset: MNIST Handwritten Digit Dataset
- Model: Convolutional Neural Network (CNN)
- Accuracy: Around 99% on MNIST test data

## Future Improvements

- Improve accuracy with more handwriting samples
- Deploy as a web/mobile application
- Support recognition of different handwriting styles

## Author

**Gokul Sanjai**