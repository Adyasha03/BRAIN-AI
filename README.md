# BRAIN-AI

## Overview
BRAIN-AI is a neural network–based AI project built using Python and TensorFlow.
The project trains and evaluates a deep learning model on the MNIST dataset
(handwritten digit recognition).

## Dataset
- Dataset used: MNIST (from TensorFlow / Keras)
- Training samples: 60,000
- Test samples: 10,000
- The dataset is downloaded automatically using Keras utilities.

## Project Structure
- `train.py` – trains the neural network model
- `evaluate.py` – evaluates the trained model on test data
- `data/` – dataset handling (logical separation)
- `model/` – saved trained model
- `requirements.txt` – project dependencies

## Setup
```bash
conda activate brainai
pip install -r requirements.txt

