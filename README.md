# Velocity Prediction Using Neural Networks

This project demonstrates a simple feedforward neural network for predicting velocity components from input features. It includes a training script and a separate model holder for inference using a pretrained weight configuration.

## Project Overview

- `Main.py`: Loads normalized dataset from `ce889_dataCollection.csv`, trains a neural network with one hidden layer, and plots training/testing loss.
- `NeuralNetHolder.py`: Contains a `NeuralNetHolder` class with hardcoded pretrained weights and normalization constants for inference on new input data.
- `values.py`: Contains an earlier data normalization script used to inspect and normalize the dataset.

## Requirements

- Python 3.8+
- `numpy`
- `pandas`
- `matplotlib`

## Setup

1. Install dependencies:

```bash
pip install numpy pandas matplotlib
```

2. Ensure the dataset file `ce889_dataCollection.csv` is available in the project root.

## Usage

### Train a neural network

Run the main training script:

```bash
python Main.py
```

This will:
- load the dataset
- normalize the values
- split the data into training and testing sets
- train a small neural network
- display training and testing loss curves

### Use the pretrained model

Load `NeuralNetHolder.py` in your own script and call the `predict` method with an input row.

Example:

```python
from NeuralNetHolder import NeuralNetHolder

model = NeuralNetHolder()
result = model.predict('[100.0, 200.0]')
print(result)
```

## Notes

- `Main.py` currently assumes the dataset contains four columns: two inputs (`x1`, `x2`) and two outputs (`y1`, `y2`).
- `NeuralNetHolder` normalizes inputs using fixed min/max values and converts network outputs back to the original output ranges.

## License

This repository does not include an explicit license file. Add one if you plan to share or reuse the code publicly.
