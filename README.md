# Malaria Diagnosis from Cell Images

A small convolutional neural network that looks at a photo of a single red blood cell and predicts whether it is infected with malaria. Built with TensorFlow and Keras on about 27,500 labelled images from the U.S. National Library of Medicine.

| Healthy | Parasitized |
|---|---|
| ![Healthy red blood cell](images/healthy.png) | ![Red blood cell with a stained parasite](images/parasitized.png) |

## Result

![Validation accuracy by epoch for the models tried, with the best run in red](images/validation-accuracy.png)

I trained about 100 models with different batch sizes and steps per epoch. Most reached 90% to 95% validation accuracy. The best single epoch, shown in red, reached about 98% before that run began to overfit.

The 98% is the highest score on the same validation images used to choose the model, so it is likely a little optimistic. `train.py` is a later rewrite that measures accuracy on a separate test set and keeps each patient's cells in only one set. This is a learning project, not a diagnostic tool.

## How it works

1. Resize each image to 150 by 150 pixels and scale its color values to between 0 and 1.
2. Pass it through three convolution and pooling blocks with 16, 32, and 64 filters.
3. Classify it with a 512-unit dense layer and a sigmoid output.

## Run it

```sh
pip install -r requirements.txt
python train.py
```

The first run downloads the dataset. The script then trains the model, stops when validation loss stops improving, and reports accuracy, sensitivity, and specificity on the test set.

The first version of this project is in [`original_notebook.ipynb`](original_notebook.ipynb), with a longer explanation in the [written report](https://docs.google.com/document/d/1w_sgKUJE5oynSWLSCtDYRpL3e5H3kFba/edit).

## Data

[Malaria cell images dataset](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html), National Library of Medicine.
