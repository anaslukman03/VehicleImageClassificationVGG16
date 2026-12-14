# Vehicle Image Classification with VGG16 (99% test accuracy)

Degree assignment (Artificial Intelligence): transfer learning with **VGG16** to sort vehicle images into 5 classes: **Cars, Motorcycles, Planes, Ships, Trains**.

## Dataset
About 4,000 images, nominally 800 per class. 3,963 of them were readable as jpg/png/webp. The images were split into train, validation and test sets.

## Approach
1. Explore the data and plot the class distribution (OpenCV, seaborn)
2. Augment with `ImageDataGenerator` (rescale, shear, zoom, horizontal flip)
3. Use a frozen VGG16 base with a Flatten → Dense(512) → Dropout(0.3) → Softmax head
4. Fine-tune with the base unfrozen at a learning rate of 1e-5, using EarlyStopping and ReduceLROnPlateau

## Results
| Stage | Test accuracy |
|---|---|
| Frozen VGG16 base | 97.50% |
| Fine-tuned VGG16 | **99.17%** |

## Tech
Python, TensorFlow/Keras, OpenCV, scikit-learn, Matplotlib, seaborn (Kaggle GPU)

## Run it
This notebook was written for Kaggle. Add the vehicle dataset and the VGG16 `notop` weights as Kaggle inputs, or change the paths under `/kaggle/input/...` to point at your local copies.
