# Fashion-MNIST clothing classifier

A Streamlit app that names the clothing item in a photo, using a small convolutional network trained on Fashion-MNIST.

**Live app:** https://hakimhager35-svg-fashion-mnist-app-app-mee2po.streamlit.app/

![The app predicting a coat](https://github.com/user-attachments/assets/dd4a6b4b-8677-4444-80e9-ddd30afa8b0d)

## What it does

- Upload a photo, or pick one of the ten sample images that ship with the repo.
- The app shows the predicted category, how confident it is, and a bar chart of the probability for all ten classes.
- The photo is converted to grayscale, resized to 28x28, and inverted when its background is light, because the training images are light garments on a dark background.
- The coat sample in the screenshot comes back as Coat at 98.3%.

## How it works

- `model.py` defines `CNN_batch`: two 5x5 convolution layers (16 then 32 filters), each followed by batch normalisation, ReLU and 2x2 max pooling, then a fully connected layer to 10 classes with batch normalisation. 29,054 parameters.
- `app.py` loads the trained weights once with `st.cache_resource`, applies a softmax, and draws the page.
- `19-fashion_mnist_cnn.pth` holds the weights the app runs.
- `train_model.py` trains from scratch: Fashion-MNIST, batch size 100, SGD at learning rate 0.1, cross-entropy loss, 5 epochs, with the validation accuracy printed after each epoch.

## Results

Measured by running the committed weights over the 10,000 images of the Fashion-MNIST test set:

- **90.06% accuracy** (9,006 of 10,000 correct).
- Strongest classes: Sandal 97.9%, Sneaker 97.5%, Bag 97.3%, Trouser 96.9%.
- Weakest classes: Shirt 75.4%, Pullover 75.4%, T-shirt/top 86.1%.

The network is deliberately small, about 29 thousand parameters. It started as a course project for Deep Learning with PyTorch and the training run is 5 epochs on a CPU.

## Tech

Python, PyTorch, torchvision, Pillow and Streamlit, hosted on Streamlit Community Cloud.

## Run it locally

```bash
git clone https://github.com/hakimhager35-svg/fashion-mnist-app.git
cd fashion-mnist-app
pip install -r requirements.txt
streamlit run app.py
```

## Train it again

```bash
python train_model.py
```

This downloads Fashion-MNIST, trains for 5 epochs, prints the validation accuracy per epoch, and saves `fashion_mnist_cnn.pth`. The app loads the first file in the folder whose name ends in `fashion_mnist_cnn.pth`, so delete the old weights when you save new ones.

## Repo layout

```
app.py                     Streamlit page, preprocessing and prediction
model.py                   the CNN and the ten class names
train_model.py             training script
19-fashion_mnist_cnn.pth   trained weights, 121 KB
requirements.txt           Python packages
samples/                   ten Fashion-MNIST test images
```
