# Fashion-MNIST clothing classifier

A small Streamlit app that looks at a photo of a clothing item and guesses what it is. The model is a convolutional neural network trained on the Fashion-MNIST dataset.

Live app: https://hakimhager35-svg-fashion-mnist-app-app-mee2po.streamlit.app/

## What it does

You upload a photo, and the app shows the predicted category, how confident the model is about it, and a bar chart of the confidence for all ten categories: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot.

The photo is turned into grayscale, resized to 28x28 pixels, and inverted when the background is light, because the model was trained on light items on a dark background. The images the model learned from are that small, so a clear photo of one item gives the best result.

## Files

- `app.py`: the Streamlit page, image preprocessing and prediction
- `model.py`: the network, two convolution layers with batch normalisation and max pooling, then a fully connected layer
- `train_model.py`: the training script
- `19-fashion_mnist_cnn.pth`: the trained weights the app loads
- `requirements.txt`: the Python packages

## Run it locally

    pip install -r requirements.txt
    streamlit run app.py

## Train the model again

    python train_model.py

The script downloads Fashion-MNIST, trains for 5 epochs with SGD at a learning rate of 0.1 and cross-entropy loss, prints the validation accuracy after each epoch, and saves the weights as `fashion_mnist_cnn.pth`. The app loads any file whose name ends with `fashion_mnist_cnn.pth`, so a new run replaces the old weights.

## Built with

Python, PyTorch, torchvision, Pillow and Streamlit, hosted on Streamlit Community Cloud.
