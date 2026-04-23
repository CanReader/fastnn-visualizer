# fastnn-visualizer

A small web app that trains a digit classifier on MNIST, then lets you draw a
digit and watch the network light up as it makes a prediction.

It runs on top of [FastNN](https://github.com/CanReader/FastNN), a deep
learning library I wrote from scratch in Rust + CUDA. Both training (with
live data augmentation) and inference happen inside the same Rust process.
There is no Python, no external ML backend, no inference server.

## Run it

```sh
cargo run --release
```

First startup trains a default 784 -> 256 -> 128 -> 10 MLP on MNIST with
data augmentation. About 3 minutes on CPU, one time. Subsequent runs load
`models/mnist.fdl` and come up instantly.

Open `http://127.0.0.1:3000`.

## What you can do

Draw a digit on the pad. Training happens up front, so predictions are
instant. The middle panel renders the network graph: input pixels on the
left, the last hidden layer as a grid of dots in the middle, the ten
output classes on the right. Node brightness is activation magnitude.
Edges between the hidden and output layers are the 200 strongest
(weight * activation) contributions, green for excitatory and red for
inhibitory.

The left panel also shows the preprocessed 28x28 that actually goes into
the model: your drawing is bounding-boxed, scaled so the longest side is
20 pixels, and placed in the 28x28 frame so the ink's center of mass lines
up with the grid center. That preprocessing matters a lot; without it the
model predicts 8 for anything that fills the frame.

## Retrain live

The "model" panel on the left lets you change the architecture and retrain
without restarting the server:

- **hidden layers**: comma separated sizes, 1 to 4 layers, each 4 to 1024
  neurons. Try `64`, `512`, `256, 128`, `128, 128, 64`.
- **activation**: ReLU, Sigmoid, Tanh, GELU, SiLU, or LeakyReLU. Sigmoid
  on a deep net is a great way to watch vanishing gradients happen.
- **epochs**: 1 to 30.
- **augment**: random shift, rotate, shear, and scale per batch. Without
  it the model overfits to the canonical MNIST style and fails on hooked
  1s, slanted 7s, etc.

During training the old model keeps serving predictions. When the new
model finishes, it atomically swaps in and the visualization refreshes to
reflect the new weights and hidden-layer size.

## API

```
GET  /api/architecture    current model shape, activation, test accuracy
POST /api/predict         { pixels: [f32; 784] } -> activations + probs
GET  /api/weights/:i      flat weight matrix of layer i
POST /api/train           { hidden_sizes, activation, epochs, augment }
GET  /api/train/status    progress of the running job (poll this)
```

## Layout

```
src/main.rs            axum server, model wrapper, training loop
static/index.html      UI structure
static/app.js          canvas, preprocessing, SVG rendering, retrain polling
static/style.css       all styling; serif + monospace, paper background
models/                trained weights + config (gitignored)
```

Frontend is plain HTML + vanilla JS + CSS. No bundler, no framework.
