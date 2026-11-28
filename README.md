# Convolutional Neural Networks — Face Recognition & Neural Style Transfer

This repository contains my implementations of two computer vision projects from the **Convolutional Neural Networks** course (Course 4 of the [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning) by Andrew Ng on Coursera).

Both projects focus on practical applications of deep convolutional networks — one for identifying and verifying faces, and the other for generating artwork by blending the content of one image with the style of another.

---

## Projects

### 1. Face Recognition

> **Notebook:** [`face-recognition/Face_Recognition.ipynb`](face-recognition/Face_Recognition.ipynb)

Built a face recognition and verification system using a pre-trained FaceNet model (Inception architecture). The system encodes face images into 128-dimensional embeddings and uses distance-based comparisons to identify or verify individuals.

**What I implemented:**
- Triplet loss function for learning face embeddings
- Face verification (1:1 matching) — determines whether a given image matches a claimed identity
- Face recognition (1:K matching) — identifies a person from a database of known faces
- One-shot learning pipeline using pre-computed encodings

**Key concepts:**
- Siamese networks and the triplet loss formulation
- 128-D face encodings from the FaceNet / Inception model
- L2 distance-based similarity for verification and recognition
- One-shot learning for small training sets

**Tech stack:** TensorFlow, Keras, NumPy

---

### 2. Neural Style Transfer

> **Notebook:** [`neural-style-transfer/Neural_Style_Transfer.ipynb`](neural-style-transfer/Neural_Style_Transfer.ipynb)

Implemented the Neural Style Transfer (NST) algorithm based on [Gatys et al. (2015)](https://arxiv.org/abs/1508.06576). The model takes a content image and a style image, then generates a new image that preserves the content of the first while adopting the artistic style of the second.

**What I implemented:**
- Content cost function using intermediate VGG19 layer activations
- Gram matrix computation for capturing style information
- Per-layer and total style cost functions
- Combined total cost optimization (content + style)
- Training loop with Adam optimizer to iteratively generate the styled image

**Key concepts:**
- Transfer learning with a pre-trained VGG-19 network
- Content representation via deep feature activations
- Style representation via Gram matrices across multiple layers
- Optimization over pixel values (not model weights)

**Tech stack:** TensorFlow, Keras (VGG-19), NumPy, Matplotlib

---

## Repository Structure

```
├── face-recognition/
│   ├── Face_Recognition.ipynb      # Main notebook with solutions
│   ├── images/                     # Sample face images for testing
│   ├── datasets/                   # Training and test datasets (.h5)
│   ├── models/                     # Pre-trained FaceNet model weights
│   └── utils/                      # Helper scripts (fr_utils, inception_blocks)
│
├── neural-style-transfer/
│   ├── Neural_Style_Transfer.ipynb # Main notebook with solutions
│   ├── images/                     # Content and style images
│   ├── output/                     # Generated images
│   ├── pretrained-model/           # Pre-trained VGG-19 weights
│   └── utils/                      # Helper scripts (nst_utils, public_tests)
│
├── .gitignore
└── README.md
```

## Getting Started

1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/convolutional-neural-networks-projects.git
   ```

2. Install the required packages:
   ```bash
   pip install tensorflow numpy matplotlib h5py pillow
   ```

3. Open and run the notebooks in Jupyter:
   ```bash
   jupyter notebook
   ```

> **Note:** The notebooks were originally developed on Coursera's cloud-based Jupyter environment. Some file paths inside the notebooks may reference the original directory layout — just make sure to run them from the project root.

## Course Info

These projects are part of **Course 4: Convolutional Neural Networks** in the [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning) by Andrew Ng (deeplearning.ai), offered through Coursera.

Topics covered across the full course include:
- Foundations of CNNs (convolution, pooling, padding, stride)
- Classic architectures (LeNet, AlexNet, VGG, ResNet, Inception, MobileNet, EfficientNet)
- Object detection (YOLO, bounding box regression, non-max suppression)
- Face recognition (FaceNet, triplet loss, one-shot learning)
- Neural style transfer (content cost, style cost, Gram matrices)

## License

This project is for educational purposes. The original assignment materials are the intellectual property of [deeplearning.ai](https://www.deeplearning.ai/).
