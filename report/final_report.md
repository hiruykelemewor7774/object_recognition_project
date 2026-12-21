# [University Name]

## [Department Name]

&nbsp;

### Course: [Course Name and Code]

### Instructor: [Instructor Name]

&nbsp;

# Edge Detection and Object Recognition with Traditional Machine Learning and Deep Learning

## Group 1 – Chapter 8: 8.2 Machine Learning & Deep Learning for Object Recognition

## Lab 9: Edge Detection

&nbsp;

**Group number:** [Group Number]

**Students:** [Student Name 1 – ID], [Student Name 2 – ID], [Student Name 3 – ID]

**Submission date:** [DD Month YYYY]

---

## Abstract

This report studies how edge information supports object recognition. Using three classes of the CIFAR-10 image dataset (airplane, automobile and bird; 4,500 training and 1,500 test images), we implement a full image-processing pipeline consisting of resizing, grayscale conversion, Gaussian noise reduction, and three edge detectors (Canny, Sobel and Laplacian). Histogram of Oriented Gradients (HOG) features are extracted and used to train two traditional machine-learning classifiers, a Support Vector Machine (SVM) and k-Nearest Neighbours (KNN). A small Convolutional Neural Network (CNN) is trained directly on the colour images for comparison. On the held-out test set the CNN reached an accuracy of 86.93 %, the SVM 84.67 % and KNN 78.60 %. A feature ablation showed that HOG computed on a binary Canny edge map alone (82.33 %) retains most of the accuracy of HOG computed on the grayscale image (84.73 %), while Gaussian blurring had no measurable effect (84.67 %). Most errors of all models were confusions between airplanes and birds. All numbers in this report were produced by the accompanying code with a fixed random seed; the limitations of a single run on a small three-class subset are discussed.

**Keywords:** edge detection, Canny, Sobel, Laplacian, HOG, SVM, KNN, convolutional neural network, CIFAR-10, object recognition.

### Assignment coverage map

| Assignment item | Where it is answered |
|---|---|
| Q1.1 What is object recognition? | Section 3 |
| Q1.2 Traditional machine learning | Section 4 |
| Q1.3 Deep learning; Q1.4 CNN | Section 5 |
| Q1.5 Traditional ML vs CNN | Section 5.3 (Table 2) |
| Q1.6–1.8 Edge detection, its importance, Canny / Sobel / Laplacian | Section 6 |
| Q1.9 Feature extraction | Section 2.1 and Section 10 |
| Q1.10 Model evaluation | Section 2.2 |
| Q2 Dataset selection and preprocessing | Sections 7, 8, 9, 10 |
| Q3 Model training and evaluation | Sections 11, 12, 13 |

---

## 1. Introduction

Humans recognise a car, a bird or an aeroplane almost instantly, but for a computer an image is only a grid of numbers. Object recognition is the task of turning those numbers into a label such as "bird". Early computer-vision systems first described each image with hand-designed measurements such as edges and gradient orientations and then fed these measurements to a classifier. Modern systems instead learn the measurements themselves from data with deep neural networks.

Edges are among the most basic and informative measurements. An edge is a place where image brightness changes quickly, which usually happens at the boundary of an object or at a change of surface. Lab 9 of this course therefore focuses on edge detection. In this project we do not stop at producing edge pictures: we also measure how much edge-based information helps a classifier to recognise objects, and we compare it with a CNN that learns its own features.

**Objectives**

1. Explain the theory of object recognition, machine learning, deep learning, CNNs, edge detection, feature extraction and model evaluation.
2. Build a reproducible preprocessing pipeline and compare the Canny, Sobel and Laplacian edge detectors on the same images.
3. Extract HOG features and train SVM and KNN classifiers; train a basic CNN with TensorFlow/Keras.
4. Evaluate all models with accuracy, precision, recall, F1-score and confusion matrices, and discuss the results honestly, including limitations.

**Structure of the report.** Section 2 gives background, Sections 3–6 explain the main concepts, Sections 7–11 describe the data and methods, Sections 12–13 report the experimental results, and Sections 14–16 contain the discussion, limitations and conclusion.

## 2. Background and Theoretical Concepts

### 2.1 Feature extraction

A **feature** is a number (or a set of numbers) that describes some useful property of an image. **Feature extraction** is the process of converting raw pixels into a compact set of such numbers that makes classification easier. Raw pixels are a poor description of an object because they change strongly with lighting, position and background. Gradient- and edge-based features are more stable. Examples include edge maps, corner points, colour histograms, SIFT descriptors and Histograms of Oriented Gradients (HOG, Section 10). In traditional machine learning the features are designed by a human; in deep learning they are learned automatically.

### 2.2 Model evaluation

**Model evaluation** measures how well a trained model works on data it has never seen. The data are divided into a *training set* (used to fit the model), a *validation set* or cross-validation folds (used to choose settings such as the SVM parameter C) and a *test set* (used once at the end). For a classification problem the results are summarised in a **confusion matrix** whose rows are the true classes and whose columns are the predicted classes; the diagonal contains the correct predictions. For one class, let TP be true positives, FP false positives, FN false negatives and TN true negatives. Then:

$$\text{Accuracy}=\frac{\sum_{c} TP_c}{N}\qquad
\text{Precision}_c=\frac{TP_c}{TP_c+FP_c}\qquad
\text{Recall}_c=\frac{TP_c}{TP_c+FN_c}$$

$$F1_c=\frac{2\cdot \text{Precision}_c\cdot \text{Recall}_c}{\text{Precision}_c+\text{Recall}_c}$$

Precision answers "of all images predicted as class c, how many really are c?", recall answers "of all images of class c, how many did we find?", and F1 is their harmonic mean. In this report precision, recall and F1 are **macro-averaged**, i.e. computed per class and then averaged with equal weight. Because our test set is perfectly balanced (500 images per class), macro-averaged recall is mathematically identical to accuracy, which is why those two columns coincide in the results tables.

### 2.3 Summary of the main concepts

**Table 1. Main concepts and their role in this project**

| Concept | Short definition | Role in this project |
|---|---|---|
| Object recognition | Assigning a label to an object in an image | The overall task |
| Edge detection | Finding pixels where brightness changes sharply | Lab 9; Canny, Sobel, Laplacian figures |
| Feature extraction | Turning pixels into informative numbers | HOG descriptors (1,764 numbers per image) |
| Traditional ML | Classifier trained on hand-designed features | SVM and KNN |
| Deep learning / CNN | Network that learns features and classifier together | Keras CNN on raw colour images |
| Model evaluation | Measuring performance on unseen data | Accuracy, precision, recall, F1, confusion matrix |

## 3. Object Recognition

**Object recognition** is the area of computer vision concerned with identifying which object categories are present in an image. Depending on the task it is divided into *image classification* (one label for the whole image, which is the task of this project), *object detection* (labels plus bounding boxes) and *segmentation* (a label for every pixel). Typical applications include driver-assistance systems that recognise vehicles and pedestrians, automatic sorting of photographs, medical-image screening, quality inspection in factories, wildlife monitoring and visual search in online shops.

Recognition is difficult because the same object looks different under different viewpoints, scales, lighting conditions, occlusions and backgrounds, while objects of different classes can look similar. In our data, for example, a small airplane against the sky and a bird against the sky have very similar overall shapes and backgrounds, a fact that will be visible in the results.

## 4. Traditional Machine Learning

**Machine learning** is the approach of letting a program learn a mapping from inputs to outputs from examples instead of writing explicit rules. In *supervised learning* each training example comes with a correct label. A **traditional machine-learning pipeline** for images has two separate stages: (1) a human-designed feature extractor (for example HOG) converts every image into a feature vector, and (2) a classical classifier is trained on these vectors. Two classifiers are used in this project.

**Support Vector Machine (SVM).** An SVM searches for the decision boundary that separates two classes with the largest possible margin. For a linear boundary $\mathbf{w}^\top\mathbf{x}+b=0$ it solves

$$\min_{\mathbf{w},b,\xi}\ \tfrac12\lVert\mathbf{w}\rVert^2 + C\sum_i \xi_i\quad\text{subject to}\quad y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge 1-\xi_i,\ \ \xi_i\ge 0,$$

where the slack variables $\xi_i$ allow a few mistakes and the parameter $C$ controls how strongly mistakes are punished (Cortes & Vapnik, 1995). With the **radial basis function (RBF) kernel**, $K(\mathbf{x},\mathbf{x}')=\exp(-\gamma\lVert\mathbf{x}-\mathbf{x}'\rVert^2)$, the SVM can learn curved boundaries. Multi-class problems are handled by combining several two-class SVMs (scikit-learn uses a one-vs-one scheme).

**k-Nearest Neighbours (KNN).** KNN stores all training examples and classifies a new image by a vote among the $k$ training images that are closest to it in feature space (Cover & Hart, 1967). With Euclidean distance $d(\mathbf{x},\mathbf{x}')=\sqrt{\sum_j (x_j-x'_j)^2}$ and *distance weighting*, closer neighbours count more. KNN has no real training phase, but prediction is slow for large datasets and the distance becomes less meaningful when the number of features is very large.

## 5. Deep Learning and Convolutional Neural Networks

### 5.1 Deep learning

**Deep learning** is a branch of machine learning that uses neural networks with many layers. Each layer transforms its input into a more abstract representation; the network learns all layers together by minimising a loss function with gradient descent and back-propagation (LeCun, Bengio & Hinton, 2015). The key advantage for vision is that useful features no longer have to be designed by hand.

### 5.2 Convolutional Neural Networks

A **Convolutional Neural Network (CNN)** is a neural network designed for grid-like data such as images. Its building blocks are:

* **Convolutional layer.** A small filter (for example 3×3) slides over the image; at every position the layer computes a weighted sum of the pixels under the filter, $y_{i,j}=\sum_{m,n} w_{m,n}\,x_{i+m,\,j+n}+b$. The same weights are reused at every position, which greatly reduces the number of parameters. Early filters typically learn to detect edges, later filters detect combinations of edges such as corners and object parts. Notice that the Sobel operator of Section 6 is exactly a convolution with a fixed, hand-chosen filter; a CNN learns its filters from data.
* **ReLU activation.** $\text{ReLU}(z)=\max(0,z)$ adds non-linearity so the network can model complex functions.
* **Max pooling.** Keeps the largest value in each small window (here 2×2), which halves the width and height, reduces computation and gives some tolerance to small shifts.
* **Flatten and dense layers.** The final feature maps are turned into one long vector that passes through fully connected layers.
* **Softmax output.** $\text{softmax}(z)_k=e^{z_k}/\sum_j e^{z_j}$ turns the last layer's three numbers into class probabilities that sum to one. Training minimises the cross-entropy loss $-\log p_{\text{true class}}$.
* **Dropout.** During training a random fraction of neurons is switched off, which reduces over-fitting (Srivastava et al., 2014).

### 5.3 Traditional machine learning versus CNN

**Table 2. Comparison of traditional machine learning and a CNN**

| Aspect | Traditional ML (HOG + SVM/KNN) | CNN |
|---|---|---|
| Features | Designed by a human, fixed | Learned from data |
| Input | Feature vector (here 1,764 HOG values) | Raw pixels (here 32×32×3) |
| Pipeline | Two separate stages | One end-to-end model |
| Data needed | Works reasonably with small datasets | Usually needs more data; can over-fit small sets |
| Computation | Cheap to moderate; no GPU needed | Heavier; faster with a GPU |
| Interpretability | Features easy to visualise and explain | Learned filters harder to interpret |
| Typical strength | Small data, limited hardware, clear understanding | Best accuracy on large and complex datasets |

The **main difference** is therefore *who designs the features*: a human in traditional machine learning, the training algorithm itself in a CNN.

## 6. Edge Detection Techniques

### 6.1 What is edge detection and why does it matter?

**Edge detection** is the process of finding the pixels at which image intensity changes abruptly. Mathematically an edge is a location with a large *gradient*. For a grayscale image $I(x,y)$ the gradient is $\nabla I=(G_x,G_y)=(\partial I/\partial x,\ \partial I/\partial y)$, with magnitude $G=\sqrt{G_x^2+G_y^2}$ and direction $\theta=\arctan(G_y/G_x)$.

Edge detection is important in computer vision because (1) edges outline the shape of objects, and shape is a strong cue for recognition; (2) an edge map is far smaller than the full image yet keeps the structure; (3) edges are fairly robust to changes in overall brightness; and (4) many later steps (segmentation, feature descriptors such as HOG, lane detection, measurement) build on them.

### 6.2 Sobel

The Sobel operator estimates the gradient by convolving the image with two 3×3 kernels, which combine a derivative in one direction with smoothing in the other (Sobel & Feldman, 1968):

$$K_x=\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix},\qquad K_y=\begin{bmatrix}-1&-2&-1\\0&0&0\\1&2&1\end{bmatrix},\qquad G=\sqrt{G_x^2+G_y^2}.$$

*Advantages:* simple, fast, partly noise-resistant because of the built-in smoothing, provides edge strength and direction. *Disadvantages:* edges are thick (several pixels wide) and no decision is made on which pixels are "real" edges, so a threshold is needed afterwards.

### 6.3 Laplacian

The Laplacian is a *second* derivative, $\nabla^2 I=\partial^2 I/\partial x^2+\partial^2 I/\partial y^2$, implemented for example with the kernel $\begin{bmatrix}0&1&0\\1&-4&1\\0&1&0\end{bmatrix}$. Edges lie where the second derivative changes sign (zero-crossings). Because it has no direction and responds equally in all directions it is isotropic. Combined with a Gaussian blur it is known as the Laplacian of Gaussian (Marr & Hildreth, 1980). *Advantages:* one kernel, finds edges in all directions, good localisation. *Disadvantages:* very sensitive to noise (second derivatives amplify it) and it gives no edge direction.

### 6.4 Canny

The Canny detector (Canny, 1986) is a multi-step algorithm: (1) smooth the image with a Gaussian filter; (2) compute gradient magnitude and direction (with Sobel kernels); (3) *non-maximum suppression* keeps only pixels that are local maxima along the gradient direction, thinning the edges to one pixel; (4) *double thresholding* classifies pixels as strong edge (above the high threshold), weak edge (between the thresholds) or non-edge; (5) *hysteresis* keeps weak edges only if they are connected to strong edges. *Advantages:* thin, continuous, well-localised edges with few false detections; the output is a clean binary map. *Disadvantages:* more computation and two thresholds that must be chosen. In this project the high threshold is chosen automatically with Otsu's method (Otsu, 1979) and the low threshold is half of it.

**Table 3. Comparison of the three edge detectors**

| Property | Sobel | Laplacian | Canny |
|---|---|---|---|
| Derivative order | First | Second | First (plus extra steps) |
| Output | Graded edge strength | Graded response (sign changes mark edges) | Binary, one-pixel-wide edges |
| Edge direction available | Yes | No | Yes |
| Noise sensitivity | Medium | High | Low (built-in blur) |
| Edge thickness | Thick | Thin but "double" lines | Thin |
| Parameters | Kernel size | Kernel size | Blur size, two thresholds |
| Relative cost | Low | Low | Higher |

### 6.5 How edge information supports object recognition

Edges describe the silhouette and internal structure of an object. An automobile consists of many straight lines, sharp corners and wheels, which produce many strong edges in characteristic orientations; an airplane has a smooth, elongated outline against a mostly empty sky; a bird has a rounded body, often against a textured background. Classifiers such as the SVM can exploit these differences when the edge information is summarised by a descriptor such as HOG, which records *how much edge there is in each direction in each image region*. Section 12.3 tests how much of the classification performance can be explained by edge structure alone.

## 7. Dataset Description

**CIFAR-10** (Krizhevsky, 2009) is a standard benchmark with 60,000 colour images of size 32×32 pixels in ten classes (50,000 training and 10,000 test images). It is small enough for a student laptop and is widely used for teaching. We use only the first three classes, which keeps the experiment fast and the confusion matrices easy to read:

**Table 4. Dataset subset used in the experiment**

| Class (CIFAR-10 id) | Training images | Test images |
|---|---|---|
| airplane (0) | 1,500 | 500 |
| automobile (1) | 1,500 | 500 |
| bird (2) | 1,500 | 500 |
| **Total** | **4,500** | **1,500** |

The images were drawn at random (seed 42) from the official training split (5,000 per class) and the official test split (1,000 per class), so the test images are never used for training. All classes are balanced. Image inspection (Section 9) confirmed the array shapes (4,500×32×32×3 and 1,500×32×32×3), the data type (unsigned 8-bit integers), the pixel range (0–255) and a mean pixel value of 126.33 in the training set.

**Important note on the data source.** In the environment where the reported results were generated, the official download server of CIFAR-10 was not reachable, so a GitHub copy of CIFAR-10 stored as individual JPEG image files (repository *YoongiKim/CIFAR-10-images*; same class sizes as the official data: 5,000 training and 1,000 test images per class) was used. JPEG storage adds slight compression artefacts compared with the lossless official files, which could change gradient-based features marginally. The code of this project downloads the official archive through Keras by default; results obtained that way may therefore differ slightly from the numbers reported here (Section 15).

![Figure 1. Sample images of the three classes (original 32×32 RGB).](../outputs/images/01_dataset_samples.png)

## 8. Methodology

The complete experiment is implemented in Python and executed by the single command `python main.py`. The processing chain is shown below.

```
CIFAR-10 subset (32x32 RGB)
   |-- resize to 64x64 -- grayscale -- Gaussian blur --+-- Canny / Sobel / Laplacian (figures)
   |                                                   +-- HOG (1,764 features) --+-- SVM (RBF)
   |                                                                              +-- KNN
   +-- scale pixels to [0,1] (32x32x3) ----------------------------------------------- CNN
                                       all models: evaluated once on the same 1,500 test images
```

**Experimental protocol.** (1) The random seed is fixed to 42 for data sampling, scikit-learn and TensorFlow. (2) Hyper-parameters are chosen **only** with 3-fold cross-validation on the training set (SVM: C ∈ {1, 10}; KNN: k ∈ {3, 5, 7, 9}) or with a validation split (CNN). (3) The test set is used once per model for the final scores. (4) The SVM and KNN are refit on the complete training set after tuning. (5) The CNN is trained on 85 % of the training images (3,825) and validated on the remaining 15 % (675, stratified); this means the CNN saw slightly fewer training images than the SVM and KNN. (6) The main feature pipeline (HOG on blurred grayscale images) was fixed in advance, before the ablation study of Section 12.3 was run.

**Software.** Python 3.12; NumPy, Pandas, OpenCV, scikit-image (HOG), scikit-learn (SVM, KNN, metrics), TensorFlow 2.22 / Keras 3 (CNN), Matplotlib and Seaborn (figures). The code is organised in the modules `dataset_loader`, `preprocessing`, `edge_detection`, `feature_extraction`, `svm_model`, `knn_model`, `cnn_model`, `evaluation` and `visualization`.

## 9. Image Preprocessing

**Table 5. Preprocessing steps and their purpose**

| # | Operation | Implementation | Purpose |
|---|---|---|---|
| 1 | Dataset loading | Random class-balanced subset, seed 42 | Reproducible data |
| 2 | Image inspection | Shapes, dtype, range, class counts | Detect loading errors |
| 3 | Resizing | 32×32 → 64×64, bicubic interpolation | Give the gradient and HOG operators more pixels; HOG cells of 8×8 pixels then cover small image regions |
| 4 | RGB visualisation | Matplotlib (Figure 1, Figure 2) | Visual verification |
| 5 | Grayscale conversion | $Y=0.299R+0.587G+0.114B$ | Edges depend on brightness change; reduces data by factor 3 |
| 6 | Noise reduction | Gaussian blur, 5×5 kernel, σ = 1 | Suppress noise and JPEG/pixel artefacts before differentiation |
| 7 | Canny edge detection | Otsu-based thresholds (low = ½·high) | Thin binary edges |
| 8 | Sobel edge detection | 3×3 kernels, gradient magnitude | Comparison; graded edge strength |
| 9 | HOG feature extraction | 9 orientations, 8×8 cells, 2×2 blocks | Fixed-length feature vector |
| 10 | Train/test split | Official splits, 1,500 / 500 per class | Unbiased evaluation |
| 11 | Normalisation / scaling | CNN: pixels ÷ 255; SVM/KNN: standardisation (zero mean, unit variance) inside the model pipeline | Stable training; features on comparable scales |

The CNN works on the original 32×32 colour images, because a CNN learns its own filters and does not benefit from hand-made grayscale or blur steps.

![Figure 2. Preprocessing pipeline before and after each step (original, resized, grayscale, Gaussian blur).](../outputs/images/02_preprocessing_pipeline.png)

### 9.1 Edge detection experiment (Lab 9)

For the same image the six stages (original, grayscale, Gaussian blur, Canny, Sobel, Laplacian) are shown side by side. Edge detectors are applied to the blurred grayscale image. Figure 3 shows one image per class; the individual six-panel figures for each class are saved as `outputs/images/05_edge_detection_<class>.png`. The images shown are the first image of each class in the shuffled training set (a fixed, not hand-picked, rule); the bird example is a cluttered image with a frame, which is useful because it exposes how the detectors react to texture.

![Figure 3. Original, grayscale, Gaussian blur, Canny, Sobel and Laplacian results for one image of each class.](../outputs/images/06_edge_detection_all_classes.png)

**Observations.**

* **Canny** produces thin, binary contours. On the airplane it follows the fuselage and horizon lines; on the cluttered bird it also outlines the picture frame and many texture patches, showing that edge detectors cannot distinguish an object boundary from background texture.
* **Sobel** produces smooth, graded and thick responses; strong object outlines are bright and weak texture is dim, so the important structure is easy to see, but no binary decision is made.
* **Laplacian** is the noisiest: it produces many thin, fragmented lines in textured regions (clearly visible on the automobile and the bird) and responds to small intensity fluctuations that the other two methods suppress. This confirms the expected high noise sensitivity of second-derivative operators.
* **Edge density.** The proportion of pixels marked as edge by Canny, averaged over the 1,500 training images of each class, was 0.086 ± 0.036 for airplanes, 0.149 ± 0.033 for automobiles and 0.105 ± 0.047 for birds (mean ± standard deviation; `outputs/results/edge_statistics.csv`). Automobile images are therefore on average noticeably "edgier", whereas the airplane and bird distributions overlap strongly.

![Figure 4. Effect of Gaussian blur (before and after).](../outputs/images/04_gaussian_blur_comparison.png)

## 10. Feature Extraction

**Histogram of Oriented Gradients (HOG)** (Dalal & Triggs, 2005) describes local shape by the distribution of gradient directions. The grayscale image is divided into small *cells* (here 8×8 pixels). For each cell, the gradient magnitude of every pixel votes into one of 9 orientation bins (0°–180°). Histograms of neighbouring cells are grouped into overlapping 2×2-cell *blocks* and normalised (L2-Hys) to reduce sensitivity to lighting and contrast. For a 64×64 image there are 8×8 cells and 7×7 blocks, so each image is described by 7 × 7 × 9 × 4 = **1,764 numbers**. HOG is closely related to edge detection: the gradients it uses are the same quantity that Sobel computes, and it summarises where edges occur and in which direction.

![Figure 5. HOG visualisation: the bright line segments show the dominant gradient (edge) orientation in each cell.](../outputs/images/07_hog_visualization.png)

## 11. Model Architecture and Training

### 11.1 SVM and KNN

Both classifiers are scikit-learn pipelines: *StandardScaler → classifier*. The SVM uses an RBF kernel with `gamma="scale"` and C selected from {1, 10}; the KNN uses distance-weighted voting and k selected from {3, 5, 7, 9}. Cross-validation on the training set selected **C = 10** for the SVM (cross-validated accuracy 82.36 %) and **k = 9** for KNN (cross-validated accuracy 78.76 %).

### 11.2 CNN

**Table 6. CNN architecture (Keras `Sequential`, 355,907 trainable parameters)**

| # | Layer | Output shape | Parameters |
|---|---|---|---|
| 0 | Input (32×32 RGB, scaled to [0,1]) | 32×32×3 | 0 |
| 1 | Conv2D, 32 filters 3×3, ReLU, same padding | 32×32×32 | 896 |
| 2 | MaxPooling2D 2×2 | 16×16×32 | 0 |
| 3 | Conv2D, 64 filters 3×3, ReLU | 16×16×64 | 18,496 |
| 4 | MaxPooling2D 2×2 | 8×8×64 | 0 |
| 5 | Conv2D, 128 filters 3×3, ReLU | 8×8×128 | 73,856 |
| 6 | MaxPooling2D 2×2 | 4×4×128 | 0 |
| 7 | Flatten | 2,048 | 0 |
| 8 | Dense, 128 units, ReLU | 128 | 262,272 |
| 9 | Dropout (rate 0.5) | 128 | 0 |
| 10 | Dense, 3 units, softmax | 3 | 387 |

Training settings: Adam optimiser (Kingma & Ba, 2015), sparse categorical cross-entropy loss, batch size 64, at most 20 epochs, *early stopping* on validation loss with patience 5 and restoration of the best weights. Training stopped after 16 epochs and the weights of **epoch 11** (lowest validation loss, 0.3302) were restored.

![Figure 6. CNN architecture used in this project.](../outputs/graphs/cnn_architecture.png)

![Figure 7. Training and validation accuracy of the CNN.](../outputs/graphs/cnn_accuracy_curve.png)

![Figure 8. Training and validation loss of the CNN.](../outputs/graphs/cnn_loss_curve.png)

**Learning curves.** Training accuracy rose steadily from 59.3 % (epoch 1) to 95.2 % (epoch 16), while validation accuracy increased to about 86 % by epoch 6 and then stayed roughly constant between 84.7 % and 87.4 %. Training loss continued to fall (0.895 → 0.128), but validation loss stopped improving around epoch 7–11 and rose slightly afterwards (0.330 at epoch 11, 0.396 at epoch 16). This widening gap is the classic signature of **over-fitting** and explains why early stopping was useful. Computation times on the single-CPU-core machine used for the experiment were: HOG extraction for all 6,000 images 3.8 s, SVM tuning and training 61.4 s, KNN 4.4 s, CNN 53.3 s.

## 12. Experimental Results

All values below are measured on the 1,500 test images that were not used for training or tuning. They were produced by the project code (`outputs/results/`).

### 12.1 Overall performance

**Table 7. Test-set performance of the three models (macro-averaged)**

| Model | Input features | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| SVM (RBF, C = 10) | HOG (1,764) | 0.8467 | 0.8470 | 0.8467 | 0.8466 |
| KNN (k = 9, distance weights) | HOG (1,764) | 0.7860 | 0.8008 | 0.7860 | 0.7844 |
| CNN (3 conv blocks) | RGB pixels (32×32×3) | **0.8693** | **0.8706** | **0.8693** | **0.8697** |

The number of correctly classified test images was 1,304 for the CNN, 1,270 for the SVM and 1,179 for KNN (out of 1,500).

![Figure 9. Comparison of the three models.](../outputs/graphs/model_comparison.png)

### 12.2 Per-class results

**Table 8. Per-class precision / recall / F1 on the test set (500 images per class)**

| Model | Airplane (P / R / F1) | Automobile (P / R / F1) | Bird (P / R / F1) |
|---|---|---|---|
| SVM (HOG) | 0.826 / 0.790 / 0.808 | 0.906 / 0.902 / 0.904 | 0.809 / 0.848 / 0.828 |
| KNN (HOG) | 0.816 / 0.620 / 0.705 | 0.905 / 0.856 / 0.880 | 0.682 / 0.882 / 0.769 |
| CNN (RGB) | 0.818 / 0.862 / 0.839 | 0.919 / 0.902 / 0.910 | 0.876 / 0.844 / 0.860 |

### 12.3 Effect of preprocessing and edge information (ablation)

To see how preprocessing influences classification, the same SVM (C fixed at 10, no tuning) was trained on three different feature sets.

**Table 9. Ablation study (SVM, test set)**

| Feature set | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| HOG on grayscale image (no blur) | 0.8473 | 0.8480 | 0.8473 | 0.8474 |
| HOG on blurred grayscale image (**main pipeline**) | 0.8467 | 0.8470 | 0.8467 | 0.8466 |
| HOG on the binary Canny edge map | 0.8233 | 0.8223 | 0.8233 | 0.8226 |

![Figure 10. Effect of the feature pipeline on SVM accuracy.](../outputs/graphs/feature_ablation.png)

## 13. Accuracy and Confusion Matrix

**How to read a confusion matrix.** Each row is the *true* class and each column the *predicted* class. The numbers on the diagonal are correct classifications; every off-diagonal number is a specific mistake (for example row "airplane", column "bird" counts airplanes that were called birds). The right-hand panel of each figure divides each row by 500, so the diagonal shows the recall of the class.

**Table 10. Confusion matrices (rows = true class, columns = predicted class; 500 test images per class)**

| | SVM: airplane | SVM: automobile | SVM: bird | KNN: airplane | KNN: automobile | KNN: bird | CNN: airplane | CNN: automobile | CNN: bird |
|---|---|---|---|---|---|---|---|---|---|
| **True airplane** | 395 | 29 | 76 | 310 | 27 | 163 | 431 | 23 | 46 |
| **True automobile** | 25 | 451 | 24 | 29 | 428 | 43 | 35 | 451 | 14 |
| **True bird** | 58 | 18 | 424 | 41 | 18 | 441 | 61 | 17 | 422 |

![Figure 11. Confusion matrix of the SVM (counts and row-normalised).](../outputs/confusion_matrices/confusion_matrix_svm.png)

![Figure 12. Confusion matrix of KNN.](../outputs/confusion_matrices/confusion_matrix_knn.png)

![Figure 13. Confusion matrix of the CNN.](../outputs/confusion_matrices/confusion_matrix_cnn.png)

![Figure 14. Random test images with true and predicted labels for the CNN (green = correct, red = wrong). Corresponding figures for the SVM and KNN are in outputs/images/.](../outputs/images/sample_predictions_cnn.png)

## 14. Discussion

**Which model performed best?** The CNN obtained the highest scores (accuracy 86.93 %), followed by the SVM (84.67 %) and KNN (78.60 %). The difference between CNN and SVM is 2.3 percentage points (34 images). With 1,500 test images the sampling uncertainty of an accuracy near 85 % is roughly ±1.8 percentage points (95 % normal approximation, computed by us from the binomial formula, not by the program), and we ran each model only once, so **the advantage of the CNN over the SVM is small and we cannot claim it is statistically significant**; a paired test (for example McNemar's test) or repeated runs with different seeds would be needed. The 6–8 point gap between KNN and the other two models is larger than this uncertainty and is more convincing.

**Why did the models differ?** The following explanations are consistent with the observations but were not isolated by dedicated experiments, so they should be read as interpretations. (1) *CNN versus HOG models:* the CNN learns filters tuned to this particular task and also uses colour, whereas HOG on a grayscale image discards colour completely; colour is informative here (blue sky for airplanes, green or brown surroundings for many birds). (2) *SVM versus KNN:* the SVM learns a global decision boundary with a margin and uses all training images to define it, while KNN relies on raw distances in a 1,764-dimensional space, where distances between images become less discriminative; KNN consequently labelled 163 of the 500 airplanes as birds, and its bird precision (0.682) was the lowest score in the experiment. (3) The best hyper-parameters of both traditional models lay at the *edge* of the small grids that we searched (C = 10, k = 9), so larger values might have improved them slightly.

**Where were the errors?** For every model the most frequent confusion was between *airplane* and *bird*: 134 of 1,500 test images for the SVM, 204 for KNN and 107 for the CNN were mistakes between these two classes. Automobile was recognised best by all models (F1 between 0.88 and 0.91). A plausible reason is that automobiles are rigid objects with many straight edges and sharp corners, producing about 1.4–1.7 times as many Canny edge pixels as birds or airplanes (Section 9.1), while airplanes and birds are often small, smoothly outlined objects on a plain sky or similar background, which look alike at 32×32 resolution.

**How did preprocessing and edge information affect classification?** (1) Gaussian blur made no measurable difference: 84.73 % without blur versus 84.67 % with blur, which is a difference of a single test image. The HOG descriptor already smooths gradient information through its cell histograms and block normalisation, so extra blurring adds little, although it remains useful for the edge-detection figures where noise would otherwise dominate. (2) HOG computed on the *binary Canny edge map* reached 82.33 %, only 2.4 percentage points below HOG on the grayscale image, even though the edge map contains only black and white pixels and discards almost all intensity information. This shows that a large part of the discriminative information in these images is carried by the **position and direction of edges**, which supports the central idea of Lab 9. The remaining gap indicates that edge maps discard useful information such as smooth shading and gradient strength. (3) The edge detector comparison (Section 9.1) showed that Canny gives the cleanest outlines, Sobel the most informative graded strength and the Laplacian the noisiest response, in agreement with the theory in Section 6.

**Traditional machine learning versus deep learning in practice.** The HOG + SVM pipeline came within about two points of the CNN while needing no special hardware and being easy to inspect (Figure 5). However, the CNN needed no hand-designed features and could be improved further with more data or augmentation, whereas the quality of the HOG pipeline depends on choices made by the designer.

## 15. Limitations

1. **Small, simple scenario.** Only three classes, 4,500 training images and 32×32 pixel images were used. Results do not automatically transfer to all ten CIFAR-10 classes, to higher resolution images or to real-world conditions.
2. **Single run and single split.** Each model was trained once with one random seed and evaluated on one test set. We did not measure the variation between seeds, so small differences (such as CNN versus SVM) are not reliable.
3. **Ablation on the test set.** The ablation in Table 9 was evaluated on the test set and used a fixed C = 10 without tuning for each feature set. The main pipeline was chosen *before* this study, so the test set was not used to select the final model, but the ablation numbers should be treated as descriptive.
4. **Small hyper-parameter grids.** The best values (C = 10, k = 9) lie at the limit of the searched ranges; the HOG settings (cell size, orientations) and the CNN architecture were not tuned.
5. **Unequal training data.** The CNN was trained on 3,825 images (85 % of the training set, the rest being used for validation), the SVM and KNN on all 4,500.
6. **No data augmentation, no regularisation search for the CNN**, which over-fitted after about 7–11 epochs.
7. **Data source.** The reported results were obtained from a JPEG copy of CIFAR-10 (Section 7). Using the official lossless files via Keras may change the numbers slightly.
8. **Edge thresholds.** Canny thresholds were set automatically with Otsu's method; other threshold rules (a median-based rule was tried first and gave visibly incomplete outlines on bright backgrounds) would produce different edge maps.
9. **Macro-averaged metrics on a balanced test set.** Because the test classes are equally sized, recall equals accuracy; on imbalanced data the metrics would differ and more care would be needed.

**Possible improvements:** use all ten classes and the full dataset; repeat experiments over several seeds and report mean ± standard deviation; use cross-validation or McNemar's test; widen the grids (larger C, larger k, other HOG parameters); add colour features to HOG; apply data augmentation (flips, shifts), batch normalisation or transfer learning with a pre-trained network; and evaluate on higher-resolution images where edge detectors are more reliable.

## 16. Conclusion

We implemented and compared three edge detectors (Canny, Sobel, Laplacian) and three classifiers on a three-class CIFAR-10 subset. Canny produced the cleanest edge maps, Sobel the most informative graded edge strengths and the Laplacian the noisiest results. A HOG + SVM pipeline reached 84.67 % test accuracy, KNN 78.60 % and a small CNN 86.93 %. A classifier using only the binary Canny edge map still reached 82.33 %, showing that edge structure carries most of the information needed to separate these classes, while Gaussian blurring did not change the SVM result. The most common mistake of all models was confusing airplanes with birds. The CNN's advantage over the SVM was small compared with the uncertainty of a single run, so the main practical conclusion is that, on small datasets, carefully designed edge-based features with a classical classifier are competitive with a basic CNN, while the CNN has more room for improvement with more data and augmentation. All results are reproducible with `python main.py` and the fixed random seed.

## References

Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 8*(6), 679–698.

Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297.

Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory, 13*(1), 21–27.

Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 1, 886–893.

Gonzalez, R. C., & Woods, R. E. (2018). *Digital image processing* (4th ed.). Pearson.

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press.

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*.

Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images* (Technical report). University of Toronto.

LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature, 521*, 436–444.

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324.

Marr, D., & Hildreth, E. (1980). Theory of edge detection. *Proceedings of the Royal Society of London, Series B, 207*, 187–217.

Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics, 9*(1), 62–66.

Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Sobel, I., & Feldman, G. (1968). *A 3×3 isotropic gradient operator for image processing*. Presented at the Stanford Artificial Intelligence Project (SAIL).

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*, 1929–1958.

van der Walt, S., Schönberger, J. L., Nunez-Iglesias, J., et al. (2014). scikit-image: Image processing in Python. *PeerJ, 2*, e453.

Abadi, M., Barham, P., Chen, J., et al. (2016). TensorFlow: A system for large-scale machine learning. *12th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, 265–283.

Bradski, G. (2000). The OpenCV library. *Dr. Dobb's Journal of Software Tools*.

YoongiKim. (n.d.). *CIFAR-10-images* [Data repository]. GitHub. https://github.com/YoongiKim/CIFAR-10-images (JPEG copy of CIFAR-10 used for the reported run).

*Before submission, please verify every reference against your own library or Google Scholar, adjust the citation style required by your instructor, and add any course textbook (Chapter 8) that your instructor expects you to cite.*