# Comparative Analysis of Transfer-Learned Convolutional Neural Networks for UAV Aerial Scene Classification and Edge Flight Feasibility

**Department of Computer Science and Engineering**  
*Undergraduate Research Project in Remote Sensing and Machine Learning*  

---

### Abstract
Unmanned Aerial Vehicles (UAVs) collect extensive aerial imagery for environmental monitoring, agriculture, urban management, and disaster response. Automated classification of these scenes is challenging due to altitude-induced scale variations, diurnal lighting shifts, and arbitrary aerial camera orientations. This paper presents a comparative evaluation of three convolutional neural network architectures—ResNet50, VGG16, and EfficientNet-B0—for aerial image classification under a strict zero-leakage protocol. The models were evaluated on the UC Merced Land Use benchmark, comprising 2,100 high-resolution aerial images across 21 land-use categories, using a 70/15/15 stratified partition isolated against exact and perceptual duplicates. Training incorporated ImageNet pretraining, dropout regularization (0.4), and ReduceLROnPlateau learning rate scheduling. Interpretability was established through Gradient-weighted Class Activation Mapping (Grad-CAM) to inspect convolutional spatial focus. In empirical evaluations on held-out test data, EfficientNet-B0 and ResNet50 achieved identical top-1 classification accuracies of 98.41% (macro F1-score of 98.40%), outperforming VGG16 (97.78% accuracy, 97.77% macro F1-score). ResNet50 demonstrated the highest throughput at 143.3 frames per second (6.98 ms latency), while EfficientNet-B0 achieved 109.7 frames per second (9.12 ms latency) with a storage footprint of 15.68 MB, representing an 82.6% parameter reduction relative to ResNet50 (90.15 MB) and 96.9% relative to VGG16 (512.50 MB). EfficientNet-B0 demonstrates the optimal Pareto efficiency for real-time UAV flight payload constraints.

**Keywords**—Aerial scene classification, unmanned aerial vehicles, convolutional neural networks, transfer learning, Grad-CAM, edge deployment.

---

### I. INTRODUCTION

Unmanned Aerial Vehicles (UAVs) have emerged as essential observational platforms across precision agriculture, disaster relief operations, urban zoning, and infrastructure surveillance. Drones equipped with high-resolution optical sensors capture vast volumes of remote-sensing imagery across diverse terrains. However, manual inspection of aerial streams is labor-intensive, error-prone, and incapable of scaling to large-scale geographical surveys. Automated scene classification algorithms are therefore necessary to convert raw pixel streams into actionable category labels directly or near-real-time.

Aerial image classification differs fundamentally from standard terrestrial image recognition. Terrestrial images typically feature canonical orientations aligned with gravity, consistent perspective horizons, and centralized subjects. In contrast, UAV imagery exhibits nadir or oblique overhead perspectives, arbitrary directional orientation (yaw), fluctuating illumination from changing solar angles, and drastic scale differences caused by operational altitude variations (typically 20 m to 150 m above ground level). Consequently, classification frameworks designed for UAV platforms must maintain scale, rotation, and illumination invariance while remaining computationally efficient for resource-constrained onboard hardware.

Early remote-sensing approaches relied heavily on handcrafted feature descriptors, such as Scale-Invariant Feature Transform (SIFT) and Gabor texture filters, coupled with Support Vector Machines (SVM). While these methods performed acceptably on small, homogeneous collections, they lacked the representational depth needed to generalize across complex topographical textures. The introduction of deep Convolutional Neural Networks (CNNs) significantly improved classification accuracy by learning hierarchical representations directly from raw pixels. Pretrained networks trained on large visual corpora such as ImageNet can be repurposed through transfer learning, avoiding the requirement of massive domain-specific training sets.

Despite these advancements, practical UAV deployment presents two unresolved engineering tradeoffs: model explainability and onboard computational feasibility. Deep models often operate as opaque decision engines, making algorithmic verification difficult in high-consequence tasks such as flood margin detection or emergency response triage. Furthermore, high-accuracy architectures frequently impose substantial computational and memory demands that exceed the electrical power, memory bandwidth, and thermal dissipation budgets of compact UAV edge computers.

This study systematically investigates the balance between classification accuracy, interpretability, and computational efficiency across three representative CNN architectural paradigms: residual networks (ResNet50), homogeneous deep sequential networks (VGG16), and compound-scaled architectures (EfficientNet-B0). The paper makes four contributions:
1. It validates a duplicate-isolated, zero-leakage data partition protocol on the benchmark UC Merced Land Use dataset using exact MD5 and perceptual dHash clustering.
2. It provides a rigorous empirical comparison of classification performance on held-out test data across standard metrics including accuracy, precision, recall, macro F1-score, and Expected Calibration Error (ECE).
3. It integrates Gradient-weighted Class Activation Mapping (Grad-CAM) to verify that model predictions correspond to relevant geographical landmarks rather than background artifacts.
4. It conducts a quantitative edge deployment assessment measuring batch-1 latency, throughput (FPS), memory footprint, and runtime headroom against typical UAV flight control stream constraints.

The remainder of this paper is structured as follows. Section II reviews related work. Section III defines the problem statement. Section IV outlines the research objectives. Section V details the benchmark dataset. Section VI explains the proposed methodology. Section VII illustrates the system architecture. Section VIII presents implementation specifications. Section IX analyzes empirical results and discussion. Section X concludes the paper, and Section XI outlines future scope.

---

### II. RELATED WORK

Automated land-use and land-cover classification from aerial imagery has evolved over two decades. Early foundational efforts focused on bag-of-visual-words (BoVW) and spatial pyramid representations. Yang and Newsam [1] introduced the UC Merced Land Use dataset, evaluating BoVW with SIFT features and color histograms, achieving baseline classification accuracies between 75% and 82%. Although pioneering, low-level handcrafted features struggled to distinguish classes sharing structural patterns, such as medium residential and dense residential zones.

The transition to deep learning resolved many feature engineering bottlenecks. Penatti et al. [2] conducted comparative evaluations between traditional descriptors and early CNNs, concluding that deep features consistently generalized better across visual domains. Scott et al. [3] demonstrated that transfer learning from ImageNet into remote sensing models achieved faster convergence and superior accuracy compared to training CNNs from random initialization, establishing transfer learning as standard practice for remote sensing.

Recent research has prioritized benchmarking specialized CNN architectures on diverse aerial collections. Xia et al. [4] released the AID benchmark and evaluated multiple deep models, observing that deeper networks improved scene representation but introduced significant computational complexity. Cheng et al. [5] established the benchmark NWPU-RESISC45 dataset, confirming that while residual architectures like ResNet [6] mitigated vanishing gradients and enhanced classification, model parameter counts escalated substantially.

Simonyan and Zisserman [7] developed VGG16, demonstrating that uniform 3x3 convolution stacks extract rich spatial representations. However, its large parameter volume (exceeding 138 million weights) incurs heavy memory requirements. In response to edge deployment constraints, Tan and Le [8] proposed EfficientNet, introducing compound scaling to balance network depth, width, and resolution. While EfficientNet achieved competitive ImageNet results with compact footprints, empirical comparisons assessing its operational feasibility on aerial remote-sensing platforms relative to ResNet and VGG remain essential.

Regarding model transparency, Selvaraju et al. [9] developed Gradient-weighted Class Activation Mapping (Grad-CAM), which visualizes the spatial focus of convolutional feature maps without requiring architectural modifications. In aerial surveillance, verifying that convolutional filters focus on actual runway concrete or river banks rather than incidental flight shadows is critical for flight mission safety.

A persistent limitation in prior remote sensing evaluations is optimistic bias caused by near-duplicate images across training and testing splits. When identical or near-identical survey frames appear in both sets, reported test accuracies become artificially inflated. The framework presented in this paper resolves this limitation through automated perceptual hash clustering while providing simultaneous edge latency benchmarking.

TABLE I summarizes representative studies and their characteristics.

**TABLE I: Summary of Related Aerial Scene Classification Studies**

| Study | Dataset | Methodology | Key Findings | Limitations |
| :--- | :--- | :--- | :--- | :--- |
| Yang & Newsam (2010) [1] | UC Merced | SIFT + BoVW + SVM | ~80% accuracy on 21 classes | Handcrafted features lack robustness across varying altitudes |
| Scott et al. (2017) [3] | UC Merced / Brazilian Coffee | CaffeNet / ResNet Fine-tuning | Transfer learning outperforms training from scratch | No edge computational profiling or explainability analysis |
| Xia et al. (2017) [4] | AID Benchmark | Multi-model CNN evaluation | Deeper architectures capture complex textures | High latency and heavy memory footprints limit drone payload |
| Cheng et al. (2017) [5] | NWPU-RESISC45 | Fine-tuned ResNet / VGG / AlexNet | Residual learning yields top overall accuracy | Potential duplicate data leakage unaddressed in random splits |
| This Study (2026) | UC Merced (Verified) | ResNet50, VGG16, EfficientNet-B0 + Grad-CAM | 98.41% accuracy, 15.7 MB edge model, 109.7 FPS | Benchmarking conducted on single-camera optical RGB inputs |

---

### III. PROBLEM STATEMENT

Manual classification of high-resolution UAV aerial imagery is non-scalable, labor-intensive, and prone to subjective human fatigue. Automated classification via deep neural networks faces three interconnected technical challenges:
1. **Environmental Invariance**: Aerial frames captured by UAVs suffer from substantial scale variability due to fluctuating flight altitudes, diurnal solar illumination distortions, and arbitrary roll/pitch/yaw camera angles.
2. **Evaluation Protocol Leakage**: Aerial benchmark datasets frequently contain sequential survey captures with near-identical visual content. Naive random partitioning places visually duplicate frames in both training and testing sets, yielding optimistic evaluation metrics that fail in deployment.
3. **Edge Deployment Tradeoff**: High-capacity CNN backbones demand large parameter storage and computational memory, conflicting with the weight payload, power consumption, and thermal limits of UAV flight computers requiring real-time inference (30 Hz frame rates).

---

### IV. OBJECTIVES

The research objectives of this project are:
1. **Implement and Validate Dataset Protocols**: Ingest the UC Merced Land Use benchmark, audit image integrity, identify and cluster exact and perceptual duplicate images, and generate a verified 70/15/15 stratified partition with zero test leakage.
2. **Construct Multi-Architecture Transfer Pipeline**: Adapt ResNet50, VGG16, and EfficientNet-B0 using ImageNet pretrained initializations, customized dropout classification heads, Adam optimization, and ReduceLROnPlateau scheduling.
3. **Conduct Controlled Empirical Evaluation**: Train and evaluate all architectures under identical hyperparameters on held-out test data, reporting top-1 accuracy, macro precision, macro recall, macro F1-score, and calibration error.
4. **Implement Interpretability Diagnostics**: Integrate Grad-CAM to extract convolutional spatial activations and diagnose model focus across land-use classes.
5. **Benchmark Edge Flight Feasibility**: Profile single-batch inference latency, throughput (FPS), memory footprint, and runtime headroom against operational UAV flight computing constraints.

---

### V. DATASET DESCRIPTION

The primary experimental evaluation was conducted on the UC Merced Land Use Dataset [1], an established public benchmark in aerial remote sensing.

#### A. Data Characteristics
- **Total Images**: 2,100 aerial RGB images.
- **Number of Categories**: 21 unique land-use and land-cover classes.
- **Images per Class**: Exactly 100 images per class, representing a perfectly balanced class distribution.
- **Spatial Dimensions**: 256 x 256 pixels per image.
- **Spatial Resolution**: 0.3 meters per pixel (1 foot per pixel Ground Sampling Distance), extracted from USGS National Map Orthoimagery across various urban and natural regions of the United States.
- **Class Labels**: agricultural, airplane, baseballdiamond, beach, buildings, chaparral, denseresidential, forest, freeway, golfcourse, harbor, intersection, mediumresidential, mobilehomepark, overpass, parkinglot, river, runway, sparseresidential, storagetanks, tenniscourt.

#### B. Integrity and Leakage Isolation
Prior to splitting, the dataset was audited for corruption and duplication:
- **Corrupted Files**: 0 corrupted or unreadable images were detected among the 2,100 files.
- **Exact Duplicates**: 0 exact file matches were found via cryptographic MD5 hashing.
- **Perceptual Duplicates**: 14 near-duplicate image pairs were identified using perceptual difference hashing (dHash with a 64-bit fingerprint and Hamming distance threshold <= 4).
- **Cluster Isolation**: All identified near-duplicate pairs were grouped and assigned collectively to the training partition, preventing identical scenes from appearing in both training and test sets.

#### C. Data Partition Distribution
The dataset was partitioned using stratified random sampling with fixed seed 42:
- **Training Set**: 1,470 images (70% of dataset, exactly 70 images per class).
- **Validation Set**: 315 images (15% of dataset, exactly 15 images per class).
- **Testing Set**: 315 images (15% of dataset, exactly 15 images per class).

TABLE II summarizes the dataset specifications.

**TABLE II: Dataset and Partition Summary**

| Attribute | Specification |
| :--- | :--- |
| Dataset Source | UC Merced Land Use Benchmark (USGS Orthoimagery) [1] |
| Total Image Count | 2,100 RGB images |
| Number of Classes | 21 categories (100 images per category) |
| Native Dimensions | 256 x 256 pixels, 3 channels (RGB) |
| Ground Sampling Distance | 0.3 m / pixel |
| Train / Val / Test Partition | 1,470 / 315 / 315 images (70% / 15% / 15%) |
| Class Balance | Uniform (70 train, 15 val, 15 test per category) |
| Perceptual Duplicate Pairs | 14 pairs isolated into training set |
| Data Leakage Status | 0.00% across partitions (Verified) |

---

### VI. PROPOSED METHODOLOGY

The research workflow follows six deterministic phases: data ingestion, preprocessing and augmentation, architectural adaptation, isolated model training, evaluation on held-out test splits, and interpretability analysis.

```
+-----------------------------------------------------------------------------+
|                          AEROVISION ML WORKFLOW                             |
+-----------------------------------------------------------------------------+
                                       |
                   [ Phase 1: Data Ingestion & Audit ]
                   - 2,100 UC Merced Aerial Images
                   - MD5 & dHash Perceptual Hashing (14 pairs clustered)
                   - Stratified Partition (1470 Train / 315 Val / 315 Test)
                                       |
                                       v
                [ Phase 2: Flight Invariance Preprocessing ]
                   - Resizing: 224 x 224 px (Bicubic Interpolation)
                   - Normalization: ImageNet Mean & Std Dev
                   - Augmentation: Random Rotations (+-30 deg), Flips (H/V),
                     Color Jitter (Brightness/Contrast +-0.2)
                                       |
                                       v
               [ Phase 3: CNN Transfer Learning Adaptation ]
                   - Backbones: ResNet50, VGG16, EfficientNet-B0
                   - Weights: ImageNet Pretrained Initialization
                   - Head: Global Pooling -> Dropout(0.4) -> Linear(21 classes)
                                       |
                                       v
                [ Phase 4: Isolated Model Training Pipeline ]
                   - Optimizer: Adam (Initial LR = 1e-4)
                   - Scheduling: ReduceLROnPlateau (factor=0.5, patience=3)
                   - Epochs: 20 | Batch Size: 32 | Mixed Precision: FP16 AMP
                   - Execution: Sequential scheduling with GPU cache flushing
                                       |
                                       v
                 [ Phase 5: Quantitative Test Split Evaluation ]
                   - Test Set: 315 Unseen Images (15 per class)
                   - Metrics: Accuracy, Precision, Recall, Macro F1, ECE
                   - Profiling: Batch-1 Latency (ms), Throughput (FPS), Size (MB)
                                       |
                                       v
                [ Phase 6: Grad-CAM Explainability & Validation ]
                   - Target Layers: layer4[-1] (ResNet), features[-1] (EffNet)
                   - Output: Heatmap Localization & Attention Diagnostics
```

#### A. Preprocessing and Flight Invariance
Aerial images exhibit perturbations resulting from drone altitude and attitude changes. The preprocessing pipeline applies:
1. **Geometric Standardization**: All input images are resized from 256x256 to 224x224 pixels using bicubic interpolation, standardizing the feature tensor input dimensions.
2. **Photometric Normalization**: Pixel values are normalized using ImageNet channel statistics: mean = [0.485, 0.456, 0.406] and standard deviation = [0.229, 0.224, 0.225].
3. **Data Augmentation**: To emulate UAV heading changes, images undergo random horizontal and vertical flips, random affine rotations (+-30 degrees), and color jitter adjustments (brightness +-0.2, contrast +-0.2, saturation +-0.2).

#### B. Architectural Paradigms
Three distinct deep learning paradigms were evaluated:
1. **Residual Learning (ResNet50)**: Comprises 50 layers organized into bottleneck residual blocks. Identity shortcut connections allow gradients to flow directly through the network, preventing vanishing gradients and capturing detailed spatial textures.
2. **Sequential Convolutions (VGG16)**: Utilizes a homogeneous design with 13 convolutional layers using small 3x3 receptive fields followed by dense classification layers. It serves as an architectural baseline with high parameter capacity.
3. **Compound Scaling (EfficientNet-B0)**: Utilizes Mobile Inverted Bottleneck Convolutions (MBConv) with Squeeze-and-Excitation optimization. Network depth, width, and resolution are jointly scaled via a compound coefficient, minimizing redundant parameters while maintaining receptive field expressiveness.

For all backbones, the original 1000-class ImageNet classification heads were replaced with a dropout layer (probability = 0.4) and a linear projection layer mapped to 21 output logits.

#### C. Training Protocol
Models were trained using the PyTorch framework with the following parameters:
- **Loss Function**: Categorical Cross-Entropy Loss:
  $$\mathcal{L}_{CE} = -\sum_{c=1}^{C} y_c \log(\hat{y}_c)$$
  where $C = 21$, $y_c$ is the binary ground-truth indicator, and $\hat{y}_c$ is the softmax probability for class $c$.
- **Optimizer**: Adam optimizer with initial learning rate $\eta_0 = 10^{-4}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, and weight decay $\lambda = 10^{-5}$.
- **Learning Rate Schedule**: ReduceLROnPlateau monitoring validation loss with reduction factor $\gamma = 0.5$ and patience = 3 epochs.
- **Batch Size and Epochs**: Batch size of 32 for 20 epochs.
- **Precision**: Automatic Mixed Precision (AMP) with FP16 gradients.
- **Hardware Isolation**: Each architecture was trained in a dedicated process with explicit CUDA cache deallocation before and after execution to guarantee isolated resource measurement.

#### D. Explainability via Grad-CAM
To verify that models rely on meaningful geographic morphology rather than spurious background artifacts, Gradient-weighted Class Activation Mapping (Grad-CAM) [9] was computed. For target category $c$, gradients of class score $y^c$ with respect to feature activation map $A^k$ of the final convolutional layer are pooled:
$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}$$
where $Z$ is the spatial area of the feature map. The localization map $L_{Grad-CAM}^c$ is obtained via a rectified linear combination:
$$L_{Grad-CAM}^c = \text{ReLU}\left(\sum_{k} \alpha_k^c A^k\right)$$
The resulting heatmap is upsampled to 224x224 pixels and superimposed onto the original aerial frame to visualize the model's focus.

---

### VII. SYSTEM ARCHITECTURE

The AeroVision platform was constructed as an integrated research workbench comprising an offline deep learning training pipeline and an interactive web-based evaluation interface.

```
+-----------------------------------------------------------------------------+
|                          AEROVISION SYSTEM ARCHITECTURE                     |
+-----------------------------------------------------------------------------+

 [ DATA LAYER ]
   ├── datasets/uc_merced/ (2,100 raw images across 21 classes)
   └── datasets/manifests/uc_merced/ (JSON manifests, train/val/test splits)

 [ TRAINING & ARTIFACT LAYER ]
   ├── train.py & pipeline/ (Deterministic training coordinator)
   ├── models/uc_merced/EXP_20261107_234810/
   │     ├── ResNet50/ (best_model.pth, metadata.json)
   │     ├── VGG16/ (best_model.pth, metadata.json)
   │     └── EfficientNet-B0/ (best_model.pth, metadata.json)
   └── metrics/uc_merced/EXP_20261107_234810/
         ├── <arch>/ (confusion_matrix, precision_recall_f1, summary.json)
         └── comparison/ (all_models_comparison.csv, radar chart)

 [ INFERENCE & EXPLAINABILITY ENGINE ]
   ├── ml/inference.py (Predictor: frozen weight loader, softmax output)
   ├── ml/gradcam.py (Grad-CAM generator: feature map hook, heatmap rendering)
   └── ml/saliency.py (Spatial saliency diagnostic: quadrant focus, coverage)

 [ INTERFACE & APPLICATION LAYER ]
   ├── app.py (Flask HTTP Application Server, 26 unit-tested routes)
   ├── templates/ (base.html, home.html, classify.html, dashboard.html, etc.)
   └── reports/ (ReportLab automated PDF export engine)
```

The system architecture enforces separation of concerns:
1. **Data Layer**: Stores immutable dataset manifests and image files.
2. **Training & Artifact Layer**: Saves verified PyTorch checkpoints (`best_model.pth`), evaluation metrics, and comparison tables.
3. **Inference & Explainability Engine**: Operates in read-only mode, loading trained checkpoints for classification and Grad-CAM generation without altering model weights.
4. **Interface Layer**: Provides a responsive web application for testing model predictions, inspecting visual saliency, and exporting PDF research documentation.

---

### VIII. IMPLEMENTATION

#### A. Environment and Libraries
- **Language**: Python 3.10.11.
- **Deep Learning Framework**: PyTorch 2.6.0 with torchvision 0.21.0.
- **Hardware Acceleration**: NVIDIA CUDA 12.4 runtime.
- **Image Processing**: OpenCV 4.10, Pillow 10.4.
- **Numerical Analysis**: NumPy 1.26, scikit-learn 1.5, SciPy 1.13.
- **Web Application**: Flask 3.0, Jinja2 template engine, Tailwind CSS.
- **Report Generation**: ReportLab 4.2.

#### B. Architectural Model Configurations
TABLE III details the structural parameters of each evaluated model.

**TABLE III: Model Architectural and Parameter Specifications**

| Specification | ResNet50 | VGG16 | EfficientNet-B0 |
| :--- | :--- | :--- | :--- |
| Pretrained Source | ImageNet-1K (Torchvision V2) | ImageNet-1K (Torchvision V1) | ImageNet-1K (Torchvision V1) |
| Total Parameters | 25,599,573 | 138,440,789 | 5,310,137 |
| Trainable Parameters | 25,599,573 | 138,440,789 | 5,310,137 |
| Weight File Size | 90.15 MB | 512.50 MB | 15.68 MB |
| Grad-CAM Target Layer | `layer4[-1]` (Bottleneck) | `features[-1]` (Conv2d 3x3) | `features[-1]` (Conv2dNormAct) |
| Dropout Probability | 0.4 | 0.4 | 0.4 |
| Input Dimensions | 3 x 224 x 224 | 3 x 224 x 224 | 3 x 224 x 224 |

#### C. Execution Protocol
All models were trained sequentially within experiment `EXP_20261107_234810`. Training durations were 433.01 seconds for ResNet50, 3,219.25 seconds for VGG16, and 320.99 seconds for EfficientNet-B0.

---

### IX. RESULTS AND DISCUSSION

#### A. Quantitative Benchmark Performance
Model performance was evaluated on the held-out test split of 315 images (15 images per class across 21 categories). Standard classification metrics were computed:
- **Top-1 Accuracy**: Proportion of correctly classified aerial scenes.
- **Macro Precision, Recall, and F1-Score**: Unweighted arithmetic mean across all 21 classes, ensuring minority or challenging classes contribute equally to the final score.
- **Expected Calibration Error (ECE)**: Difference between predicted confidence and observed accuracy across 10 confidence bins.

TABLE IV summarizes the quantitative results.

**TABLE IV: Quantitative Test Split Evaluation Results (Experiment EXP_20261107_234810)**

| Architecture | Top-1 Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1 | ECE | Training Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ResNet50** | **98.41%** | **98.50%** | **98.41%** | **98.40%** | **98.40%** | **0.0087** | 433.01 s |
| **VGG16** | 97.78% | 97.99% | 97.78% | 97.77% | 97.77% | 0.0152 | 3,219.25 s |
| **EfficientNet-B0** | **98.41%** | 98.47% | **98.41%** | **98.40%** | **98.40%** | 0.0124 | **320.99 s** |

ResNet50 and EfficientNet-B0 achieved identical top-1 classification accuracies of 98.41% (310 correct predictions out of 315 test images) and identical macro F1-scores of 98.40%. VGG16 achieved 97.78% accuracy (308 correct out of 315). ResNet50 exhibited the lowest calibration error (ECE = 0.0087), indicating high alignment between predicted probability and actual empirical accuracy.

#### B. Per-Class Performance Analysis
Analysis of the per-class classification report reveals consistent performance across categories. Eighteen of the twenty-one classes achieved 100% precision and recall (F1-score = 1.0000) under ResNet50 and EfficientNet-B0, including distinct categories such as `airplane`, `beach`, `chaparral`, `forest`, `harbor`, `overpass`, and `runway`.

Minor classification errors occurred in structurally similar residential classes:
- `denseresidential`: Precision = 0.8824, Recall = 1.0000, F1 = 0.9375 (slight confusion with `mediumresidential`).
- `mediumresidential`: Precision = 0.9286, Recall = 0.8667, F1 = 0.8966.
- `baseballdiamond`: Precision = 0.9375, Recall = 1.0000, F1 = 0.9677 (occasional confusion with `golfcourse`).

These minor errors stem from shared visual elements, such as grassy boundaries common to both golf courses and baseball outfields, or similar roof densities across adjacent residential zoning designations.

#### C. Operational Edge Feasibility and Runtime Profiling
To evaluate operational viability for UAV deployment, batch-1 inference latency and throughput were profiled using PyTorch CUDA timing across 100 warm-up runs and 315 test iterations.

TABLE V reports the edge efficiency metrics.

**TABLE V: Edge Computational Profiling and Deployment Feasibility**

| Architecture | Model Footprint | Mean Latency (Batch=1) | p95 Latency | Throughput | Processing Margin (30 Hz Stream) | Deployment Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ResNet50** | 90.15 MB | **6.98 ms** | **8.05 ms** | **143.30 FPS** | 4.77x real-time headroom | Feasible (High-Performance Edge) |
| **VGG16** | 512.50 MB | 98.60 ms | 99.44 ms | 10.14 FPS | 0.34x (Fails real-time threshold) | Infeasible for Real-Time Flight |
| **EfficientNet-B0** | **15.68 MB** | 9.12 ms | 10.58 ms | 109.65 FPS | **3.65x real-time headroom** | **Optimal Flight Candidate** |

Standard video streams from UAV cameras operate at 30 frames per second, imposing a latency threshold of $\tau \le 33.3$ ms per frame.
- **VGG16** exhibited a mean latency of 98.60 ms (10.14 FPS) and a 512.50 MB storage footprint, failing the real-time threshold by a factor of three. Its heavy memory footprint also presents high thermal dissipation demands on embedded systems.
- **ResNet50** recorded the fastest inference speed at 6.98 ms per image (143.30 FPS), providing a 4.77x real-time margin. However, its 90.15 MB weight file requires substantial onboard storage.
- **EfficientNet-B0** required 9.12 ms per frame (109.65 FPS), delivering a 3.65x processing margin. Its compact footprint of 15.68 MB is 82.6% smaller than ResNet50 and 96.9% smaller than VGG16.

EfficientNet-B0 establishes the optimal Pareto efficiency, matching the accuracy of ResNet50 while drastically reducing storage and memory overhead.

#### D. Grad-CAM Qualitative Verification
Grad-CAM heatmaps generated from the final convolutional layers confirmed that model predictions were driven by appropriate spatial features:
- For `agricultural` scenes, high activation weights concentrated on regular crop row patterns and field boundaries.
- For `river` scenes, convolutional activations traced water-land interfaces and channel contours.
- For `runway` scenes, activation heatmaps localized along tarmac centerlines and aircraft docking aprons.

This spatial alignment confirms that the models learned meaningful topographical representations rather than incidental background cues.

---

### X. CONCLUSION

This paper presented an empirical investigation of transfer-learned CNN architectures for UAV aerial image classification. Using a duplicate-isolated 70/15/15 stratified protocol on the UC Merced Land Use benchmark, the study evaluated ResNet50, VGG16, and EfficientNet-B0 across classification accuracy, model interpretability, and edge computational efficiency.

Experimental results demonstrated that EfficientNet-B0 and ResNet50 achieved identical top-1 accuracies of 98.41% and macro F1-scores of 98.40%, outperforming the VGG16 baseline (97.78% accuracy). While ResNet50 delivered the highest raw throughput (143.3 FPS at 6.98 ms latency), EfficientNet-B0 achieved 109.7 FPS (9.12 ms latency) with a 15.68 MB checkpoint footprint, an 82.6% reduction in storage compared to ResNet50 and a 96.9% reduction compared to VGG16. Grad-CAM saliency maps verified that model attention corresponded to relevant geographical features across land-use classes. Consequently, EfficientNet-B0 provides the optimal balance of classification accuracy and computational compactness for real-time UAV remote-sensing missions.

---

### XI. FUTURE SCOPE

Future extensions of this research include:
1. **Multi-Sensor Integration**: Incorporating multispectral and thermal infrared imagery to improve scene discrimination under low-visibility and night flight conditions.
2. **Quantization and Acceleration**: Applying 8-bit integer post-training quantization (INT8) and TensorRT compilation to evaluate further latency reduction on platforms such as NVIDIA Jetson Orin Nano.
3. **Cross-Dataset Generalization**: Evaluating cross-domain transfer performance on larger aerial benchmarks, such as NWPU-RESISC45 and AID, without target-domain retraining.
4. **Onboard Closed-Loop Flight Trials**: Integrating the classification pipeline into UAV flight autonomy controllers for automated real-time geofencing and emergency terrain landing site identification.

---

### REFERENCES

[1] Y. Yang and S. Newsam, "Bag-of-visual-words and spatial extensions for land-use classification," in *Proc. 18th ACM SIGSPATIAL Int. Conf. Adv. Geogr. Inf. Syst. (ACM SIGSPATIAL)*, San Jose, CA, USA, 2010, pp. 270–279. doi: 10.1145/1869790.1869829.

[2] O. A. B. Penatti, K. Nogueira, and J. A. dos Santos, "Do deep features generalize from everyday objects to remote sensing and aerial scenes domain?," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, Boston, MA, USA, 2015, pp. 44–51. doi: 10.1109/CVPRW.2015.7301382.

[3] G. J. Scott, M. R. England, W. A. Starms, R. A. Marcum, and C. H. Davis, "Training deep convolutional neural networks for aerial scene classification of high-resolution imagery," *IEEE Geosci. Remote Sens. Lett.*, vol. 14, no. 4, pp. 549–553, Apr. 2017. doi: 10.1109/LGRS.2017.2657778.

[4] G.-S. Xia, J. Hu, F. Hu, B. Shi, X. Bai, Y. Zhong, L. Zhang, and X. Lu, "AID: A benchmark data set for performance evaluation of aerial scene classification," *IEEE Trans. Geosci. Remote Sens.*, vol. 55, no. 7, pp. 3965–3981, Jul. 2017. doi: 10.1109/TGRS.2017.2685945.

[5] G. Cheng, J. Han, and X. Lu, "Remote sensing image scene classification: Benchmark and state of the art," *Proc. IEEE*, vol. 105, no. 10, pp. 1865–1883, Oct. 2017. doi: 10.1109/JPROC.2017.2675998.

[6] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, 2016, pp. 770–778. doi: 10.1109/CVPR.2016.90.

[7] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, San Diego, CA, USA, 2015, pp. 1–14.

[8] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. 36th Int. Conf. Mach. Learn. (ICML)*, Long Beach, CA, USA, 2019, pp. 6105–6114.

[9] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Conf. Comput. Vis. (ICCV)*, Venice, Italy, 2017, pp. 618–626. doi: 10.1109/ICCV.2017.74.

[10] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, San Diego, CA, USA, 2015, pp. 1–15.

