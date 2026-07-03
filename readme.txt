1. Dataset Preparation
----------------------
The dataset consists of car images categorized by viewing angle. Images are organized in a
folder-based structure, where each subfolder name represents the class label.

Classes used:
- front
- frontleft
- frontright
- rear
- rearleft
- rearright
- unknown

The dataset is split into:
- Training set: Used for model learning
- Validation set: Used for performance evaluation
- Test set: Used only for inference

Images are resized to 224×224 pixels and normalized using rescaling (1./255).
Folder-based labeling is implemented using Keras `flow_from_directory`.
Validation data is loaded with `shuffle=False` to ensure correct metric computation.


2. Data Augmentation
--------------------
Data augmentation is applied only to the training set to improve model generalization to
real-world variations such as minor camera angle changes and scale differences.

Augmentation techniques used:
- Rotation range: ±10 degrees
- Zoom range: up to 10%
- Width shift range: 5%
- Height shift range: 5%

The following setup is used:
- Training generator: `ImageDataGenerator` with augmentation
- Validation generator: `ImageDataGenerator` with rescaling only

No augmentation is applied to validation or test data to avoid data leakage.


3. Annotation Consideration (VIA Tool)
--------------------------------------
The dataset also provides polygon-based annotations created using the VIA (VGG Image
Annotator) tool for multiple car parts.

These annotations were reviewed but intentionally not used for model training.

Reasoning:
- The task was framed as an image-level car viewpoint classification problem.
- Folder-based supervision is sufficient and appropriate for classification models.
- Object-level or polygon annotations are required primarily for detection or segmentation
  tasks, which were outside the scope of this assignment.

The assignment explicitly allows ignoring classes or annotations if they are not necessary.
Based on this, annotation usage was treated as optional and evaluated as part of problem
understanding rather than mandatory implementation.

Although not used for training, the existence of VIA annotations is acknowledged, and their
purpose and applicability are clearly understood.


4. Model Used
-------------
A transfer learning approach is adopted using a pre-trained convolutional neural network
backbone (MobileNetV2 , EfficientNet) initialized with ImageNet weights.

Model architecture:
- Pre-trained CNN backbone
- Global Average Pooling layer
- Fully connected dense layer
- Softmax output layer for multi-class classification

An additional "unknown" class is included to handle invalid or out-of-distribution images.


5. Training Parameters / Hyperparameters
----------------------------------------
Training configuration:
- Input image size: 224 × 224
- Batch size: 32
- Optimizer: Adam
- Loss function: Categorical Cross-Entropy
- Epochs: 20

Fine-tuning strategy:
- The majority of the backbone layers are frozen initially
- The last portion of the backbone layers is unfrozen to allow task-specific fine-tuning

Class imbalance handling:
- Class weights are computed dynamically from the training data
- Balanced class weighting is applied during training


6. Evaluation Strategy
----------------------
Model performance is evaluated on the validation set.
Metrics reported include validation accuracy and per-class F1 scores.

The test prediction script performs inference only and does not compute accuracy, ensuring
no test data leakage.

Some misclassifications are expected due to visual similarity between adjacent car view
classes and real-world distribution shift, which is handled using confidence-based prediction
and an explicit "unknown" class.


7. Notes
--------
Validation accuracy is reported to reflect model generalization.
Test images are kept strictly unseen during training and evaluation.
The modeling approach prioritizes correctness, robustness, and ethical evaluation over
overfitting or test-time tuning.


8. Installation and Execution
-----------------------------

Dependencies:
All required Python dependencies are listed in the `requirements.txt` file.

To install dependencies, run:
pip install -r requirements.txt

You can also use a virtual environment before installing dependencies.


8. Testing the results
---------------------
To run prediction on a single image:
How to run - for test prediction

python test_predict.py data/test_images/3.jpg

or 

 python test_predict.py data/test/5.jpg


Running Inference:
The trained model can be used for inference using the test prediction script.

The script loads the trained model, performs preprocessing, and outputs the predicted 
car view along with the confidence score.