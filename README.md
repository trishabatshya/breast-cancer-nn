# **Breast Cancer Prediction : Fully Connected Neural Network**

A binary classification neural network built in **PyTorch** to predict whether a tumour is malignant or benign, trained on the [Wisconsin Breast Cancer Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).

**Test accuracy: 97.37%**

## **Overview**

The model is a two-layer fully connected (FC) neural network trained end-to-end on 30 clinical features extracted from digitised images of fine needle aspirates (FNA) of breast masses. Features describe characteristics of cell nuclei such as radius, texture, smoothness, and symmetry.

## **Architecture**

Input (30) → Linear(64) → ReLU → Linear(1) → Sigmoid → Output

| Layer | In | Out | Activation |
| ----- | ----- | ----- | ----- |
| fc1 | 30 | 64 | ReLU |
| fc2 | 64 | 1 | Sigmoid |

A single hidden layer of 64 neurons is sufficient here, since the dataset is small (569 samples, 30 features) and the decision boundary is relatively smooth.

## **Dataset**

* **Source:** `sklearn.datasets.load_breast_cancer`  
* **Samples:** 569 (455 train / 114 test)  
* **Features:** 30 numerical (mean, SE, worst of 10 cell nucleus measurements)  
* **Labels:** 0 \= Malignant, 1 \= Benign  
* **Preprocessing:** StandardScaler (fit on train, applied to test — no data leakage)

## **Training Details**

| Hyperparameter | Value |
| ----- | ----- |
| Epochs | 100 |
| Hidden size | 64 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | BCELoss |
| Hardware | NVIDIA T4 (Google Colab) |

## **Results**

| Split | Accuracy |
| ----- | ----- |
| Training set | 97.14% |
| **Test set** | **97.37%** |

The test accuracy slightly exceeding training accuracy indicates no overfitting, meaning the model generalises well despite its simplicity.

## **Setup & Usage**

### **Requirements**

pip install torch scikit-learn

### **Run**

Open Breast\_Cancer\_Prediction\_FC\_NN.ipynb in [Google Colab](https://colab.research.google.com/) and run all cells. The dataset is loaded automatically via scikit-learn — no external downloads needed.

## **Key Design Choices**

* **StandardScaler on train only** : the scaler is fit exclusively on training data and then applied to the test set, correctly preventing any information from the test set leaking into preprocessing.  
* **BCELoss \+ Sigmoid** : appropriate pairing for binary classification; Sigmoid squashes output to \[0,1\] and BCELoss measures the binary cross-entropy directly.  
* **ReLU hidden activation** : avoids the vanishing gradient problem that plagues Sigmoid/Tanh in hidden layers.  
* **No DataLoader** : the dataset fits entirely in GPU memory, so batching adds unnecessary complexity here; full-batch gradient descent keeps the code clean.

## **References**

* [Wisconsin Breast Cancer Dataset — UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+\(Diagnostic\))  
* [scikit-learn: load\_breast\_cancer](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)  
* [PyTorch Documentation](https://pytorch.org/docs/)

