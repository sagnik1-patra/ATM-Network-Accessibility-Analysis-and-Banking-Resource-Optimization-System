# 🏧 ATM Network Accessibility Analysis and Banking Resource Optimization System

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-TensorFlow-red)
![AIS](https://img.shields.io/badge/Optimization-AIS-green)
![PSO](https://img.shields.io/badge/Optimization-PSO-purple)
![Status](https://img.shields.io/badge/Status-Experimental-blue)

## 📌 Project Overview

The ATM Network Accessibility Analysis and Banking Resource Optimization System is an intelligent machine learning and computational intelligence project designed to analyze ATM distribution, classify banking infrastructure coverage, identify potential infrastructure gaps, and optimize simulated ATM resource allocation.

The system utilizes historical ATM centre data to analyze bank-wise and location-wise ATM availability. Machine learning and deep learning algorithms are implemented to classify locations into different coverage categories.

Advanced optimization techniques, including Artificial Immune System (AIS) and Particle Swarm Optimization (PSO), are incorporated to optimize model hyperparameters and investigate efficient banking infrastructure allocation strategies.

The project combines data analytics, predictive modelling, bio-inspired optimization, and resource management within a unified analytical framework.

---

## 🎯 Project Objectives

- Analyze historical ATM network distribution.
- Identify locations with low, medium, and high ATM coverage.
- Evaluate bank-wise ATM infrastructure availability.
- Perform intelligent ATM coverage classification.
- Analyze banking infrastructure concentration and diversity.
- Implement machine learning and deep learning models.
- Optimize model hyperparameters using Artificial Immune System.
- Optimize classification models using Particle Swarm Optimization.
- Compare baseline, AIS, and PSO model performance.
- Simulate efficient ATM resource allocation.
- Generate automated analytical reports and visualizations.
- Support data-driven banking infrastructure planning.

---

## 📊 Project Visualization

### Model Accuracy Comparison

The following visualization presents the classification accuracy of the implemented machine learning and deep learning models on the held-out testing dataset.

![Model Accuracy Graph](accuracy_graph.png)

The accuracy graph provides a comparative representation of model performance and helps identify differences between classification algorithms.

The reported accuracy values are calculated from model predictions rather than manually assigned performance scores.

---

## 📂 Dataset Information

**Dataset Name:** `list_of_atm_centres_2017_18.csv`

**Domain:** Banking and Financial Infrastructure

**Dataset Period:** 2017–2018

**Dataset Type:** Structured CSV Data

The dataset contains historical information regarding banking institutions and their listed ATM centre locations.

### Dataset Attributes

| Attribute | Description |
|-----------|-------------|
| S.No | Serial number of the record |
| Name of the Bank | Name of the banking institution |
| Location of its ATM Centres | Listed locations of ATM centres |

Multiple ATM locations associated with individual banks are extracted and transformed into separate analytical records during preprocessing.

### Data Preprocessing

The preprocessing pipeline includes:

- Missing value handling
- Column name standardization
- ATM location extraction
- Bank name normalization
- Location name normalization
- Duplicate record handling
- Explicit branch count extraction
- Location-wise data aggregation
- Bank-wise data aggregation
- Feature engineering
- Feature scaling
- Coverage label generation
- Training and testing dataset separation

---

## ⚙️ Feature Engineering

The system generates analytical features from the original ATM centre listings.

| Feature | Description |
|---------|-------------|
| Total_ATMs | Estimated total ATM count at a location |
| Unique_Banks | Number of distinct banks operating at a location |
| Maximum_Bank_ATMs | Maximum estimated ATM count belonging to one bank |
| ATM_Per_Bank | Average ATM count per bank |
| Bank_Diversity | Proportion of represented banking institutions |
| Bank_Concentration | Concentration of ATM infrastructure |
| Coverage_Score | Weighted ATM infrastructure coverage score |
| Coverage_Class | Rule-based numerical coverage category |
| Coverage_Label | Human-readable coverage category |
| ATM_Cluster | Cluster assigned through K-Means |
| Expansion_Priority | Heuristic infrastructure expansion priority |

### Coverage Score

The coverage score is calculated using:

$$
CoverageScore = 0.6A + 0.4B
$$

Where:

- A represents the estimated total number of ATMs.
- B represents the number of unique banking institutions.

### Bank Diversity

$$
BankDiversity = \frac{UniqueBanks}{TotalBanks}
$$

### Bank Concentration

$$
BankConcentration = \frac{MaximumBankATMs}{TotalATMs}
$$

### Expansion Priority

$$
ExpansionPriority = \frac{1}{1 + TotalATMs}
$$

Locations with fewer listed ATMs receive higher heuristic expansion investigation priorities.

---

## 🏷️ ATM Coverage Classification

The system categorizes ATM locations using predefined infrastructure coverage thresholds.

| Class | Coverage Category | Estimated ATM Count |
|-------|-------------------|---------------------|
| 0 | Low Coverage | 1 ATM |
| 1 | Medium Coverage | 2–3 ATMs |
| 2 | High Coverage | 4 or more ATMs |

### Low Coverage

Locations with limited listed ATM infrastructure that may require further investigation for potential expansion.

### Medium Coverage

Locations with moderate listed ATM availability that may require periodic infrastructure assessment.

### High Coverage

Locations with comparatively higher listed ATM availability that may require maintenance and monitoring.

These categories represent historical listed ATM availability rather than independently measured geographical accessibility or customer demand.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Historical ATM Dataset] --> B[Data Preprocessing]
    B --> C[ATM Location Extraction]
    C --> D[Feature Engineering]
    D --> E[Coverage Classification]
    E --> F[Training and Testing Split]
    F --> G[Machine Learning Models]
    F --> H[Artificial Neural Network]
    F --> I[Artificial Immune System]
    F --> J[Particle Swarm Optimization]
    G --> K[Model Evaluation]
    H --> K
    I --> K
    J --> K
    D --> L[Resource Allocation Simulation]
    I --> L
    J --> L
    K --> M[Performance Comparison]
    L --> N[Infrastructure Recommendations]
    M --> O[Reports and Visualizations]
    N --> O
    O --> P[Model and Configuration Files]
```

---

## 🤖 Machine Learning Algorithms

### 1. Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to perform ATM coverage classification.

#### Applications

- ATM coverage prediction
- Feature importance analysis
- Banking infrastructure classification
- Nonlinear pattern recognition
- Hyperparameter optimization

The baseline Random Forest model serves as the default deployment classifier.

### 2. Decision Tree Classifier

Decision Tree uses hierarchical decision rules to classify ATM locations based on infrastructure-related features.

#### Applications

- Rule-based classification
- Coverage pattern identification
- Interpretable decision-making
- Infrastructure category prediction

### 3. Logistic Regression

Logistic Regression provides a statistical classification approach for predicting ATM coverage categories.

#### Applications

- Multiclass classification
- Statistical pattern analysis
- Baseline performance evaluation
- Comparative model analysis

### 4. Artificial Neural Network

The Artificial Neural Network uses multiple fully connected layers to learn relationships between banking infrastructure features and coverage categories.

#### ANN Architecture

```text
Input Layer
     |
Dense Layer - 32 Neurons
     |
Dropout Layer
     |
Dense Layer - 16 Neurons
     |
Dense Layer - 8 Neurons
     |
Output Layer - 3 Neurons
     |
Softmax Activation
```

#### ANN Configuration

| Parameter | Value |
|-----------|-------|
| Hidden Activation Function | ReLU |
| Output Activation Function | Softmax |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Maximum Epochs | 150 |
| Batch Size | 8 |
| Loss Function | Sparse Categorical Crossentropy |
| Regularization | Dropout |
| Early Stopping | Enabled |

### 5. K-Means Clustering

K-Means is an unsupervised learning algorithm used to identify groups of ATM locations with similar infrastructure characteristics.

#### Applications

- ATM location segmentation
- Banking infrastructure clustering
- Coverage pattern discovery
- Exploratory data analysis

---

## 🧬 Artificial Immune System (AIS)

Artificial Immune System is a bio-inspired computational intelligence technique based on the adaptive mechanisms of the biological immune system.

The project implements the Clonal Selection Algorithm (CLONALG) to optimize Random Forest hyperparameters and simulated ATM resource allocation.

### AIS Optimization Process

1. Initialize a population of antibodies.
2. Decode antibodies into model hyperparameters.
3. Calculate antibody affinity using cross-validation.
4. Select high-affinity antibodies.
5. Generate clones of selected antibodies.
6. Apply affinity-based hypermutation.
7. Evaluate mutated antibodies.
8. Retain high-performing antibodies.
9. Introduce random antibodies to maintain diversity.
10. Repeat until the maximum generation count is reached.
11. Train the optimized Random Forest classifier.
12. Evaluate the optimized classifier on held-out test data.

### AIS Workflow

```mermaid
flowchart TD
    A[Initialize Antibody Population] --> B[Calculate Affinity]
    B --> C[Select Best Antibodies]
    C --> D[Clonal Expansion]
    D --> E[Hypermutation]
    E --> F[Evaluate Mutated Antibodies]
    F --> G[Immune Selection]
    G --> H{Maximum Generations Reached?}
    H -->|No| B
    H -->|Yes| I[Optimized Hyperparameters]
    I --> J[Train AIS Random Forest]
    J --> K[Classification and Evaluation]
```

### AIS Configuration

| Parameter | Value |
|-----------|-------|
| Population Size | 20 |
| Generations | 25 |
| Selected Antibodies | 5 |
| Clones per Antibody | 4 |
| Random Replacements | 3 |
| Affinity Function | Macro F1 Score |
| Mutation Strategy | Affinity-Based Hypermutation |
| Random Seed | 42 |

### AIS Affinity Function

$$
Affinity = \frac{1}{K}\sum_{i=1}^{K}F1_i
$$

Where:

- K represents the number of cross-validation folds.
- F1 represents the macro F1 score obtained in each fold.

### AIS Applications

- Random Forest hyperparameter optimization
- ATM coverage classification
- Bio-inspired model optimization
- Banking resource allocation simulation
- Comparative performance analysis

---

## 🐦 Particle Swarm Optimization (PSO)

Particle Swarm Optimization is a population-based computational intelligence algorithm inspired by the collective movement of birds and fish.

PSO searches for suitable Random Forest hyperparameters by updating particle positions according to personal and global best solutions.

The project also implements PSO for constrained ATM resource allocation.

### PSO Optimization Process

1. Initialize particle positions and velocities.
2. Decode particle positions into model hyperparameters.
3. Evaluate particle fitness.
4. Update personal best positions.
5. Identify the global best position.
6. Update particle velocities.
7. Update particle positions.
8. Apply search space constraints.
9. Repeat until the maximum iteration count is reached.
10. Train the PSO-optimized Random Forest model.
11. Evaluate the optimized model on held-out test data.

### PSO Workflow

```mermaid
flowchart TD
    A[Initialize Particle Swarm] --> B[Evaluate Fitness]
    B --> C[Update Personal Best]
    C --> D[Update Global Best]
    D --> E[Update Particle Velocity]
    E --> F[Update Particle Position]
    F --> G[Apply Search Constraints]
    G --> H{Maximum Iterations Reached?}
    H -->|No| B
    H -->|Yes| I[Optimized Hyperparameters]
    I --> J[Train PSO Random Forest]
    J --> K[Classification and Evaluation]
```

### PSO Mathematical Formulation

#### Velocity Update Equation

$$
v_i^{t+1} =
wv_i^t +
c_1r_1(p_i-x_i^t) +
c_2r_2(g-x_i^t)
$$

#### Position Update Equation

$$
x_i^{t+1} = x_i^t + v_i^{t+1}
$$

Where:

| Symbol | Description |
|--------|-------------|
| v | Particle velocity |
| x | Particle position |
| w | Inertia weight |
| c1 | Cognitive coefficient |
| c2 | Social coefficient |
| r1, r2 | Random coefficients |
| p | Personal best position |
| g | Global best position |

### PSO Configuration

| Parameter | Value |
|-----------|-------|
| Swarm Size | 20 |
| Iterations | 25 |
| Maximum Inertia Weight | 0.9 |
| Minimum Inertia Weight | 0.4 |
| Cognitive Coefficient | 1.5 |
| Social Coefficient | 1.5 |
| Fitness Function | Macro F1 Score |
| Random Seed | 42 |

### PSO Applications

- Hyperparameter optimization
- ATM coverage classification
- Banking resource allocation
- Constrained optimization
- Infrastructure planning simulation

---

## 🔍 Hyperparameter Search Space

Both AIS and PSO optimize the following Random Forest hyperparameters.

| Hyperparameter | Minimum | Maximum |
|----------------|---------|---------|
| n_estimators | 30 | 200 |
| max_depth | 2 | 15 |
| min_samples_split | 2 | 10 |
| min_samples_leaf | 1 | 5 |
| max_features | 0.3 | 1.0 |

Cross-validation is performed using training data to select suitable hyperparameters without directly optimizing against the held-out testing dataset.

---

## 🏦 ATM Resource Allocation Optimization

The system implements experimental resource allocation strategies using AIS and PSO.

The objective is to distribute a fixed number of additional ATMs among existing listed locations while minimizing infrastructure shortfall relative to a hypothetical target.

### Resource Allocation Parameters

| Parameter | Value |
|-----------|-------|
| Additional ATM Budget | 10 |
| Target ATMs per Location | 3 |
| AIS Allocation Population | 30 |
| AIS Allocation Generations | 50 |
| PSO Allocation Swarm Size | 30 |
| PSO Allocation Iterations | 50 |

### Optimization Objective

$$
\min F(x) =
\sum_{i=1}^{N}
\left[
\max(0,T-A_i-x_i)
\right]^2
$$

Where:

- N represents the number of locations.
- T represents the hypothetical target ATM count.
- A represents the existing estimated ATM count.
- x represents the additional ATM allocation.

### Budget Constraint

$$
\sum_{i=1}^{N}x_i \leq B
$$

### Allocation Constraint

$$
0 \leq x_i \leq \max(0,T-A_i)
$$

Where B represents the available additional ATM budget.

The optimization process aims to reduce the remaining squared ATM deficit while maintaining feasible integer allocations.

### Resource Allocation Outputs

- Existing estimated ATM count
- Initial infrastructure deficit
- Additional allocated ATMs
- Optimized ATM count
- Remaining infrastructure deficit
- Allocation status
- Optimization convergence history
- AIS and PSO allocation comparison

The allocation results are experimental recommendations based on assumed targets, not verified real-world ATM installation decisions.

---

## 📈 Model Evaluation Metrics

The classification models are evaluated using multiple performance metrics.

### Accuracy

$$
Accuracy = \frac{CorrectPredictions}{TotalPredictions}
$$

### Precision

$$
Precision = \frac{TP}{TP+FP}
$$

### Recall

$$
Recall = \frac{TP}{TP+FN}
$$

### F1 Score

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
$$

### Macro F1 Score

$$
MacroF1 = \frac{1}{C}\sum_{i=1}^{C}F1_i
$$

Where C represents the number of classes.

### Additional Evaluation Methods

- Confusion matrix
- Classification report
- Weighted precision
- Weighted recall
- Weighted F1 score
- Correct prediction count
- Incorrect prediction count
- Feature importance analysis
- Optimization convergence analysis

---

## 🔬 Algorithm Comparison

| Feature | Baseline | AIS | PSO |
|---------|----------|-----|-----|
| ATM Coverage Classification | Yes | Yes | Yes |
| Random Forest | Yes | Yes | Yes |
| Neural Network Companion | Yes | Yes | Yes |
| Hyperparameter Optimization | No | Yes | Yes |
| Population-Based Optimization | No | Yes | Yes |
| Clonal Selection | No | Yes | No |
| Hypermutation | No | Yes | No |
| Particle Velocity Updates | No | No | Yes |
| Personal Best Tracking | No | No | Yes |
| Global Best Tracking | No | No | Yes |
| Resource Allocation Optimization | No | Yes | Yes |
| Convergence Analysis | No | Yes | Yes |
| Automated Reports | Yes | Yes | Yes |

Actual performance differences are recorded in the generated results CSV files.

Neither AIS nor PSO is guaranteed to outperform the baseline model on unseen data.

---

## 🛠️ Technologies Used

### Programming Language

- Python

### Machine Learning Libraries

- Scikit-learn
- TensorFlow
- Keras

### Data Processing Libraries

- Pandas
- NumPy
- Regular Expressions

### Visualization Libraries

- Matplotlib
- Seaborn

### Model Serialization

- Joblib
- HDF5
- H5Py

### Configuration and Metadata

- YAML
- JSON
- PyYAML

### Development Environment

- Jupyter Notebook
- Visual Studio Code
- Python IDE

### Optimization Algorithms

- Artificial Immune System
- Clonal Selection Algorithm
- Particle Swarm Optimization

---

## 📁 Project Structure

```text
ATM Network Accessibility Analysis and Banking Resource Optimization System/
│
├── README.md
├── list_of_atm_centres_2017_18.csv
│
├── atm_model.h5
├── atm_model.pkl
├── config.yaml
├── metadata.json
├── processed_atm_data.csv
├── location_features.csv
│
├── accuracy_graph.png
├── heatmap.png
├── comparison_graph.png
├── results.csv
├── results_graph.png
├── predictions.csv
├── prediction_graph.png
├── confusion_matrix.png
├── ann_accuracy_graph.png
├── ann_loss_graph.png
├── atm_distribution.png
├── location_coverage.png
├── coverage_distribution.png
├── feature_importance.png
├── feature_importance.csv
├── all_location_predictions.csv
├── expansion_priority.png
├── classification_report.csv
│
├── ais_atm_model.h5
├── ais_atm_model.pkl
├── ais_config.yaml
├── ais_metadata.json
├── ais_accuracy_graph.png
├── ais_heatmap.png
├── ais_comparison_graph.png
├── ais_results.csv
├── ais_results_graph.png
├── ais_predictions.csv
├── ais_prediction_graph.png
├── ais_confusion_matrix.png
├── ais_convergence_graph.png
├── ais_improvement_graph.png
├── ais_feature_importance.png
├── ais_feature_importance.csv
├── ais_ann_accuracy_graph.png
├── ais_ann_loss_graph.png
├── ais_atm_distribution.png
├── ais_location_coverage.png
├── ais_coverage_distribution.png
├── ais_expansion_priority.png
├── ais_optimization_history.csv
├── ais_all_location_predictions.csv
├── ais_resource_allocation.csv
├── ais_resource_allocation_graph.png
├── ais_allocation_history.csv
├── ais_allocation_convergence_graph.png
├── ais_classification_report.csv
├── ais_processed_atm_data.csv
├── ais_location_features.csv
├── ais_best_parameters.csv
│
├── pso_atm_model.h5
├── pso_atm_model.pkl
├── pso_config.yaml
├── pso_metadata.json
├── pso_accuracy_graph.png
├── pso_heatmap.png
├── pso_comparison_graph.png
├── pso_results.csv
├── pso_results_graph.png
├── pso_predictions.csv
├── pso_prediction_graph.png
├── pso_confusion_matrix.png
├── pso_convergence_graph.png
├── pso_improvement_graph.png
├── pso_feature_importance.png
├── pso_feature_importance.csv
├── pso_ann_accuracy_graph.png
├── pso_ann_loss_graph.png
├── pso_atm_distribution.png
├── pso_location_coverage.png
├── pso_coverage_distribution.png
├── pso_expansion_priority.png
├── pso_optimization_history.csv
├── pso_all_location_predictions.csv
├── pso_resource_allocation.csv
├── pso_resource_allocation_graph.png
├── pso_allocation_history.csv
├── pso_allocation_convergence_graph.png
├── pso_allocation_comparison.csv
├── pso_allocation_comparison_graph.png
├── pso_classification_report.csv
├── pso_processed_atm_data.csv
├── pso_location_features.csv
├── pso_best_parameters.csv
└── pso_optimization_comparison.csv
```

The above structure represents the expected generated artifacts after successful execution of all project stages.

---

## 💾 Model and Configuration Files

| File | Description |
|------|-------------|
| atm_model.h5 | Baseline trained neural network |
| atm_model.pkl | Baseline machine learning models and preprocessing objects |
| config.yaml | Baseline project configuration |
| metadata.json | Dataset and model evaluation metadata |
| ais_atm_model.h5 | AIS pipeline companion neural network |
| ais_atm_model.pkl | AIS-optimized Random Forest model |
| ais_config.yaml | AIS optimization configuration |
| ais_metadata.json | AIS evaluation and optimization metadata |
| pso_atm_model.h5 | PSO pipeline companion neural network |
| pso_atm_model.pkl | PSO-optimized Random Forest model |
| pso_config.yaml | PSO optimization configuration |
| pso_metadata.json | PSO evaluation and optimization metadata |

The AIS and PSO algorithms optimize Random Forest hyperparameters. The associated H5 files contain separately trained companion neural networks.

---

## 📉 Generated Visualizations

The project automatically generates analytical visualizations, including:

- Model accuracy graph
- Feature correlation heatmap
- Comparative performance graph
- Classification results graph
- Actual versus predicted coverage graph
- Confusion matrix heatmap
- ANN training accuracy graph
- ANN training loss graph
- Bank-wise ATM distribution graph
- Location-wise ATM coverage graph
- Coverage distribution pie chart
- Feature importance graph
- ATM expansion priority graph
- AIS convergence graph
- PSO convergence graph
- Resource allocation graph
- Allocation convergence graph
- AIS versus PSO allocation comparison graph

All visualizations are saved in PNG format at 300 DPI.

---

## 📋 Generated Reports

### Model Evaluation Reports

The evaluation reports contain:

- Model name
- Accuracy
- Precision
- Recall
- F1 score
- Macro F1 score for optimized pipelines
- Correct predictions
- Incorrect predictions
- Total testing samples

### Prediction Reports

The prediction reports contain:

- ATM location
- Estimated ATM count
- Number of unique banks
- Actual coverage category
- Predicted coverage category
- Model confidence score
- Prediction status
- Infrastructure recommendation

### Optimization Reports

The optimization reports contain:

- Best hyperparameters
- Generation-wise AIS affinity
- Iteration-wise PSO fitness
- Optimization convergence history
- Baseline and optimized model comparison
- Resource allocation results
- Remaining ATM infrastructure deficit

---

## 🚀 Installation and Setup

### Step 1: Clone the Repository

Clone this repository using GitHub's repository URL.

```bash
git clone <repository-url>
```

### Step 2: Navigate to the Project Directory

```bash
cd "ATM Network Accessibility Analysis and Banking Resource Optimization System"
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow joblib pyyaml h5py
```

Alternatively, install the dependencies inside Jupyter Notebook.

```python
!pip install numpy pandas matplotlib seaborn scikit-learn tensorflow joblib pyyaml h5py
```

### Step 4: Configure the Dataset Path

Ensure that the original dataset is available inside the project directory.

```python
import os

BASE_DIR = os.getcwd()

DATA_PATH = os.path.join(
    BASE_DIR,
    "list_of_atm_centres_2017_18.csv"
)
```

For the original Windows development environment:

```python
BASE_DIR = (
    r"C:\Users\sagni\Downloads"
    r"\ATM Network Accessibility Analysis and "
    r"Banking Resource Optimization System"
)
```

Update the directory path according to your local environment.

### Step 5: Execute the Baseline Training Code

Run the original model training code to:

- Preprocess the dataset
- Generate location-level features
- Train machine learning models
- Train the artificial neural network
- Perform clustering
- Save H5, PKL, YAML, and JSON files

### Step 6: Execute the Visualization Code

Run the results and visualization code to generate:

- Accuracy graphs
- Heatmaps
- Comparison graphs
- Evaluation reports
- Prediction reports
- Infrastructure distribution graphs

### Step 7: Execute AIS Optimization

Run the AIS implementation to optimize the Random Forest classifier and perform simulated ATM resource allocation.

All generated files use the following prefix:

```text
ais_
```

### Step 8: Execute PSO Optimization

Run the PSO implementation to optimize Random Forest hyperparameters and perform constrained resource allocation.

All generated files use the following prefix:

```text
pso_
```

The PSO pipeline automatically includes AIS comparisons when compatible AIS model files are available.

---

## 🧪 Loading the Trained Models

### Load the Baseline Machine Learning Model

```python
import joblib

bundle = joblib.load("atm_model.pkl")

model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

print("Baseline model loaded successfully.")
```

### Load the Artificial Neural Network

```python
from tensorflow.keras.models import load_model

model = load_model(
    "atm_model.h5",
    compile=False
)

print("Neural network loaded successfully.")
```

### Load the AIS Optimized Model

```python
import joblib

ais_bundle = joblib.load("ais_atm_model.pkl")

ais_model = ais_bundle["model"]
ais_scaler = ais_bundle["scaler"]

print("AIS model loaded successfully.")
```

### Load the PSO Optimized Model

```python
import joblib

pso_bundle = joblib.load("pso_atm_model.pkl")

pso_model = pso_bundle["model"]
pso_scaler = pso_bundle["scaler"]

print("PSO model loaded successfully.")
```

Only load serialized model files obtained from trusted sources.

---

## 🔮 Example ATM Coverage Prediction

```python
import joblib
import pandas as pd

bundle = joblib.load("pso_atm_model.pkl")

model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]
class_names = bundle["class_names"]

sample = pd.DataFrame([{
    "Unique_Banks": 2,
    "Maximum_Bank_ATMs": 1,
    "Bank_Concentration": 0.5
}])

sample = sample[features]

sample_scaled = scaler.transform(sample)

prediction = model.predict(sample_scaled)[0]

probabilities = model.predict_proba(sample_scaled)[0]

print("Predicted Coverage:", class_names[int(prediction)])

print(
    "Model Confidence:",
    round(float(max(probabilities)) * 100, 2),
    "%"
)
```

The example demonstrates inference using the PSO-optimized classifier.

The displayed confidence represents the model's estimated class probability and should not be interpreted as independently calibrated certainty.

---

## 🌍 Real-World Applications

### Banking Infrastructure Planning

Supports exploratory analysis of existing ATM infrastructure and distribution patterns.

### Financial Inclusion

Helps investigate locations with comparatively limited listed banking infrastructure.

### Smart City Development

Provides analytical concepts that may support financial infrastructure planning within smart city environments.

### Banking Resource Management

Demonstrates optimization-based approaches for distributing limited infrastructure resources.

### ATM Network Expansion

Identifies locations that may require additional investigation before infrastructure expansion.

### Business Intelligence

Provides automated reports and visualizations for banking infrastructure analysis.

### Academic Research

Demonstrates the integration of machine learning, deep learning, artificial immune systems, and swarm intelligence.

---

## ✨ Key Features

- Automated ATM location extraction
- Historical banking infrastructure analysis
- Intelligent feature engineering
- Multiclass coverage classification
- Machine learning model comparison
- Deep learning implementation
- Unsupervised ATM location clustering
- AIS-based hyperparameter optimization
- PSO-based hyperparameter optimization
- Constrained resource allocation simulation
- Automated prediction generation
- Model serialization and reuse
- YAML-based configuration management
- JSON-based metadata management
- High-resolution analytical visualizations
- Reproducible experimental configuration
- Comparative optimization analysis

---

## 📌 Project Outcomes

The project provides an integrated analytical framework for examining historical ATM infrastructure distribution.

The expected outcomes include:

- Identification of ATM coverage patterns
- Classification of banking infrastructure availability
- Comparative evaluation of classification models
- Optimized Random Forest hyperparameters
- AIS and PSO convergence analysis
- Simulated ATM resource allocation strategies
- Automated infrastructure recommendations
- Reusable trained model files
- Structured evaluation and prediction reports

Actual classification performance and optimization outcomes are available in the generated CSV and JSON files after execution.

---

## ⚠️ Limitations

- The dataset contains a limited number of historical banking records.
- The dataset represents ATM centre listings from 2017–2018.
- ATM counts are estimated from available location and branch listings.
- Coverage categories are manually defined using ATM count thresholds.
- Some engineered features indirectly encode the information used to construct the coverage labels.
- High classification accuracy does not establish independent real-world accessibility prediction.
- Population density information is unavailable.
- Customer transaction and demand data are unavailable.
- Geographical coordinates and travel distances are unavailable.
- ATM installation and maintenance costs are unavailable.
- Locations absent from the dataset cannot be assessed.
- Resource allocation targets and budgets are hypothetical.
- AIS and PSO do not guarantee improvements over baseline classification performance.
- Companion neural networks are trained separately from AIS and PSO hyperparameter optimization.
- The project is an experimental analytical framework rather than a production-ready banking decision system.

---

## 🔭 Future Enhancements

- Integration of real-time ATM availability data
- Integration of geographical information systems
- Interactive ATM location mapping
- Population density analysis
- Customer transaction forecasting
- ATM cash demand prediction
- Geospatial accessibility modelling
- Travel distance and travel time analysis
- ATM maintenance prediction
- Infrastructure installation cost optimization
- Multi-objective resource allocation
- Hybrid AIS-PSO optimization
- Genetic Algorithm integration
- Reinforcement learning-based resource management
- Graph Neural Network implementation
- Advanced deep learning architectures
- Larger and more recent banking datasets
- Independent accessibility label collection
- Probability calibration
- Interactive Streamlit dashboard
- REST API-based model deployment
- Cloud-based banking analytics platform

---

## 🔒 Reproducibility

The project uses a fixed random seed of 42 for its primary machine learning and optimization experiments.

Baseline, AIS, and PSO classifiers use the same saved training and testing partitions to support consistent comparative evaluation.

Hyperparameter optimization is performed using cross-validation on the training dataset.

The testing dataset is reserved for model evaluation.

Exact neural network results may vary depending on hardware, operating system, TensorFlow version, and computational backend.

---

## 🤝 Contributions

Contributions are welcome.

Potential contributions include:

- Improved preprocessing techniques
- Additional machine learning models
- Advanced optimization algorithms
- Improved resource allocation strategies
- Larger banking datasets
- Geospatial analysis
- Interactive dashboards
- Model deployment
- Documentation improvements

To contribute:

1. Fork the repository.
2. Create a new feature branch.
3. Implement the proposed changes.
4. Commit the changes.
5. Push the feature branch.
6. Submit a pull request.

---

## 📚 References

1. Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.

2. Kennedy, J., and Eberhart, R. (1995). Particle Swarm Optimization. Proceedings of the IEEE International Conference on Neural Networks.

3. de Castro, L. N., and Von Zuben, F. J. (2002). Learning and Optimization Using the Clonal Selection Principle. IEEE Transactions on Evolutionary Computation, 6(3), 239–251.

4. MacQueen, J. (1967). Some Methods for Classification and Analysis of Multivariate Observations. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability.

5. Scikit-learn Documentation: https://scikit-learn.org/

6. TensorFlow Documentation: https://www.tensorflow.org/

7. Pandas Documentation: https://pandas.pydata.org/

8. NumPy Documentation: https://numpy.org/

9. Matplotlib Documentation: https://matplotlib.org/

10. Seaborn Documentation: https://seaborn.pydata.org/

---

## 📜 License

This project is intended for educational, experimental, and research purposes.

A formal software license may be added by the repository owner. Dataset usage remains subject to the terms of its original provider.

---

## 👨‍💻 Author

**Sagnik Patra**

### Research and Development Areas

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Data Science
- Computational Intelligence
- Artificial Immune Systems
- Particle Swarm Optimization
- Banking Infrastructure Analytics
- Intelligent Resource Optimization

---

## ⭐ Conclusion

The ATM Network Accessibility Analysis and Banking Resource Optimization System demonstrates the integration of machine learning, deep learning, Artificial Immune System, and Particle Swarm Optimization for historical banking infrastructure analysis.

By combining classification algorithms with bio-inspired optimization techniques, the system provides an experimental framework for analyzing ATM distribution, identifying coverage patterns, optimizing model hyperparameters, and simulating banking resource allocation.

The project establishes a foundation for future research involving intelligent banking infrastructure management, financial inclusion, geospatial accessibility analysis, and data-driven resource optimization.

---

### ⭐ If you find this project useful, consider giving the repository a star.

**Artificial Intelligence | Machine Learning | Deep Learning | AIS | PSO | Banking Analytics | Resource Optimization**
