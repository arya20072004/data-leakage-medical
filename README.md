# Data Leakage in Medical Datasets

This repository contains a comprehensive analysis and detection of data leakage in medical datasets, specifically focusing on the PTB-XL electrocardiography (ECG) dataset. The project demonstrates how patient-level data leakage can occur in machine learning models trained on medical data and provides tools to detect and mitigate such issues.

## Description

Data leakage in medical datasets occurs when information from the same patient appears in both training and testing sets, leading to artificially inflated performance metrics. This is particularly problematic in ECG data where patients may have multiple recordings over time.

The project includes:
- Exploratory Data Analysis (EDA) of the PTB-XL dataset
- Feature extraction from ECG signals
- Machine learning experiments with proper group-based splitting
- Deep learning approaches
- SHAP analysis for model interpretability
- Leakage severity scoring and validation

## Dataset

The analysis uses the [PTB-XL dataset](https://physionet.org/content/ptb-xl/1.0.3/), a large publicly available electrocardiography dataset containing:
- 21,837 clinical 12-lead ECGs from 18,885 patients
- Recordings from 10 German hospitals
- Diagnostic statements based on SCP-ECG standard
- Patient demographics and recording metadata

The dataset is included in the `ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/` directory.

## Notebooks

1. **01_eda.ipynb** - Exploratory Data Analysis
   - Loads and examines the PTB-XL dataset
   - Analyzes patient distribution and multiple ECGs per patient
   - Identifies potential leakage sources

2. **02_feature_extraction.ipynb** - Feature Extraction
   - Extracts 84 statistical features from ECG signals (12 leads × 7 features each)
   - Creates binary labels (normal vs abnormal)
   - Prepares data for machine learning

3. **03_experiments.ipynb** - Machine Learning Experiments
   - Trains Random Forest, Logistic Regression, and SVM models
   - Uses group-based train/test splitting to prevent leakage
   - Evaluates model performance with proper validation

4. **04_plots.ipynb** - Data Visualization
   - Generates plots and charts for analysis
   - Visualizes leakage patterns and model results

5. **05_checklist.ipynb** - Leakage Detection Checklist
   - Implements systematic checks for data leakage
   - Validates splitting strategies

6. **06_deep_learning.ipynb** - Deep Learning Models
   - Convolutional Neural Network (CNN) experiments
   - Compares deep learning performance with traditional ML

7. **07_shap_analysis.ipynb** - SHAP Interpretability
   - Applies SHAP (SHapley Additive exPlanations) to understand model predictions
   - Analyzes feature importance and model decisions

8. **08_leakage_severity_score.ipynb** - Leakage Severity Scoring
   - Develops quantitative measures of leakage severity
   - Validates scoring methodology

9. **graph.ipynb** - Additional Analysis
   - Supplementary visualizations and analyses

## Data Files

- **X_features.npy** - Extracted features (shape: N×84)
- **y_labels.npy** - Binary labels (0: abnormal, 1: normal)
- **groups.npy** - Patient group identifiers for splitting
- **folds.npy** - Cross-validation fold assignments
- **dates.npy** - Recording dates for temporal analysis
- **experiment_results.csv** - Results from ML experiments
- **cnn_experiment_results.csv** - Results from CNN experiments
- **leakage_checklist.csv** - Leakage detection checklist data
- **lss_validation.csv** - Leakage severity score validation
- **shap_divergence.csv** - SHAP analysis results
- **inflation_measurements.csv** - Performance inflation measurements

## Setup and Installation

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd data-leakage-medical
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On Unix/Mac:
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn wfdb tqdm shap tensorflow
   ```

   Note: The PTB-XL dataset requires the `wfdb` package for reading ECG files.

## Usage

1. Start with the EDA notebook to understand the data:
   ```bash
   jupyter notebook 01_eda.ipynb
   ```

2. Run notebooks in sequence (01 through 08) for the complete analysis pipeline.

3. For quick experimentation, load pre-processed data:
   ```python
   import numpy as np
   X = np.load('X_features.npy')
   y = np.load('y_labels.npy')
   groups = np.load('groups.npy')
   ```

## Key Findings

- Patients with multiple ECG recordings create significant leakage risk
- Group-based splitting is essential for proper validation
- Deep learning models show improved performance but require careful validation
- SHAP analysis reveals important ECG features for diagnosis

## Dependencies

- Python 3.7+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- wfdb (for ECG data reading)
- tqdm
- shap
- tensorflow (for deep learning)

## License

This project uses the PTB-XL dataset, which is available under the PhysioNet Credentialed Health Data License. Please refer to the dataset's license terms for usage restrictions.

## Citation

If you use this code or analysis in your research, please cite the PTB-XL dataset:

Wagner, P., et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. Scientific Data, 7(1), 1-11.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for improvements or extensions.