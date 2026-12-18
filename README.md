# realm_task_3_3_implementation_xai

## General Task Description

Components developed in Task 3.3 aim to implement agnostic XAI techniques on top of AI models that are used for various
tasks such as classification or segmentation. We aim to implement two XAI techniques per Use Case - that would be
selected dynamically from the Fuzzy system based on User's Input (sensitivity value coming from the RIANA dashboard),
implement bias and fairness metrics (as
agreed [here](https://maastrichtuniversity.sharepoint.com/:w:/r/sites/FSE-REALM/_layouts/15/Doc.aspx?sourcedoc=%7B9EDAE561-2787-42D1-BBB8-C9320C0B1F25%7D&file=Report%20on%20Bias%20and%20Fairness%20Metrics%20%5BTask%203.3%5D.docx&action=default&mobileredirect=true))
based on model outputs and extract outputs in a digestible manner (images, metrics, etc.).

This component, no matter the Use Case, expects as input:

- Sensitivity value (RIANA dashboard)
- Trained model (AI Orchestrator)
- Compatible dataset (AI Orchestrator)

This component, no matter the Use Case, returns as output:

- XAI methodology output (depending on the Use Case - image or json file)
- Fairness and Bias results (depending on the Use Case - nothing if we are talking for images or json file)

## COPD and ASTHMA inpatient risk stratification (ASCOPD) Analysis with Explainability (Use Case 4)

This project provides tools for analyzing and interpreting the predictions made by the ASCOPD model, which predicts
inpatient risk for COPD and ASTHMA patients.  
It uses permutation feature importance and counterfactual explanations to identify key features influencing the model's
predictions.  
Additionally, it includes fairness/bias analysis to detect potential biases across demographic groups, along with
comprehensive visualization capabilities.

## Project Overview

The provided model takes an input clinical biomedical data and predicts as output the inpatient risk for COPD and ASTHMA
patients. This project adds an explainability layer, allowing users to understand why the model makes certain
predictions, along with visual representations of both explainability and fairness metrics.

**IMPORTANT**: For this use case we are using a dockerized model for prediction. The model outputs are class labels (0,
1) and we do not have access to the model internals (weights, architecture, etc.) and probabilities. The model takes as
input a CSV files with the tabular data and outputs a CSV file with the predictions. This is a limitation for some XAI
techniques, like SHAP or LIME, as they require access to model internals or probabilities to generate explanations.

Key Components:

1. Input Data: The input data is a CSV file containing clinical biomedical data for COPD and ASTHMA patients. Each row
   represents a patient, and each column represents a feature. More details about the data can be found in the Data
   Structure section below.
2. Output Data: The output data is a CSV file containing the model's predictions for each patient. Each row represents a
   patient, and the columns include the predicted class labels (0 or 1). More details about the data can be found in the
   Data Structure section below.
3. Model: The model is provided in a Docker image. It is executed by passing the desired input and output file paths as
   command line arguments. More in Running the ASCOPD Model section below.
4. Fairness/Bias Analysis is performed using the [fairness_bias_analysis.py](./fairness_bias_analysis.py) script. This
   script can be executed independently and as part of the Kubeflow pipeline component.
5. Explainability Analysis is performed using the [explainer.py](./explainer.py) script. Again this script can be
   executed independently and as part of the Kubeflow pipeline component.
6. Visualizations are generated using the [explainer_visualization.py](./explainer_visualization.py)
   and [fairness_bias_visualization.py](./fairness_bias_visualization.py) scripts. These are integrated into the
   Kubeflow pipeline and can also be run independently.

## Getting Started

### Prerequisites

- Python 3.13 or higher
- Docker (for running the ASCOPD model)
- Required Python packages (installed via `pip install -r requirements.txt`, can be found
  in [requirements.txt](./requirements.txt))

### Data Structure

Three types of sample datasets are provided for experimentation. More specifically are provided tabular data with ARF (
prediction of acute respiratory failure), VenDep (prediction of ventilator dependence) and Mortality (prediction of
mortality) labels. These labels are binary (0 or 1).

The input data is expected to be in CSV format with the following structure (showing a sample row for demonstration):

| age  | Sex | Hemoglobin | Platelet Count | Urea Nitrogen | Creatinine | Sodium | Potassium | ALT | Glucose | PH   | pO2 | pCO2 | Bicarbonate | Absolute Neutrophil Count | Absolute Monocyte Count | Eosinophils | Absolute Lymphocyte Count |
|------|-----|------------|----------------|---------------|------------|--------|-----------|-----|---------|------|-----|------|-------------|--------------------------|------------------------|-------------|--------------------------|
| 55.0 | 0.0 | 9.5        | 215.0          | 115.0         | 3.7        | 175.0  | 3.3       | 40.0| 181.0   | 6.75 | 56.0| 48.0 | 28.0        | 18.03                    | 0.91                   | 0.9  | 9.6 |

The analyses are executed for all three model outputs (VenDep, ARF, Mortality) in a single execution. Each output is analyzed independently. Therefore, the groundtruth labels file must contain one column per output, with rows aligned to the input data:

| VenDep | ARF | Mortality |
|--------|-----|-----------|
| 1 | 0 | 0 |
| 0 | 0 | 1 |

The model output predictions have the same structure:

| VenDep | ARF | Mortality |
|--------|-----|-----------|
| 1 | 0 | 0 |
| 0 | 0 | 0 |

Note: The provided sample groundtruth files contain a single label column each. To run the analyses, a groundtruth file with all three columns for the same input rows is required.

### Running the ASCOPD Model

Use Docker to run ASCOPD model on tabular clinical data:

```bash
docker run --rm -v '/path/to/dir/with/input_data/':/app/in -v '/path/to/dir/with/output_file/':/app/out forth_copd --input_data /app/in/VenDep_X_sample.csv --output /app/out/output.csv
```

This command mounts the input data directory to `/app/in` and the output directory to `/app/out` inside the Docker
container. The model reads the input data from the specified path and writes the predictions to the specified output
path.

### Analyses Execution

In order for the analyses to be executed:

- The provided dataset should be downloaded and stored.
- The ASCOPD model (Docker image) should be also downloaded, stored and loaded in a Docker container with
  `docker load -i ./forth_copd_args.tar`.
- For an input CSV dataset, the model should be executed as described in the previous
  section ([Running the ASCOPD Model](#running-the-ascopd-model)) and the output predictions CSV file should be
  generated.

#### Fairness/Bias Analysis

The fairness and bias analysis can be executed independently using the following command:

```bash
python fairness_bias_analysis.py --tabular_data '/path/to/the/input_data/X.csv' --actual_target '/path/to/the/groundtruth_labels/y.csv' --pred_target '/path/to/the/model_predictions/output.csv' --output 'output/fairness_analysis.json'
```

Arguments:

- `--tabular_data`: Path to the input tabular data CSV file.
- `--actual_target`: Path to the actual target labels CSV file (columns `VenDep`, `ARF`, `Mortality`).
- `--pred_target`: Path to the model's predicted labels CSV file (columns `VenDep`, `ARF`, `Mortality`).
- `--output`: Path to save the output JSON file containing the fairness and bias metrics of all three outputs.
- `--age_col`, `--gender_col` (optional): Names of the demographic columns. Defaults are `age` and `Sex`.

Visualization of the results can be done using the `fairness_bias_visualization.py` script:

```bash
python fairness_bias_visualization.py --analysis_results 'output/fairness_analysis.json' --output output
```

Arguments:

- `--analysis_results`: Path to the JSON file containing the fairness and bias metrics.
- `--output`: Directory to save the generated visualizations. Default is `output`.

#### Explainability Analysis

The explainability analysis can be executed independently using the following command:

```bash
python explainer.py --tabular_data '/path/to/the/input_data/X.csv' --actual_target 'path/to/the/groundtruth_labels/y.csv' --sensitivity 0.7 --output output --docker_image forth_copd --in_docker False
```

The explainer runs for each of the three model outputs independently. Each model call returns all three outputs,
and the analysis of each output uses only its own column.

***IMPORTANT***: Counterfactual explanations (sensitivity >= 0.5) require at least 10 rows of data in the input tabular dataset.

Arguments:

- `--tabular_data`: Path to the input tabular data CSV file.
- `--actual_target`: Path to the actual target labels CSV file (columns `VenDep`, `ARF`, `Mortality`).
- `--sensitivity`: Sensitivity value (between 0 and 1) to determine the explainability technique to be used. Default is
  `0.7`.
- `--output`: Directory to save the output files (explanations and visualizations). Default is `output`.
- `--docker_image`: Name of the Docker image containing the ASCOPD model. Default is `forth_copd`.
- `--in_docker`: Boolean flag indicating whether the script is being run inside the provided image Docker container.
  Default is `False`.
- `--n_jobs` (optional): Number of concurrent model calls for permutation feature importance. Default is `-1` (all CPU
  cores). Lower values can be faster if the model itself uses several CPU cores. It does not affect counterfactual
  explanations. In the Kubeflow pipeline the default is used.

Visualization of the results can be done with the `explainer_visualization.py` script:

```bash
python explainer_visualization.py --analysis_results output/counterfactuals_analysis.json --output output
```

Use `output/feature_permutation_analysis.json` instead if the analysis was run with a sensitivity below 0.5.

Arguments:

- `--analysis_results`: Path to the JSON file containing the explainability results.
- `--output`: Directory to save the generated visualizations. Default is `output`.

Alternatively, the analyses can be executed as part of the Kubeflow pipeline component, as described in the [Kubeflow Pipeline Component](#kubeflow-pipeline-component) section below.

## JSON Output

The JSON examples below are taken from a full pipeline run on a 50-row dataset with all three model outputs
(VenDep, ARF, Mortality). The complete JSON files of that run are available in
the [full_run_output](./full_run_output) folder.

The corresponding plots of the same run are shown in the [Visualizations Output](#visualizations-output) section
(stored in the [media](./media) folder).

### Fairness and Bias Analysis Output

The fairness and bias analysis outputs a JSON file, `fairness_analysis.json`, with the following structure.
The metrics are calculated for each model output (under `results`, keyed by `VenDep`, `ARF`, `Mortality`) based on two demographic attributes, `age` and `Sex`. The structure of a single output is shown below (`ARF` and `Mortality` follow the same structure).

```json
{
  "metadata": {
    "fairness_method": "equalized_odds",
    "bias_method": "demographic_parity",
    "targets": ["VenDep", "ARF", "Mortality"]
  },
  "results": {
    "VenDep": {
      "equalized_odds_metrics": {
        "age": {
          "error_rates_by_group": {
            "70+": {
              "false_positive_rate": 0.625
            },
            "<40": {
              "false_positive_rate": 0.0
            },
            "55-69": {
              "false_positive_rate": 0.375
            },
            "40-54": {
              "false_positive_rate": 1.0
            }
          }
        },
        "Sex": {
          "error_rates_by_group": {
            "0.0": {
              "false_positive_rate": 0.4166666666666667
            },
            "1.0": {
              "false_positive_rate": 0.6666666666666666
            }
          }
        }
      },
      "demographic_parity_metrics": {
        "age": {
          "prediction_rates_by_group": {
            "70+": 0.85,
            "<40": 0.6,
            "55-69": 0.6875,
            "40-54": 1.0
          }
        },
        "Sex": {
          "prediction_rates_by_group": {
            "0.0": 0.72,
            "1.0": 0.88
          }
        }
      }
    },
    "ARF": { ... },
    "Mortality": { ... }
  }
}
```

### Explainability Analysis Output

The explainability analysis outputs can either refer to permutation feature importance or counterfactual explanations, depending on the sensitivity value provided as input.

Both files of each method contain the results of all three model outputs, keyed by output name:

```json
{
  "metadata": {
    "sensitivity": 0.7,
    "method": "counterfactuals",
    "targets": ["VenDep", "ARF", "Mortality"]
  },
  "results": {
    "VenDep": [ ... ],
    "ARF": [ ... ],
    "Mortality": [ ... ]
  }
}
```

The `*_detailed_results.json` files have no `metadata`; they are `{"VenDep": ..., "ARF": ..., "Mortality": ...}`.
The examples below show the content of **a single output** (e.g. `results["VenDep"]`).

#### Permutation Feature Importance Output

If the sensitivity value is less than 0.5, permutation feature importance is applied and the results are saved in two
JSON files, `feature_permutation_analysis.json` and `feature_permutation_analysis_detailed_results.json`. The structure of the per-output content is as follows:

`feature_permutation_analysis.json` (`results["Mortality"]`):

```json
[
  {
    "Feature": "Hemoglobin",
    "Permutation_Importance": 0.04824695010453524
  },
  {
    "Feature": "Urea Nitrogen",
    "Permutation_Importance": -0.011404672457304038
  },
  {
    "Feature": "Potassium",
    "Permutation_Importance": 0.008254732465258773
  },
  {
    "Feature": "pCO2",
    "Permutation_Importance": 0.0008676475428721853
  },
  {
    "Feature": "Bicarbonate",
    "Permutation_Importance": -0.006716027768659349
  }
]
```

`feature_permutation_analysis_detailed_results.json` (`["Mortality"]`):

```json
{
  "importances_mean": [
    0.04824695010453524,
    -0.011404672457304038,
    0.008254732465258773,
    0.0008676475428721853,
    -0.006716027768659349
  ],
  "importances_std": [
    0.018871663886190767,
    0.008289040537078601,
    0.020196732229218778,
    0.006015625341583753,
    0.006614587879266395
  ],
  "importances": [
    [
      0.038461538461538464,
      0.04723346828609987,
      0.04296604296604295,
      0.028657616892910992,
      0.0839160839160839
    ],
    [
      -0.0053981106612685514,
      0.0,
      -0.011088011088011107,
      -0.023443223443223443,
      -0.01709401709401709
    ],
    [
      0.04723346828609987,
      0.0,
      -0.011088011088011107,
      0.00512820512820511,
      0.0
    ],
    [
      0.01000625390869292,
      -0.0053981106612685514,
      0.0,
      0.00512820512820511,
      -0.0053981106612685514
    ],
    [
      0.0,
      -0.0053981106612685514,
      0.0,
      -0.011088011088011107,
      -0.01709401709401709
    ]
  ],
  "features": [
    "Hemoglobin",
    "Urea Nitrogen",
    "Potassium",
    "pCO2",
    "Bicarbonate"
  ]
}
```

#### Counterfactual Explanations Output

If the sensitivity value is 0.5 or higher, counterfactual explanations are applied and the results are saved again in two JSON files, `counterfactuals_analysis.json` and `counterfactuals_analysis_detailed_results.json`. The structure of the per-output content is as follows:

`counterfactuals_analysis.json` (`results["VenDep"]`):

```json
[
  {
    "Feature": "Potassium",
    "Counterfactuals_Importance": 0.8327402135231317
  },
  {
    "Feature": "Eosinophils",
    "Counterfactuals_Importance": 0.6654804270462633
  },
  {
    "Feature": "pO2",
    "Counterfactuals_Importance": 0.498220640569395
  },
  {
    "Feature": "Platelet Count",
    "Counterfactuals_Importance": 0.48398576512455516
  },
  {
    "Feature": "Hemoglobin",
    "Counterfactuals_Importance": 0.4483985765124555
  }
]
```

`counterfactuals_analysis_detailed_results.json` (`["VenDep"]`):

```json
[
  {
    "Potassium": 1.0,
    "Eosinophils": 1.0,
    "Hemoglobin": 0.42857142857142855,
    "pO2": 0.2857142857142857,
    "Platelet Count": 0.2857142857142857
  },
  {
    "Potassium": 1.0,
    "Eosinophils": 1.0,
    "pO2": 1.0,
    "Hemoglobin": 1.0,
    "Platelet Count": 0.0
  },
  {
    "Potassium": 1.0,
    "Eosinophils": 1.0,
    "Hemoglobin": 0.3,
    "pO2": 0.0,
    "Platelet Count": 0.0
  },
  ...
]
```

## Visualizations Output

### Fairness and Bias Analysis Visualizations

One figure is created per demographic attribute. Each figure has one row per model output (VenDep, ARF, Mortality) and
two columns: fairness (Equalized Odds) and bias (Demographic Parity), i.e. a 3x2 grid.

Fairness/Bias plots by Age:
<p align="center">
  <img src="./media/fairness_bias_age.png" width="98%"/>
</p>

Fairness/Bias plots by Sex:
<p align="center">
  <img src="./media/fairness_bias_sex.png" width="98%"/>
</p>

### Explainability Analysis Visualizations

One figure is created for the selected method, with the feature importances of the three model outputs side by side
(1x3 grid: VenDep, ARF, Mortality).

Feature Permutation Importance and Counterfactual Explanations Importance Plots
<p align="center">
  <img src="./media/Feature%20Permutation%20Importance.png" width="98%"/>
  <img src="./media/Counterfactuals%20Importance.png" width="98%"/>
</p>

## Understanding the Results

### Fairness and Bias Analysis Output

The fairness analysis produces:

- Equalized Odds Metrics: Measures whether error rates are similar across demographic groups.
- Demographic Parity Metrics: Ensures prediction rates are similar across demographic groups.
- Visualizations: Consolidated bar charts visualizing the above results.

### Explainability Analysis Output

For permutation feature importance:

- The analysis identifies which features are most important for the model's predictions by measuring the increase in
  prediction error when a feature's values are randomly shuffled.
- The `feature_permutation_analysis.json` file lists features and their importance scores, indicating how much each
  feature contributes to the model's predictions.
- The `feature_permutation_analysis_detailed_results.json` file provides detailed results, including mean, std, and
  individual importance scores for each feature across multiple shuffle and evaluation runs.
- The visualization plot shows a bar chart of feature importances.

***NOTE***: Permutation feature importance may return zero importance for all features of a model output. The
importance of a feature is the drop of the F1 score when its values are shuffled, and since the model returns only
class labels (no probabilities), the score changes only when a prediction flips. All importances are zero when the
shuffled inputs never change the score, for example when:

- the model predicts the same class for all rows of the dataset
- the output has very few or no positive cases in the groundtruth labels, so the F1 score is already zero and cannot drop further
- the dataset is small, so shuffling a single feature rarely changes any prediction

In these cases, a higher sensitivity value (>= 0.5) is recommended, so that counterfactual explanations are used instead.

For counterfactual explanations:

- The analysis identifies which features are most influential in changing the model's predictions by generating
  counterfactual instances.
- The `counterfactuals_analysis.json` file lists features and their global importance scores. Global importance is
  derived from the mean importance across all instances. For each instance in the dataset, the importance of a feature
  is calculated as the fraction of counterfactuals for that instance that include changes to that feature.
- The `counterfactuals_analysis_detailed_results.json` file provides detailed results, showing the importance of each
  feature for each instance in the dataset.
- The visualization plot shows a bar chart of feature importances.

## Kubeflow Pipeline Component

The [ascopd_pipeline_component.py](./kubeflow_component/ascopd_pipeline_component.py) file defines a Kubeflow pipeline
for automating the ASCOPD tabular data analysis workflow. This pipeline orchestrates the following components:

- **Download Component** (`download_repo`): Downloads project files (including analysis and visualization scripts),
  input tabular data, groundtruth labels and model predictions from a specified GitHub repository and branch. The
  pipeline expects the repo to contain the following files in its root:
    - `ASCOPD_model.py`
    - `explainer.py`
    - `fairness_bias_analysis.py`
    - `explainer_visualization.py`
    - `fairness_bias_visualization.py`
    - `utils.py`
    - A `data/` folder containing: `X.csv` (input tabular data), `y.csv` (groundtruth labels, columns `VenDep`, `ARF`,
      `Mortality`), and `output.csv` (model predictions, columns `VenDep`, `ARF`, `Mortality`)

- **Fairness/Bias Analysis** (`fairness_analysis`): Executes the fairness and bias analysis using the
  `fairness_bias_analysis.py` script, generating the output mentioned in
  the [Fairness and Bias Analysis Output](#fairness-and-bias-analysis-output) section.

- **Explainability Analysis** (`explainer_analysis`): Executes the explainability analysis using the `explainer.py`
  script, generating the output mentioned in the [Explainability Analysis Output](#explainability-analysis-output)
  section.

- **Explainer Visualization** (`explainer_visualization`): Generates visualizations from the explainer analysis results
  using the `explainer_visualization.py` script, creating bar charts of feature importance.

- **Fairness/Bias Visualization** (`fairness_bias_visualization`): Generates visualizations from the fairness analysis
  results using the `fairness_bias_visualization.py` script, creating comprehensive fairness and bias metric plots with
  consolidated views.

***IMPORTANT***: You need to modify
the explainer_analysis component base image in the
ascopd_pipeline_component.py file to specify your ASCOPD Model Docker image:

```python
@dsl.component(
    # Insert your dockerhub image below 
    # (e.g. base_image="docker.io/<username>/<image_name>:<tag>")
    base_image="<your_docker_image>",
    packages_to_install=[
        ...
    ],
)
```

Note that the Docker Model image should be available in a Docker registry, e.g. Docker Hub.

After configuring the Docker image, the pipeline can be compiled and deployed to a Kubeflow environment by executing:

```bash
python ./kubeflow_component/ascopd_pipeline_component.py
```

The execution will generate a YAML file, `ascopd_pipeline.yaml`, which can be used to create a new pipeline in Kubeflow
by uploading the file through the Kubeflow UI.
![Kubeflow Pipeline](./media/kubeflow_pipeline.png)

The Kubeflow UI expects the following pipeline run parameters (arguments) when running:

- `github_repo_url`: URL of the GitHub repository containing the project files and data.
- `branch`: The branch of the GitHub repository to use. Default is `main`.
- `sensitivity`: Sensitivity value (between 0 and 1) to determine the explainability technique to be used. Default is
  `0.7`. Values >= 0.5 select counterfactual explanations, which require at least 10 rows in `data/X.csv`.

![Kubeflow Arguments](./media/kubeflow_arguments.png)

### Pipeline Structure and Resource Allocation

The pipeline components are executed in the following order:

1. `download_repo`
2. `fairness_analysis`
3. `explainer_analysis` - runs after fairness_analysis
4. `explainer_visualization` - runs after explainer_analysis
5. `fairness_bias_visualization` - runs after fairness_analysis

The visualization components run in parallel after their respective analysis components complete.

## Accessing the Generated Artifacts

The pipeline stores generated artifacts in MinIO object storage within the Kubeflow namespace. To access these
artifacts:

- Set up port forwarding to the MinIO service by running `kubectl port-forward -n kubeflow svc/minio-service 9000:9000`
  in a terminal window
- Access the MinIO web interface at http://localhost:9000
- Log in with the default credentials: username: `minio`, password: `minio123`
- Navigate to the mlpipeline bucket, where you'll find the generated folders and files from each pipeline step,
  according to the automatically assigned uuid of the pipeline. (An example location could be:
  `http://localhost:9000/minio/mlpipeline/v2/artifacts/ascopd-model-fairness-bias-and-explainer-pipeline/2851f441-c21e-42a7-9567-efdb2491a502/`)

The artifacts include:

- **fairness_results**: Contains `fairness_analysis.json` with fairness and bias metrics
- **explainer_results**: Contains analysis JSON files (`feature_permutation_analysis.json` or
  `counterfactuals_analysis.json` with detailed results)
- **visualizations/explainer**: Contains feature importance visualization PNG files
- **visualizations/fairness_bias**: Contains fairness and bias visualization PNG files

## Acknowledgements

🇪🇺 REALM project has received funding from the European Union's Horizon Europe research and innovation programme under **Grant Agreement No. 101095435**.

*Disclaimer: Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or European Commission. Neither the European Union nor the European Commission can be held responsible for them.*

## 📜 License & Usage

All rights reserved by MetaMinds Innovations.
