from typing import Union, Dict, List
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from utils import load_json, target_label


def is_feature_permulation_results(data: list) -> bool:
    """Check if the input list corresponds to feature permutation results.

    :param data: Input list of dicts, where the elements are expected to contain
                 the string 'Permutation_Importance' if it is permutation results.
    :type data: list
    :returns: True if 'Permutation_Importance' is found in the first dict of the list, False otherwise.
    :rtype: bool
    """

    return (
        True
        if ("Permutation_Importance" in data[0] and "Feature" in data[0])
        else False
    )


def is_counterfactuals(data: list) -> bool:
    """Check if the input list corresponds to counterfactuals results.

    :param data: Input list of dicts, where the elements are expected to contain
                 the string 'Counterfactuals_Importance' if it is counterfactuals results.
    :type data: list
    :returns: True if 'Counterfactuals_Importance' is found in the first dict of the list, False otherwise.
    :rtype: bool
    """

    return (
        True
        if ("Counterfactuals_Importance" in data[0] and "Feature" in data[0])
        else False
    )


def plot_importances(
        ax,
        features: Union[list, pd.Series],
        importances: Union[list, pd.Series],
        title: str = "",
        xlabel: str = "",
        ylabel: str = "",
) -> None:
    """Plot a horizontal bar chart of feature importances with annotations on the given axis.
    Features and importances can be provided as lists or pandas Series.
    The function adds a small space after the longest bar and annotates each bar
    with its importance value.

    :param ax: Matplotlib axis to draw on.
    :param features: Names of the features.
    :type features: list or pd.Series
    :param importances: Importance values corresponding to the features.
    :type importances: list or pd.Series
    :param title: Subplot title. Defaults to "".
    :type title: str, optional
    :param xlabel: Label for the x-axis. Defaults to "".
    :type xlabel: str, optional
    :param ylabel: Label for the y-axis. Defaults to "".
    :type ylabel: str, optional
    """

    bars = ax.barh(features, importances, color="steelblue")
    ax.invert_yaxis()

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    xmin = min(importances)
    xmax = max(importances)
    # Avoid a zero-width axis when all importances are equal (e.g. all 0)
    x_range = (xmax - xmin) or (abs(xmax) or 1)

    xlim_min = xmin - (x_range * 0.12) if xmin < 0 else 0
    xlim_max = xmax + (x_range * 0.12) if xmax > 0 else x_range * 0.12

    ax.set_xlim(xlim_min, xlim_max)

    for bar, val in zip(bars, importances):
        if val >= 0:
            text_x = val + (x_range * 0.01)
            text_ha = "left"
        else:
            text_x = val - (x_range * 0.01)
            text_ha = "right"

        ax.text(
            text_x,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            ha=text_ha,
        )


def visualize_explanations(analysis_results: Path, output_dir: Path) -> None:
    """Visualize permutation feature importance or counterfactual explanations and save plots.
    This function loads analysis results from a JSON file (results of all model outputs keyed
    by target), determines whether the results are from permutation feature importance or
    counterfactual analysis, sorts the features by importance per target, and creates a
    single figure with one horizontal bar subplot per target, in a row (1 x N grid).

    :param analysis_results: Path to the JSON file containing analysis results.
    :type analysis_results: str or Path
    :param output_dir: Directory where the generated plots will be saved.
    :type output_dir: str or Path
    :raises ValueError: If the input data does not contain expected keys for permutation feature
                        importance or counterfactual analysis.
    """

    raw_data = load_json(analysis_results)

    if not (isinstance(raw_data, dict) and isinstance(raw_data.get("results"), dict)
            and raw_data["results"]):
        raise ValueError(
            "Invalid data passed. Expected a 'results' key with per-target analysis results."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = raw_data.get("metadata", {})
    sensitivity = metadata.get("sensitivity")
    method_from_metadata = metadata.get("method")
    results_per_target: Dict[str, List[Dict]] = raw_data["results"]
    targets = list(results_per_target.keys())

    first_results = results_per_target[targets[0]]
    if is_feature_permulation_results(first_results):
        method = "feature_permutation" if method_from_metadata is None else method_from_metadata
        sort_column = "Permutation_Importance"
        explanation_text = ("Positive values indicate features that improve model performance; "
                            "Negative values indicate features that degrade model performance when used by the model.")
    elif is_counterfactuals(first_results):
        method = "counterfactuals" if method_from_metadata is None else method_from_metadata
        sort_column = "Counterfactuals_Importance"
        explanation_text = (
            "Shows which characteristics would need to change to alter the model's prediction for each outcome; "
            "higher values indicate features that are key drivers of the model's decisions")
    else:
        raise ValueError(
            "Invalid data passed. Expected keys were not found in analysis results."
        )

    formatted_method = method.replace('_', ' ').title()
    if sensitivity is not None:
        title = f'Sensitivity [0,1]: {sensitivity}, Methodology: {formatted_method}'
    else:
        title = f"{formatted_method} Importance Analysis"

    n_cols = len(targets)
    fig, axes = plt.subplots(1, n_cols, figsize=(8 * n_cols, 6), squeeze=False)
    fig.suptitle(title, fontsize=16, fontweight="bold")

    for col, target in enumerate(targets):
        target_df = pd.DataFrame(results_per_target[target])
        target_df.sort_values(by=sort_column, ascending=False, inplace=True)

        plot_importances(
            ax=axes[0][col],
            features=target_df["Feature"].to_list(),
            importances=target_df[sort_column].to_list(),
            title=target_label(target),
            xlabel="Importance",
            ylabel="Feature" if col == 0 else "",
        )

    fig.text(0.5, 0.01, explanation_text, ha='center', fontsize=10,
             style='italic', color='#555555', wrap=True)
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])

    output_path = output_dir.joinpath(f"{formatted_method} Importance.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Plots stored in {output_dir}")


def main() -> None:
    """Entry point for visualizing explainability analysis results.
    Parses command-line arguments to specify the analysis results JSON file
    and the output directory, then calls `visualize_explanations` to generate
    and save the feature importance plots.
    """

    parser = argparse.ArgumentParser(
        description="Visualize explainability analysis results for ASCOPD model predictions"
    )
    parser.add_argument(
        "--analysis_results",
        required=True,
        help="Analysis JSON file path",
    )
    parser.add_argument(
        "--output", default="output", help="Output dir for visualizations"
    )

    args = parser.parse_args()

    visualize_explanations(
        analysis_results=Path(args.analysis_results), output_dir=Path(args.output)
    )


if __name__ == "__main__":
    main()
