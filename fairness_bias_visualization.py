import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from utils import load_json, target_label
from typing import Dict, List

AGE_COLORS = {
    '<40': '#66C2A5',
    '40-54': '#FC8D62',
    '55-69': '#8DA0CB',
    '70+': '#E78AC3'
}

AGE_GROUPS = ['<40', '40-54', '55-69', '70+']

# Upper y-axis limit for the rate plots (rates are in [0, 1], plus headroom for value labels)
Y_AXIS_TOP = 1.1

SEX_COLORS = {
    '0.0': '#FF69B4',
    '1.0': '#4169E1'
}


def format_method_name(method_name: str) -> str:
    """Format method name by capitalizing and removing underscores.

    :param method_name: Method name with underscores (e.g., 'equalized_odds').
    :type method_name: str
    :returns: Formatted method name (e.g., 'Equalized Odds').
    :rtype: str
    """
    return method_name.replace('_', ' ').title()


def extract_metric_data(target_data: Dict, demographic_key: str) -> tuple[Dict, Dict]:
    """Extract the FPR and prediction rate per group for one target and demographic.

    :param target_data: Fairness results of a single target.
    :type target_data: Dict
    :param demographic_key: The demographic attribute ('age' or 'Sex').
    :type demographic_key: str
    :returns: (fpr_data, prediction_data), each mapping group -> value.
    :rtype: tuple[Dict, Dict]
    """
    fpr_data = {}
    prediction_data = {}

    error_rates = (
        target_data.get('equalized_odds_metrics', {})
        .get(demographic_key, {})
        .get('error_rates_by_group', {})
    )
    for group, rates in error_rates.items():
        if 'false_positive_rate' in rates:
            fpr_data[group] = rates['false_positive_rate']

    pred_rates = (
        target_data.get('demographic_parity_metrics', {})
        .get(demographic_key, {})
        .get('prediction_rates_by_group', {})
    )
    for group, rate in pred_rates.items():
        prediction_data[group] = rate

    return fpr_data, prediction_data


def plot_group_bars(ax, group_data: Dict, demographic_key: str, title: str, ylabel: str,
                    empty_message: str) -> None:
    """Draw a bar chart of a metric per demographic group on the given axis.

    :param ax: Matplotlib axis to draw on.
    :param group_data: Mapping group -> metric value.
    :type group_data: Dict
    :param demographic_key: The demographic attribute ('age' or 'Sex').
    :type demographic_key: str
    :param title: Subplot title.
    :type title: str
    :param ylabel: Y-axis label.
    :type ylabel: str
    :param empty_message: Text shown when there is no data.
    :type empty_message: str
    """
    if not group_data:
        ax.text(0.5, 0.5, empty_message, ha='center', va='center')
        ax.axis('off')
        return

    color_map = AGE_COLORS if demographic_key == 'age' else SEX_COLORS

    groups = sorted(group_data.keys(), key=lambda x: (
        AGE_GROUPS.index(x) if x in AGE_GROUPS else 999) if demographic_key == 'age' else x)
    values = [group_data[g] for g in groups]
    colors = [color_map.get(g, '#4ECDC4') for g in groups]

    # Both metrics are rates in [0, 1]: use the same fixed y scale in every subplot so that
    # bars are comparable across outputs (rows) and metrics (columns). The headroom above 1
    # keeps the value labels of full-height bars inside the axis.
    top = Y_AXIS_TOP

    bars = ax.bar(groups, values, color=colors)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(demographic_key)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, top)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + top * 0.02,
            f'{val:.3f}',
            ha='center',
            va='bottom',
            fontsize=10
        )


def create_consolidated_visualization(data: Dict, demographic_key: str, output_dir: Path) -> None:
    """Create an Nx2 consolidated visualization for fairness and bias metrics,
    with one row per model output (target) and columns fairness / bias.

    :param data: Dictionary containing fairness analysis results for all targets.
    :type data: Dict
    :param demographic_key: The demographic attribute to visualize ('age' or 'Sex').
    :type demographic_key: str
    :param output_dir: Directory path to save the visualization.
    :type output_dir: Path
    """
    metadata = data.get('metadata', {})
    fairness_method_display = format_method_name(metadata.get('fairness_method', 'equalized_odds'))
    bias_method_display = format_method_name(metadata.get('bias_method', 'demographic_parity'))

    targets: List[str] = list(data.get('results', {}).keys())
    per_target = {t: extract_metric_data(data['results'][t], demographic_key) for t in targets}

    if not any(fpr or pred for fpr, pred in per_target.values()):
        print(f"No data available for demographic: {demographic_key}")
        return

    n_rows = len(targets)
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 6 * n_rows), squeeze=False)
    fig.suptitle(f'Fairness and Bias Analysis by {demographic_key}', fontsize=16, fontweight='bold')

    for row, target in enumerate(targets):
        fpr_data, prediction_data = per_target[target]
        label = target_label(target)

        plot_group_bars(
            axes[row][0], fpr_data, demographic_key,
            title=f'{label}\nFairness Calculation using {fairness_method_display}',
            ylabel='False Positive Rate',
            empty_message='No FPR data available',
        )
        plot_group_bars(
            axes[row][1], prediction_data, demographic_key,
            title=f'{label}\nBias Calculation using {bias_method_display}',
            ylabel='Prediction Rate',
            empty_message='No prediction data available',
        )

    # Explanations under each column (shared by all rows)
    fig.text(0.25, 0.01, 'Shows false positive rates across demographic groups; lower is better',
             ha='center', fontsize=10, style='italic', color='#555555')
    fig.text(0.75, 0.01,
             'How often the model predicts positive outcomes; similar values across groups indicate less bias',
             ha='center', fontsize=10, style='italic', color='#555555')

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])

    filename = f"fairness_bias_{demographic_key.lower()}.png"
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


def visualize_fairness_bias_analysis(analysis_results: Path, output_dir: Path) -> None:
    """Create consolidated visualizations for all fairness/bias metrics in the JSON results.

    :param analysis_results: Path to the JSON file with results.
    :type analysis_results: Path
    :param output_dir: Directory to save the plots.
    :type output_dir: Path
    """
    data = load_json(analysis_results)

    if 'results' not in data:
        raise ValueError("Invalid fairness results: expected a 'results' key with per-target metrics.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Demographic keys across all targets, in first-seen order
    demographic_keys = []
    for target_data in data['results'].values():
        for key in target_data.get('equalized_odds_metrics', {}).keys():
            if key not in demographic_keys:
                demographic_keys.append(key)

    for demographic_key in demographic_keys:
        create_consolidated_visualization(data, demographic_key, output_dir)

    print(f"All visualizations saved to {output_dir}")


def main() -> None:
    """Entry point for visualizing fairness and bias analysis results.
    Parses command-line arguments for the JSON file containing metrics
    and the output directory to save the visualizations.
    """
    parser = argparse.ArgumentParser(
        description="Visualize fairness and bias analysis results for ASCOPD model predictions"
    )
    parser.add_argument(
        "--analysis_results",
        default="fairness_analysis.json",
        help="Analysis JSON file path",
    )
    parser.add_argument(
        "--output", default="output", help="Output dir for visualizations"
    )

    args = parser.parse_args()

    visualize_fairness_bias_analysis(
        analysis_results=Path(args.analysis_results), output_dir=Path(args.output)
    )


if __name__ == "__main__":
    main()
