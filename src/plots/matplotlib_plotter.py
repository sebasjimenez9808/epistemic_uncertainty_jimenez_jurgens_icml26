from typing import List
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
import matplotlib as mpl

from plots.matplotlib_traces import (
    create_subplots, plot_scatter, plot_line, plot_fill_between, finalize_layout
)
from src.models.plots.uncertainty import ModelManager


@dataclass
class ModelPlotUncertaintiesData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    conditional_exp: np.ndarray
    noise: np.ndarray
    predictions_mean: np.ndarray
    aleatoric_uncertainty: np.ndarray
    epistemic_uncertainty: np.ndarray
    y_test: np.ndarray
    bias: np.ndarray
    data_variability: np.ndarray


@dataclass
class ModelPlotBiasData:
    models_list: List[ModelPlotUncertaintiesData]


def get_model_data(model_manager: ModelManager, model_name: str = None, index: int = 0,
                   aleatoric_unc_key: str = 'aleatoric_uncertainty_variance',
                   epistemic_unc_key: str = 'epistemic_uncertainty_variance') -> ModelPlotUncertaintiesData:
    data_obj = model_manager.data_object[index]
    model_obj = model_manager.models[model_name].model if model_name else model_manager.models.values[index].model

    return ModelPlotUncertaintiesData(
        x_train=data_obj.x_train,
        y_train=data_obj.y_train,
        x_test=data_obj.x_test,
        y_test=data_obj.y_test,
        conditional_exp=data_obj.denoised_labels,
        noise=np.sqrt(data_obj.noise),
        predictions_mean=model_manager.vectorized_estimates['predictions_mean']['mean']
        if model_manager.vectorized_estimates else model_obj['predictions_mean'],
        aleatoric_uncertainty=np.sqrt(model_obj[aleatoric_unc_key]),
        epistemic_uncertainty=np.sqrt(model_manager.vectorized_estimates['epistemic_uncertainty_variance']['mean'])
        if model_manager.vectorized_estimates else np.sqrt(model_obj[epistemic_unc_key]),
        bias=model_manager.squared_bias if model_manager.squared_bias else None,
        data_variability=np.sqrt(model_manager.data_variability['mean_data_variability'])
        if model_manager.data_variability else None
    )


def get_bias_data(model_managers: List[ModelManager]) -> ModelPlotBiasData:
    return ModelPlotBiasData([
        get_model_data(manager, manager.list_models()[0], index=0)
        for manager in model_managers
    ])


# === LEGEND LABELS ===

legend_labels = {
    "train": "Train Data",
    "test": r"$p(y|x)$",
    "pred": r"$\hat{p}(y|x)$",
    "aleatoric": r"$\hat{\sigma}^2_{y|x} - CI_{95}$",
    "epistemic": r"EU - " + r"$CI_{95}$",
    "noise": r"$\sigma^2_{y|x} - CI_{95}$",
    "proc": r"$CI_{Procedural}$",
    "variability": r"$CI_{Total}$",
    "epistemic_entropy": r"$H(\mathbb{E}[\hat{p}(y|x)]) - \mathbb{E}[H(\hat{p}(y|x))]$",
    "aleatoric_entropy": r"$\mathbb{E}[H(\hat{p}(y|x))]$",
    "aleatoric_true_entropy": r"$H(p(y|x))$",
    "total_entropy": r"$H(\mathbb{E}[y|x])$",
}


# === PLOTTING FUNCTIONS ===

def plot_uncertainties_by_sample_size_plt(model_manager: ModelManager,
                                          titles_for_subplots: List[str],
                                          fontsize: int = 14,
                                          figsize=(16, 8),
                                          save_path: str = None):
    n_plots = len(model_manager.models)
    fig, axes = create_subplots(rows=2, cols=n_plots, figsize=figsize)
    model_names = model_manager.list_models()

    for i, model_name in enumerate(model_names):
        data = get_model_data(model_manager, model_name, index=i)

        ax1, ax2 = axes[0][i], axes[1][i]

        # Row 1: Aleatoric
        plot_scatter(ax1, data.x_train, data.y_train, {
            "label": legend_labels["train"], "marker": "x", "color": "blue", "alpha": 0.3
        })
        plot_line(ax1, data.x_test, data.conditional_exp, {
            "label": legend_labels["test"], "color": "black", "linestyle": "--", "alpha": 0.75
        })
        plot_line(ax1, data.x_test, data.predictions_mean, {
            "label": legend_labels["pred"], "color": "black"
        })
        plot_fill_between(ax1, data.x_test,
                          data.predictions_mean - 2 * data.aleatoric_uncertainty,
                          data.predictions_mean + 2 * data.aleatoric_uncertainty, {
                              "label": legend_labels["aleatoric"], "color": "blue", "alpha": 0.3
                          })
        plot_fill_between(ax1, data.x_test,
                          data.conditional_exp - 2 * data.noise,
                          data.conditional_exp + 2 * data.noise, {
                              "label": legend_labels["noise"], "color": "gray", "alpha": 0.3
                          })
        ax1.set_title(titles_for_subplots[i], fontsize=fontsize,
                      fontweight='bold')
        ax2.set_title(titles_for_subplots[i + 1], fontsize=fontsize,
                      fontweight='bold')

        # Row 2: Epistemic
        plot_line(ax2, data.x_test, data.conditional_exp, {
            "label": legend_labels["test"], "color": "black", "linestyle": "--", "alpha": 0.75
        })
        plot_line(ax2, data.x_test, data.predictions_mean, {
            "label": legend_labels["pred"], "color": "black"
        })
        plot_fill_between(ax2, data.x_test,
                          data.predictions_mean - 2 * data.epistemic_uncertainty,
                          data.predictions_mean + 2 * data.epistemic_uncertainty, {
                              "label": legend_labels["epistemic"], "color": "green", "alpha": 0.4
                          })

    for row in axes:
        for ax in row:
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.legend(fontsize=fontsize)

    finalize_layout(fig, axes, title="Uncertainty Plots", fontsize=fontsize,
                    row_subtitles=["Aleatoric", "Epistemic"])

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', transparent=True)

    plt.show()


def plot_predictions_and_biases_plt(model_managers: List[ModelManager],
                                    titles_for_subplots: List[str],
                                    fontsize: int = 14,
                                    figsize: tuple = (16, 5),
                                    save_path: str = None):
    n_models = len(model_managers)
    fig, axes = create_subplots(rows=1, cols=n_models, figsize=figsize)
    bias_data = get_bias_data(model_managers)

    for i in range(n_models):
        data = bias_data.models_list[i]
        ax = axes[0][i]

        plot_scatter(ax, data.x_train, data.y_train, {
            "label": legend_labels["train"], "marker": "x", "color": "blue", "alpha": 0.3
        })
        plot_line(ax, data.x_test, data.conditional_exp, {
            "label": legend_labels["test"], "color": "black", "linestyle": "--", "alpha": 0.75
        })
        plot_line(ax, data.x_test, data.predictions_mean, {
            "label": legend_labels["pred"], "color": "black"
        })
        plot_fill_between(ax, data.x_test,
                          data.predictions_mean - 2 * data.epistemic_uncertainty - 2 * data.data_variability,
                          data.predictions_mean + 2 * data.epistemic_uncertainty + 2 * data.data_variability, {
                              "label": legend_labels["variability"], "color": "tab:blue", "alpha": 0.3
                          })
        plot_fill_between(ax, data.x_test,
                          data.predictions_mean - 2 * data.epistemic_uncertainty,
                          data.predictions_mean + 2 * data.epistemic_uncertainty, {
                              "label": legend_labels["proc"], "color": "tab:green", "alpha": 0.3
                          })
        ax.set_title(titles_for_subplots[i], fontsize=24)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend()

    finalize_layout(fig, axes, title="Predictions and Biases", fontsize=fontsize)

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')

    plt.show()


def plot_uncertainties_by_sample_size_plt_figure(model_manager: ModelManager,
                                                 titles_for_subplots: List[str],
                                                 fontsize: int = 14,
                                                 figsize=(16, 8),
                                                 save_path: str = None):
    n_plots = len(model_manager.models)
    fig, axes = create_subplots(rows=1, cols=2, figsize=figsize)
    model_names = model_manager.list_models()

    for i, model_name in enumerate(model_names):
        data = get_model_data(model_manager, model_name, index=i)

        ax1, ax2 = axes[i][0], axes[i][1]

        # Row 1: Aleatoric
        plot_scatter(ax1, data.x_train, data.y_train, {
            "label": legend_labels["train"], "marker": "x", "color": "blue", "alpha": 0.3
        })
        plot_line(ax1, data.x_test, data.conditional_exp, {
            "label": legend_labels["pred"], "color": "black",  # "linestyle": "--", "alpha": 0.75
        })

        plot_fill_between(ax1, data.x_test,
                          data.conditional_exp - 2 * data.noise,
                          data.conditional_exp + 2 * data.noise, {
                              "label": legend_labels["aleatoric"], "color": "blue", "alpha": 0.3
                          })
        ax1.set_title(titles_for_subplots[i], fontsize=fontsize,
                      fontweight='bold')
        ax2.set_title(titles_for_subplots[i + 1], fontsize=fontsize,
                      fontweight='bold')

        # Row 2: Epistemic
        plot_scatter(ax2, data.x_train, data.y_train, {
            "label": legend_labels["train"], "marker": "x", "color": "blue", "alpha": 0.3
        })

        plot_line(ax2, data.x_test, data.predictions_mean, {
            # "label": legend_labels["pred"],
            "color": "black"
        })
        plot_fill_between(ax2, data.x_test,
                          data.predictions_mean - 2 * data.aleatoric_uncertainty,
                          data.predictions_mean + 2 * data.aleatoric_uncertainty, {
                              # "label": legend_labels["aleatoric"],
                              "color": "blue", "alpha": 0.3
                          })

    for row in axes:
        for ax in row:
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.legend(fontsize=fontsize)

    finalize_layout(fig, axes, title="Uncertainty Plots", fontsize=fontsize,
                    row_subtitles=["Noise", "Aleatoric"])

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', transparent=True)

    plt.show()


def plot_figure_three(model_manager: ModelManager,
                      titles_for_subplots: List[str],
                      fontsize: int = 14,
                      figsize=(16, 8),
                      save_path: str = None):
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 7))
    # axes as (rows, cols) = (2, 1)
    axes = np.array(ax).reshape(2, 1)

    model_names = model_manager.list_models()

    # ---- plot both panels ----
    # for i, model_name in enumerate(model_names):
    i = 0
    model_name = model_names[0]
    data = get_model_data(model_manager, model_name, index=i)

    ax1, ax2 = axes[0, i], axes[1, i]

    # Row 1: Aleatoric
    plot_scatter(ax1, data.x_train, data.y_train, {
        "label": legend_labels["train"], "marker": "x", "color": "blue", "alpha": 0.3
    })
    plot_line(ax1, data.x_test, data.conditional_exp, {
        "label": legend_labels["test"], "color": "black", "linestyle": "--", "alpha": 0.75
    })
    plot_line(ax1, data.x_test, data.predictions_mean, {
        "label": legend_labels["pred"], "color": "black"
    })
    plot_fill_between(ax1, data.x_test,
                      data.predictions_mean - 2 * data.aleatoric_uncertainty,
                      data.predictions_mean + 2 * data.aleatoric_uncertainty, {
                          "label": legend_labels["aleatoric"], "color": "blue", "alpha": 0.3
                      })
    plot_fill_between(ax1, data.x_test,
                      data.conditional_exp - 2 * data.noise,
                      data.conditional_exp + 2 * data.noise, {
                          "label": legend_labels["noise"], "color": "gray", "alpha": 0.3
                      })

    # Titles (2 rows, 1 col -> use i=0)
    # ax1.set_title(titles_for_subplots[0], fontsize=fontsize, fontweight='bold', pad=-5)
    ax1.set_title("")  # disable normal title
    ax1.text(
        0.5, 0.8, titles_for_subplots[0],
        transform=ax1.transAxes,
        ha='center', va='bottom',
        fontsize=fontsize, fontweight='bold'
    )
    # ax2.set_title(titles_for_subplots[1], fontsize=fontsize, fontweight='bold')
    ax2.set_title("")  # disable normal title
    ax2.text(
        0.5, 0.8, titles_for_subplots[1],
        transform=ax2.transAxes,
        ha='center', va='bottom',
        fontsize=fontsize, fontweight='bold'
    )

    # Row 2: Epistemic
    plot_line(ax2, data.x_test, data.conditional_exp, {
        "label": legend_labels["test"], "color": "black", "linestyle": "--", "alpha": 0.75
    })
    plot_line(ax2, data.x_test, data.predictions_mean, {
        "label": legend_labels["pred"], "color": "black"
    })
    plot_fill_between(ax2, data.x_test,
                      data.predictions_mean - 2 * data.epistemic_uncertainty,
                      data.predictions_mean + 2 * data.epistemic_uncertainty, {
                          "label": legend_labels["epistemic"], "color": "green", "alpha": 0.4
                      })

    # ---- styling for both axes ----
    fontsize = 15
    for r in range(axes.shape[0]):
        for c in range(axes.shape[1]):
            a = axes[r, c]
            a.set_facecolor('none')
            a.tick_params(labelsize=fontsize)
            a.spines['top'].set_visible(False)
            a.spines['right'].set_visible(False)

            a.set_xlim(0.16, 1.02)
            a.set_ylim(-2, 2)

            a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            a.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"],
                              fontsize=fontsize, fontweight='bold')

            a.set_yticks([-2, 0, 2])
            a.set_yticklabels(["-2", "0", "2"], fontsize=14, fontweight='bold')

            a.set_xlabel(r"$x$", fontsize=fontsize)
            a.set_ylabel(r"$y$", fontsize=fontsize)

    # ------------------------------------------------------------
    # IMPORTANT: build legends from ONE axis that contains ALL items
    # Use the TOP axis (row 0) because it has train/test/pred + aleatoric/noise.
    # (Bottom axis lacks train scatter and aleatoric/noise.)
    # ------------------------------------------------------------
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # add handles and labels from bottom axis as well
    handles_b, labels_b = axes[1, 0].get_legend_handles_labels()
    handles.extend(handles_b)
    labels.extend(labels_b)

    # If you want to de-duplicate labels (common with repeated calls):
    seen = set()
    handles_u, labels_u = [], []
    for h, lab in zip(handles, labels):
        if lab not in seen:
            handles_u.append(h)
            labels_u.append(lab)
            seen.add(lab)
    handles, labels = handles_u, labels_u

    # Split: first 3 in top legend, rest in bottom legend
    handles_top, labels_top = handles[:3], labels[:3]
    handles_bottom, labels_bottom = handles[3:], labels[3:]

    # Top legend (figure-level)
    fig.legend(
        handles_top, labels_top,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=16,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0
    )

    # Bottom legend (figure-level)
    fig.legend(
        handles_bottom, labels_bottom,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.06),  # tweak if needed for a 2-row figure
        ncol=3,
        fontsize=16,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0
    )

    # Reserve room for the legends (2-row figure usually needs more bottom space)
    fig.subplots_adjust(top=0.90, bottom=0.18, hspace=0.35)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=400)

    plt.show()


def plot_figure_three_classification(x_values: np.ndarray,
                                     y_values: np.ndarray,
                                     cond_exp: np.ndarray,
                                     true_entropy: np.ndarray,
                                     mean_predictions: np.ndarray,
                                     mean_entropy: np.ndarray,
                                     entropy_of_mean: np.ndarray,
                                     epistemic_entropy: np.ndarray,
                                     titles_for_subplots: List[str],
                                     fontsize: int = 14,
                                     figsize=(16, 8),
                                     save_path: str = None):
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 7))
    # axes as (rows, cols) = (2, 1)
    axes = np.array(ax).reshape(2, 1)

    # ---- plot both panels ----
    # for i, model_name in enumerate(model_names):
    i = 0

    ax1, ax2 = axes[0, i], axes[1, i]

    # Row 1: Aleatoric
    plot_scatter(ax1, x_values, y_values, {
        "label": legend_labels["train"], "marker": "x", "color": "blue", "alpha": 0.3
    })
    plot_line(ax1, x_values, cond_exp, {
        "label": legend_labels["test"], "color": "black", "linestyle": "--", "alpha": 0.75
    })
    plot_line(ax1, x_values, mean_predictions, {
        "label": legend_labels["pred"], "color": "black"
    })
    plot_fill_between(ax1, x_values,
                      mean_predictions - 2 * mean_entropy,
                      mean_predictions + 2 * mean_entropy, {
                          "label": legend_labels["aleatoric"], "color": "blue", "alpha": 0.3
                      })
    plot_fill_between(ax1, x_values,
                      cond_exp - 2 * true_entropy,
                      cond_exp + 2 * true_entropy, {
                          "label": legend_labels["noise"], "color": "gray", "alpha": 0.3
                      })

    # Titles (2 rows, 1 col -> use i=0)
    # ax1.set_title(titles_for_subplots[0], fontsize=fontsize, fontweight='bold', pad=-5)
    ax1.set_title("")  # disable normal title
    ax1.text(
        0.5, 0.8, titles_for_subplots[0],
        transform=ax1.transAxes,
        ha='center', va='bottom',
        fontsize=fontsize, fontweight='bold'
    )
    # ax2.set_title(titles_for_subplots[1], fontsize=fontsize, fontweight='bold')
    ax2.set_title("")  # disable normal title
    ax2.text(
        0.5, 0.8, titles_for_subplots[1],
        transform=ax2.transAxes,
        ha='center', va='bottom',
        fontsize=fontsize, fontweight='bold'
    )

    # Row 2: Epistemic
    plot_line(ax2, x_values, cond_exp, {
        "label": legend_labels["test"], "color": "black", "linestyle": "--", "alpha": 0.75
    })
    plot_line(ax2, x_values, mean_predictions, {
        "label": legend_labels["pred"], "color": "black"
    })
    plot_fill_between(ax2, x_values,
                      mean_predictions - 2 * epistemic_entropy,
                      mean_predictions + 2 * epistemic_entropy, {
                          "label": legend_labels["epistemic"], "color": "green", "alpha": 0.4
                      })

    # ---- styling for both axes ----
    fontsize = 15
    for r in range(axes.shape[0]):
        for c in range(axes.shape[1]):
            a = axes[r, c]
            a.set_facecolor('none')
            a.tick_params(labelsize=fontsize)
            a.spines['top'].set_visible(False)
            a.spines['right'].set_visible(False)

            a.set_xlim(0.16, 1.02)
            a.set_ylim(0, 1.1)

            a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            a.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"],
                              fontsize=fontsize, fontweight='bold')

            a.set_yticks([0, 1])
            a.set_yticklabels(["0", "1"], fontsize=14, fontweight='bold')

            a.set_xlabel(r"$x$", fontsize=fontsize)
            a.set_ylabel(r"$y$", fontsize=fontsize)

    # ------------------------------------------------------------
    # IMPORTANT: build legends from ONE axis that contains ALL items
    # Use the TOP axis (row 0) because it has train/test/pred + aleatoric/noise.
    # (Bottom axis lacks train scatter and aleatoric/noise.)
    # ------------------------------------------------------------
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # add handles and labels from bottom axis as well
    handles_b, labels_b = axes[1, 0].get_legend_handles_labels()
    handles.extend(handles_b)
    labels.extend(labels_b)

    # If you want to de-duplicate labels (common with repeated calls):
    seen = set()
    handles_u, labels_u = [], []
    for h, lab in zip(handles, labels):
        if lab not in seen:
            handles_u.append(h)
            labels_u.append(lab)
            seen.add(lab)
    handles, labels = handles_u, labels_u

    # Split: first 3 in top legend, rest in bottom legend
    handles_top, labels_top = handles[:3], labels[:3]
    handles_bottom, labels_bottom = handles[3:], labels[3:]

    # Top legend (figure-level)
    fig.legend(
        handles_top, labels_top,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.08),
        ncol=3,
        fontsize=16,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0
    )

    # Bottom legend (figure-level)
    fig.legend(
        handles_bottom, labels_bottom,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.06),  # tweak if needed for a 2-row figure
        ncol=3,
        fontsize=16,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0
    )

    # Reserve room for the legends (2-row figure usually needs more bottom space)
    fig.subplots_adjust(top=0.90, bottom=0.18, hspace=0.35)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=400)

    plt.show()


def figure_4_classification(x_values: np.ndarray,
                            y_values: np.ndarray,
                            cond_exp: np.ndarray,
                            proc_and_data: np.ndarray,
                            mean_predictions: np.ndarray,
                            epistemic_entropy: np.ndarray,
                            path: str):
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Computer Modern']
    mpl.rcParams['mathtext.fontset'] = 'cm'
    mpl.rcParams['text.latex.preamble'] = r'\usepackage{amsfonts}'

    legend_labels = {
        "train": "Train Data",
        "test": r"$\mathbb{E}[y|x]$",
        "pred": r"$\hat{f}(x)$",
        "aleatoric": r"$\hat{\sigma}^2_{y|x} - CI_{95}$",
        "epistemic": r"EU - " + r"$CI_{95}$",
        "noise": r"$\sigma^2_{y|x} - CI_{95}$",
        "proc": r"$CI$ - Deep Ensemble",
        "variability": r"$CI$ - Total",
    }

    # -----------------------
    # Your plotting (as given)
    # -----------------------
    fig, ax = plt.subplots(figsize=(6.5, 3.5))

    plot_scatter(ax, x_values, y_values, {
        "label": legend_labels["train"], "marker": "x", "color": "blue", "alpha": 0.3
    })
    plot_line(ax, x_values, cond_exp, {
        "label": legend_labels["test"], "color": "black", "linestyle": "--", "alpha": 0.75
    })
    plot_line(ax, x_values, mean_predictions, {
        "label": legend_labels["pred"], "color": "black"
    })
    plot_fill_between(ax, x_values,
                      mean_predictions - 2 * proc_and_data,
                      mean_predictions + 2 * proc_and_data, {
                          "label": legend_labels["variability"], "color": "tab:blue", "alpha": 0.3
                      })
    plot_fill_between(ax, x_values,
                      mean_predictions - 2 * np.sqrt(epistemic_entropy),
                      mean_predictions + 2 * np.sqrt(epistemic_entropy), {
                          "label": r"$CI$ - Deep Ensemble", "color": "tab:green", "alpha": 0.3
                      })

    # -----------------------
    # Axes formatting (as given)
    # -----------------------
    fontsize = 15

    ax.set_facecolor('none')
    ax.tick_params(labelsize=fontsize)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.set_xlim(0.16, 1.02)
    ax.set_ylim(-2, 2)

    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=fontsize, fontweight='bold')

    ax.set_yticks([-2, 0, 2])
    ax.set_yticklabels(["-2", "0", "2"], fontsize=14, fontweight='bold')

    ax.set_xlabel(r"$x$", fontsize=fontsize)
    ax.set_ylabel(r"$y$", fontsize=fontsize)

    # ---------------------------------------------------------
    # OPTION A: split legends using FIGURE legends (fig.legend)
    # ---------------------------------------------------------
    # IMPORTANT: do NOT call ax.legend() at all.

    handles, labels = ax.get_legend_handles_labels()

    # Split: first 3 inside/top row, rest below
    handles_top, labels_top = handles[:3], labels[:3]
    handles_bottom, labels_bottom = handles[3:], labels[3:]

    # Top legend (figure-level)
    fig.legend(
        handles_top, labels_top,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=16,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0
    )

    # Bottom legend (figure-level)
    fig.legend(
        handles_bottom, labels_bottom,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        fontsize=16,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0
    )

    # Make room for legends (tune these two numbers as needed)
    fig.subplots_adjust(top=0.82, bottom=0.25)

    # If you still want it, it's fine here; legends are figure-level.
    plt.tight_layout()

    fig.savefig(path, bbox_inches='tight', dpi=400)
    plt.show()


def plot_rebuttal_classification(x_values: np.ndarray,
                                 y_values: np.ndarray,
                                 cond_exp: np.ndarray,
                                 true_entropy: np.ndarray,
                                 mean_predictions: np.ndarray,
                                 mean_entropy: np.ndarray,
                                 epistemic_entropy: np.ndarray,
                                 titles_for_subplots: List[str],
                                 fontsize: int = 14,
                                 figsize=(16, 8),
                                 save_path: str = None):
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Computer Modern']
    mpl.rcParams['mathtext.fontset'] = 'cm'
    mpl.rcParams['text.latex.preamble'] = r'\usepackage{amsfonts}'

    fig, ax = plt.subplots(2, 1, figsize=(6.5, 7))
    # axes as (rows, cols) = (2, 1)
    axes = np.array(ax).reshape(2, 1)

    # ---- plot both panels ----
    # for i, model_name in enumerate(model_names):
    i = 0

    ax1, ax2 = axes[0, i], axes[1, i]

    # Row 1: Aleatoric
    plot_scatter(ax1, x_values, y_values, {
        "label": legend_labels["train"], "marker": "x", "color": "blue", "alpha": 0.3
    })
    plot_line(ax1, x_values, cond_exp, {
        "label": legend_labels["test"], "color": "black", "linestyle": "--", "alpha": 0.75
    })
    plot_line(ax1, x_values, mean_predictions, {
        "label": legend_labels["pred"], "color": "black"
    })

    ax1.set_title("")  # disable normal title
    ax1.text(
        0.5, 0.8, titles_for_subplots[0],
        transform=ax1.transAxes,
        ha='center', va='bottom',
        fontsize=fontsize, fontweight='bold'
    )

    ax2.set_title("")  # disable normal title
    ax2.text(
        0.5, 0.8, titles_for_subplots[1],
        transform=ax2.transAxes,
        ha='center', va='bottom',
        fontsize=fontsize, fontweight='bold'
    )

    # Row 2: Epistemic
    plot_line(ax2, x_values, epistemic_entropy, {
        "label": legend_labels["epistemic_entropy"], "color": "tab:blue"
    })
    plot_line(ax2, x_values, mean_entropy, {
        "label": legend_labels["aleatoric_entropy"], "color": "tab:green"
    })
    plot_line(ax2, x_values, true_entropy, {
        "label": legend_labels["aleatoric_true_entropy"], "color": "tab:green", "alpha": 0.75, "linestyle": "--"
    })


    # ---- styling for both axes ----
    fontsize = 15
    for r in range(axes.shape[0]):
        # set 1 as the limit for y axis in first figure and 0.5 for second figure
        y_lim_max = 1.1 if r == 0 else 0.6
        for c in range(axes.shape[1]):
            a = axes[r, c]
            a.set_facecolor('none')
            a.tick_params(labelsize=fontsize)
            a.spines['top'].set_visible(False)
            a.spines['right'].set_visible(False)

            a.set_xlim(0.16, 1.02)
            a.set_ylim(0, 1.1)

            a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            a.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"],
                              fontsize=fontsize, fontweight='bold')

            a.set_yticks([0, 1])
            a.set_yticklabels(["0", "1"], fontsize=14, fontweight='bold')

            a.set_xlabel(r"$x$", fontsize=fontsize)
            a.set_ylabel(r"$y$", fontsize=fontsize)

    # ------------------------------------------------------------
    # IMPORTANT: build legends from ONE axis that contains ALL items
    # Use the TOP axis (row 0) because it has train/test/pred + aleatoric/noise.
    # (Bottom axis lacks train scatter and aleatoric/noise.)
    # ------------------------------------------------------------
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # add handles and labels from bottom axis as well
    handles_b, labels_b = axes[1, 0].get_legend_handles_labels()
    handles.extend(handles_b)
    labels.extend(labels_b)

    # If you want to de-duplicate labels (common with repeated calls):
    seen = set()
    handles_u, labels_u = [], []
    for h, lab in zip(handles, labels):
        if lab not in seen:
            handles_u.append(h)
            labels_u.append(lab)
            seen.add(lab)
    handles, labels = handles_u, labels_u

    # Split: first 3 in top legend, rest in bottom legend
    handles_top, labels_top = handles[:3], labels[:3]
    handles_bottom, labels_bottom = handles[3:], labels[3:]

    # Top legend (figure-level)
    fig.legend(
        handles_top, labels_top,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.08),
        ncol=3,
        fontsize=16,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0
    )

    # Bottom legend (figure-level)
    fig.legend(
        handles_bottom, labels_bottom,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.06),  # tweak if needed for a 2-row figure
        ncol=3,
        fontsize=16,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0
    )

    # Reserve room for the legends (2-row figure usually needs more bottom space)
    fig.subplots_adjust(top=0.90, bottom=0.18, hspace=0.35)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=400)

    plt.show()

def plot_rebuttal_classification_grid(
        plot_configs: List[dict],
        fontsize: int = 14,
        figsize=(20, 12),
        save_path: str = None):
    """
    plot_configs dicts now accept an optional key:
        - subtitle : str   model name shown between the two sub-axes of a panel
    """
    assert len(plot_configs) == 5, "Exactly 5 plot configs required."

    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Computer Modern']
    mpl.rcParams['mathtext.fontset'] = 'cm'
    mpl.rcParams['text.latex.preamble'] = r'\usepackage{amsfonts}'

    n_cols = 3

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        nrows=4, ncols=3,
        hspace=0.55,
        wspace=0.38,
        top=0.88,
        bottom=0.14,
        left=0.07,
        right=0.97,
    )

    def panel_axes(panel_idx):
        row_pair     = panel_idx // n_cols
        col          = panel_idx %  n_cols
        gs_row_start = row_pair * 2
        ax_top    = fig.add_subplot(gs[gs_row_start,     col])
        ax_bottom = fig.add_subplot(gs[gs_row_start + 1, col])
        return ax_top, ax_bottom

    all_handles, all_labels = [], []
    legend_collected = False

    for panel_idx, cfg in enumerate(plot_configs):
        x_values          = cfg['x_values']
        y_values          = cfg['y_values']
        cond_exp          = cfg['cond_exp']
        true_entropy      = cfg['true_entropy']
        mean_predictions  = cfg['mean_predictions']
        mean_entropy      = cfg['mean_entropy']
        epistemic_entropy = cfg['epistemic_entropy']
        titles            = cfg['titles_for_subplots']
        subtitle          = cfg.get('subtitle', '')       # ← model name

        ax1, ax2 = panel_axes(panel_idx)

        # ── Row 1 ───────────────────────────────────────────────────────
        plot_scatter(ax1, x_values, y_values, {
            "label": legend_labels["train"], "marker": "x",
            "color": "blue", "alpha": 0.3
        })
        plot_line(ax1, x_values, cond_exp, {
            "label": legend_labels["test"], "color": "black",
            "linestyle": "--", "alpha": 0.75
        })
        plot_line(ax1, x_values, mean_predictions, {
            "label": legend_labels["pred"], "color": "black"
        })

        # ── Row 2 ───────────────────────────────────────────────────────
        plot_line(ax2, x_values, epistemic_entropy, {
            "label": legend_labels["epistemic_entropy"], "color": "tab:green", "alpha": 0.75,
        })
        plot_line(ax2, x_values, mean_entropy, {
            "label": legend_labels["aleatoric_entropy"], "color": "tab:blue", "alpha": 0.75,
        })
        plot_line(ax2, x_values, true_entropy, {
            "label": legend_labels["aleatoric_true_entropy"],
            "color": "tab:blue", "alpha": 0.3, "linestyle": "--"
        })

        # ── In-panel titles ─────────────────────────────────────────────
        for ax, title in zip([ax1, ax2], titles):
            ax.set_title("")
            ax.text(0.5, 0.82, title,
                    transform=ax.transAxes,
                    ha='center', va='bottom',
                    fontsize=fontsize, fontweight='bold')

        # ── Model subtitle between the two sub-axes ──────────────────────
        if subtitle:
            # Place it just above ax2 (the bottom sub-axis of the panel),
            # in ax2's axis coordinates so it sits in the gap.
            ax2.text(
                0.5, 1, subtitle,
                transform=ax2.transAxes,
                ha='center', va='bottom',
                fontsize=fontsize - 1,
                fontstyle='italic',
                #color='dimgray',
            )

        # ── Shared styling ──────────────────────────────────────────────
        tick_fs = fontsize
        for a in [ax1, ax2]:
            a.set_facecolor('none')
            a.tick_params(labelsize=tick_fs)
            a.spines['top'].set_visible(False)
            a.spines['right'].set_visible(False)
            a.set_xlim(0.16, 1.02)
            a.set_ylim(0, 1.1)
            a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            a.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"],
                              fontsize=tick_fs, fontweight='bold')
            a.set_yticks([0, 1])
            a.set_yticklabels(["0", "1"], fontsize=tick_fs - 1, fontweight='bold')
            a.set_xlabel(r"$x$", fontsize=tick_fs)
            a.set_ylabel(r"$y$", fontsize=tick_fs)

        # ── Collect legend handles only once ────────────────────────────
        if not legend_collected:
            h1, l1 = ax1.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            seen, hu, lu = set(), [], []
            for h, lab in zip(h1 + h2, l1 + l2):
                if lab not in seen:
                    hu.append(h); lu.append(lab); seen.add(lab)
            all_handles, all_labels = hu, lu
            legend_collected = True



    # ── Create a blank axes in the 6th cell for the legend ──────────────
    row_pair = 4 // n_cols  # = 1  (bottom panel row)
    col = 4 % n_cols  # = 1... but we want col 2 (the empty slot)
    # The 6th slot is bottom panel row, col 2 → gs rows 2–3, col 2
    ax_legend = fig.add_subplot(gs[2:4, 2])
    ax_legend.set_axis_off()

    # Stack both groups inside the legend axes
    leg1 = ax_legend.legend(
        #handles_top, labels_top,
        all_handles, all_labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.0),
        ncol=1,
        fontsize=fontsize + 1,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        borderpad=0,
    )
    ax_legend.add_artist(leg1)  # keep leg1 when leg2 is added

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=400)

    plt.show()

def plot_rebuttal_classification_grid(
        plot_configs: List[dict],
        fontsize: int = 14,
        figsize=(20, 12),
        save_path: str = None):
    """
    plot_configs dicts now accept an optional key:
        - subtitle : str   model name shown between the two sub-axes of a panel
    """
    assert len(plot_configs) == 5, "Exactly 5 plot configs required."

    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Computer Modern']
    mpl.rcParams['mathtext.fontset'] = 'cm'
    mpl.rcParams['text.latex.preamble'] = r'\usepackage{amsfonts}'

    n_cols = 3

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        nrows=4, ncols=3,
        hspace=0.55,
        wspace=0.38,
        top=0.88,
        bottom=0.14,
        left=0.07,
        right=0.97,
    )

    def panel_axes(panel_idx):
        row_pair     = panel_idx // n_cols
        col          = panel_idx %  n_cols
        gs_row_start = row_pair * 2
        ax_top    = fig.add_subplot(gs[gs_row_start,     col])
        ax_bottom = fig.add_subplot(gs[gs_row_start + 1, col])
        return ax_top, ax_bottom

    all_handles, all_labels = [], []
    legend_collected = False

    for panel_idx, cfg in enumerate(plot_configs):
        x_values          = cfg['x_values']
        y_values          = cfg['y_values']
        cond_exp          = cfg['cond_exp']
        true_entropy      = cfg['true_entropy']
        mean_predictions  = cfg['mean_predictions']
        mean_entropy      = cfg['mean_entropy']
        epistemic_entropy = cfg['epistemic_entropy']
        titles            = cfg['titles_for_subplots']
        subtitle          = cfg.get('subtitle', '')

        ax1, ax2 = panel_axes(panel_idx)

        # ── Row 1 ───────────────────────────────────────────────────────
        plot_scatter(ax1, x_values, y_values, {
            "label": legend_labels["train"], "marker": "x",
            "color": "blue", "alpha": 0.3
        })
        plot_line(ax1, x_values, cond_exp, {
            "label": legend_labels["test"], "color": "black",
            "linestyle": "--", "alpha": 0.75
        })
        plot_line(ax1, x_values, mean_predictions, {
            "label": legend_labels["pred"], "color": "black"
        })

        # ── Row 2 ───────────────────────────────────────────────────────
        plot_line(ax2, x_values, epistemic_entropy, {
            "label": legend_labels["epistemic_entropy"], "color": "tab:green", "alpha": 0.75,
        })
        plot_line(ax2, x_values, mean_entropy, {
            "label": legend_labels["aleatoric_entropy"], "color": "tab:blue", "alpha": 0.75,
        })
        plot_line(ax2, x_values, true_entropy, {
            "label": legend_labels["aleatoric_true_entropy"],
            "color": "tab:blue", "alpha": 0.3, "linestyle": "--"
        })

        # ── In-panel titles ─────────────────────────────────────────────
        for ax, title in zip([ax1, ax2], titles):
            ax.set_title("")
            ax.text(0.5, 0.82, title,
                    transform=ax.transAxes,
                    ha='center', va='bottom',
                    fontsize=fontsize, fontweight='bold')

        # ── Model subtitle between the two sub-axes ──────────────────────
        if subtitle:
            ax2.text(
                0.5, 1, subtitle,
                transform=ax2.transAxes,
                ha='center', va='bottom',
                fontsize=fontsize - 1,
                fontstyle='italic',
            )

        # ── Determine if this panel is in the first column ───────────────
        is_first_col = (panel_idx % n_cols == 0)

        # ── Shared styling ──────────────────────────────────────────────
        tick_fs = fontsize
        for a in [ax1, ax2]:
            a.set_facecolor('none')
            a.tick_params(labelsize=tick_fs)
            a.spines['top'].set_visible(False)
            a.spines['right'].set_visible(False)
            a.set_xlim(0.16, 1.02)
            a.set_ylim(0, 1.1)
            a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            a.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"],
                              fontsize=tick_fs, fontweight='bold')
            a.set_yticks([0, 1])
            a.set_yticklabels(["0", "1"], fontsize=tick_fs - 1, fontweight='bold')
            a.set_xlabel(r"$x$", fontsize=tick_fs)

        # ── Y-axis labels: only first column, vertical, custom text ─────
        if is_first_col:
            ax1.set_ylabel(r"$p(y|x)$", fontsize=tick_fs, rotation=0, labelpad=28, va='center')
            ax2.set_ylabel("Uncertainties", fontsize=tick_fs, rotation=0, labelpad=42, va='center')
        else:
            ax1.set_ylabel("")
            ax2.set_ylabel("")

        # ── Collect legend handles only once ────────────────────────────
        if not legend_collected:
            h1, l1 = ax1.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            seen, hu, lu = set(), [], []
            for h, lab in zip(h1 + h2, l1 + l2):
                if lab not in seen:
                    hu.append(h); lu.append(lab); seen.add(lab)
            all_handles, all_labels = hu, lu
            legend_collected = True

    # ── Create a blank axes in the 6th cell for the legend ──────────────
    ax_legend = fig.add_subplot(gs[2:4, 2])
    ax_legend.set_axis_off()

    leg1 = ax_legend.legend(
        all_handles, all_labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.0),
        ncol=1,
        fontsize=fontsize + 1,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        borderpad=0,
    )
    ax_legend.add_artist(leg1)

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=400)

    plt.show()