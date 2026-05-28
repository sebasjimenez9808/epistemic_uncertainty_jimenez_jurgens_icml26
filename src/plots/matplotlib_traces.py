from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl

# Apply layout and font configuration to match reference notebook
mpl.rcParams['text.usetex'] = True
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Computer Modern']
mpl.rcParams['mathtext.fontset'] = 'cm'
mpl.rcParams['text.latex.preamble'] = r'\usepackage{amsfonts}'

# === PLOT ELEMENTS ===

def create_subplots(rows: int, cols: int, figsize: Tuple[int, int]) -> Tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex='col', sharey='row')
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    if cols == 1:
        axes = np.expand_dims(axes, axis=1)
    return fig, axes

def plot_scatter(ax, x, y, config: Dict):
    ax.plot(
        x, y,
        linestyle='None',
        marker=config.get('marker', 'o'),
        color=config.get('color', 'black'),
        alpha=config.get('alpha', 1.0),
        label=config.get('label', None),
        markersize=config.get('size', 6)
    )

def plot_line(ax, x, y, config: Dict):
    ax.plot(
        x, y,
        linestyle=config.get('linestyle', '-'),
        color=config.get('color', 'black'),
        linewidth=config.get('linewidth', 2),
        alpha=config.get('alpha', 1.0),
        label=config.get('label', None)
    )

def plot_fill_between(ax, x, y1, y2, config: Dict):
    ax.fill_between(
        x, y1, y2,
        color=config.get('color', 'gray'),
        alpha=config.get('alpha', 0.3),
        label=config.get('label', None)
    )

# === LAYOUT ===
def finalize_layout(fig: plt.Figure, axes: np.ndarray, title: str = "", fontsize: int = 14,
                    row_subtitles: List[str] = [],):
    for i, ax_row in enumerate(axes):
        for j, ax in enumerate(ax_row):
            ax.set_facecolor('none')
            ax.tick_params(labelsize=fontsize)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_xlim(0.16, 1.16)
            ax.set_ylim(-2.5, 2.5)
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=fontsize,
                               fontweight='bold')
            ax.set_yticks([-4, -2, 0, 2, 4])
            ax.set_yticklabels(["-4", "-2", "0", "2", "4"], fontsize=fontsize,
                               fontweight='bold')
            ax.set_xlabel(r"$x$", fontsize=fontsize)
            ax.set_ylabel(r"$y$", fontsize=fontsize)

    # for i, subtitle in enumerate(row_subtitles):
    #     fig.text(
    #         -0.02,  # X position (left side of figure)
    #         0.75 if i == 0 else 0.33,  # Y position (top and bottom row)
    #         subtitle,
    #         va='center',
    #         ha='left',
    #         fontsize=fontsize,
    #         rotation='vertical'
    #     )

    # Extract legend handles/labels from first subplot
    # Collect legend handles and labels from both specified axes
    handles0, labels0 = axes[0][0].get_legend_handles_labels()
    handles1, labels1 = [], []
    if len(row_subtitles) > 1:
        try:
            handles1, labels1 = axes[1][0].get_legend_handles_labels()
        except:
            handles1, labels1 = axes[0][1].get_legend_handles_labels()

    label_map = dict(zip(labels0 + labels1, handles0 + handles1))
    unique_labels = list(label_map.keys())
    unique_handles = [label_map[label] for label in unique_labels]

    # Hide legends on all subplots
    for ax_row in axes:
        for ax in ax_row:
            ax.legend().set_visible(False)
    #
    # # Add shared legend
    # fig.legend(
    #     unique_handles, unique_labels,
    #     loc='lower center',
    #     bbox_to_anchor=(0.5, -0.04),
    #     ncol=6,
    #     fontsize=32,
    #     handlelength=1.2,
    #     handletextpad=0.4,
    #     labelspacing=0.3,
    #     borderpad=0.3,
    #     frameon=False,
    #     #prop={'weight': 'bold'}
    # )

    handles_top, labels_top = unique_handles[:3], unique_labels[:3]
    handles_bottom, labels_bottom = unique_handles[3:], unique_labels[3:]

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

    fig.tight_layout(rect=[0, 0.05, 1, 1])
