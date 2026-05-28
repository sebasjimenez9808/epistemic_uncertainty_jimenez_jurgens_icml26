import numpy as np
import matplotlib.pyplot as plt


def plot_variability_comparison(
        x: np.ndarray,
        y: np.ndarray,
        xlabel_text: str,
        ylabel_lines: list,
        color: str,
        filename: str,
        ref_max: float,
        alpha: float = 0.3,
        ref_max_x: float = None,
):
    """
    General-purpose plotting function for variability comparison.

    Parameters
    ----------
    x, y : array-like
        Data for the x and y axes.
    xlabel_text : str
        Label text shown below x-axis (multi-line handled externally if needed).
    ylabel_lines : list of str
        List of text lines to show stacked on the y-axis label side.
    color : str
        Scatter point color.
    filename : str
        Output filename (e.g., 'plot.png').
    ref_max : float
        Upper limit for both axes and diagonal line.
    alpha : float, optional
        Transparency of scatter points. Default = 0.3.
    """
    if ref_max_x is None:
        ref_max_x = ref_max

    plt.figure(figsize=(6, 6))
    plt.subplots_adjust(left=0.2, top=0.95)
    plt.scatter(x, y, color=color, alpha=alpha)

    # Diagonal reference line
    plt.plot([0, ref_max_x], [0, ref_max], color='black', linestyle='--', alpha=0.75)

    # Y-axis stacked labels
    for i, line in enumerate(ylabel_lines):
        plt.text(
            -0.015,
            #-0.05,
            ref_max * (0.55 - i * 0.05),
            line,
            ha='left', va='bottom', rotation=0, fontsize=15
        )

    # X-axis label text
    plt.text(
        ref_max_x / 2,
        -0.0065,
        #-0.15,
        xlabel_text,
        ha='center', va='bottom', rotation=0, fontsize=15
    )

    # Axis styling
    plt.xlim(0, ref_max_x)
    plt.ylim(0, ref_max)
    plt.xticks([0, 0.05], fontsize=15)
    #plt.xticks([0, round(ref_max_x - 0.01, 1)], fontsize=15)
    plt.yticks([0, 0.05], fontsize=15)
    #plt.yticks([0, round(ref_max - 0.01, 1)], fontsize=15)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(direction='in', length=3, width=1, which='both')
    ax.tick_params(axis='x', pad=10)
    ax.tick_params(axis='y', pad=10)

    # Save figure
    plt.savefig(
        filename,
        dpi=600,
        bbox_inches='tight',
        pad_inches=0.02,
    )
    plt.show()


def plot_aleatoric_vs_bias(
    means_ale,
    means_true=None,
    title="Aleatoric Uncertainty vs Bias Level",
    text_offset_y=0.05,
        xy_text_top =(0.6, 0.95),
        xy_text_bottom =(0.1, 0.15),
        y_label_x_pos = -0.4,
        y_label_top_pos = 0.95,
        y_label_bottom_pos = 0.15,
        filename: str = None,
):
    """
    Plot two dashed lines: one for low noise, one for high noise.
    Optionally annotate with true noise values.
    """
    plt.figure(figsize=(7, 6))
    plt.subplots_adjust(left=0.22, top=0.95)

    # Extract in consistent order
    low = [means_ale["low_noise_low_bias"], means_ale["low_noise_high_bias"]]
    high = [means_ale["high_noise_low_bias"], means_ale["high_noise_high_bias"]]

    plt.plot([0, 1], low, color='green', linestyle='--', alpha=0.75, label='Low Noise')
    plt.plot([0, 1], high, color='blue', linestyle='--', alpha=0.75, label='High Noise')

    # Add markers at the points
    plt.scatter([0, 1], low, color='green', s=50)
    plt.scatter([0, 1], high, color='blue', s=50)

    plt.xlabel("Bias Level", fontsize=14)
    plt.title(title, fontsize=16)

    # Labels
    plt.text(y_label_x_pos, y_label_top_pos, "Aleatoric", ha='left', va='bottom', fontsize=14)
    plt.text(y_label_x_pos, y_label_bottom_pos, "Uncertainty ($\hat{\sigma})$", ha='left', va='bottom', fontsize=14)

    # Arrows
    plt.annotate("High True Noise",
                 xy=(0.5, np.mean(high)),
                 xytext=xy_text_top,
                 arrowprops=dict(arrowstyle="->", color='blue', lw=1.5),
                 color='blue', fontsize=12)

    plt.annotate("Low True Noise",
                 xy=(0.5, np.mean(low)),
                 xytext=xy_text_bottom,
                 arrowprops=dict(arrowstyle="->", color='green', lw=1.5),
                 color='green', fontsize=12)

    # Optional true noise text near points
    if means_true:
        plt.text(0, low[0] - text_offset_y,  f'$\sigma_1={round(means_true["low_noise_low_bias"], 3)}$',
                 color='green', fontsize=10, ha='left')
        plt.text(1, low[1] - text_offset_y,  f'$\sigma_2={round(means_true["low_noise_high_bias"], 3)}$',
                 color='green', fontsize=10, ha='left')
        plt.text(0, high[0] - text_offset_y, f'$\sigma_3={round(means_true["high_noise_low_bias"], 3)}$',
                 color='blue',  fontsize=10, ha='left')
        plt.text(1, high[1] - text_offset_y, f'$\sigma_4={round(means_true["high_noise_high_bias"], 3)}$',
                 color='blue',  fontsize=10, ha='left')

    # Custom ticks
    plt.xticks([0, 1], ["Low", "High"], fontsize=15)
    yticks = [low[0], low[1], high[0], high[1]]
    plt.yticks(yticks, [round(v, 3) for v in yticks], fontsize=13)

    # Style
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(direction='in', length=3, width=1, which='both', pad=10)
    plt.savefig(
        filename,
        dpi=600,
        bbox_inches='tight',
        pad_inches=0.02,
    )
    plt.show()
