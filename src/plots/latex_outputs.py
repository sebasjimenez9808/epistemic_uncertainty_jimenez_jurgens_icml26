from typing import List, Dict, Optional


def generate_latex_table(metrics: dict, caption: str = "Evaluation Metrics", label: str = "tab:metrics") -> str:
    """
    Generate a LaTeX table for the provided metrics.

    Args:
        metrics (dict): Dictionary with metric names as keys and numeric values as values.
        caption (str): LaTeX table caption.
        label (str): LaTeX table label for referencing.

    Returns:
        str: LaTeX-formatted table as a string.
    """

    metric_names = {
        k: k.capitalize().replace("_", " ") for k in metrics.keys()
    }

    table = "\\begin{table}[ht]\n\\centering\n"
    table += "\\begin{tabular}{l|r}\n"
    table += "\\toprule\n"
    table += "Metric & Value \\\\\n"
    table += "\\midrule\n"

    for key in metric_names:
        if key in metrics:
            table += f"{metric_names[key]} & {metrics[key]:.4f} \\\\\n"

    table += "\\bottomrule\n"
    table += "\\end{tabular}\n"
    table += f"\\caption{{{caption}}}\n"
    table += f"\\label{{{label}}}\n"
    table += "\\end{table}"

    return table


def general_notion_table(metrics: dict) -> str:
    """
    Converts dictionary of results into notion format table
    """
    metric_names = {
        k: k.capitalize().replace("_", " ") for k in metrics.keys()
    }
    start = r"\def\arraystretch{1.4}\begin{array}{|l|l|}\hline\textsf{\textbf{Metric}} & \textsf{\textbf{Value}}\\\hline"
    for k in metric_names:
        if k in metrics:
            start += fr"\textsf{{{metric_names[k]}}} & \textsf{{{metrics[k]:.4f}}}\\\hline"

    start += "\end{array}"

    return start

def generate_latex_table_from_cases(
    data: List[Dict[str, any]],
    caption: str = "Generated Table",
    label: str = "tab:generated",
    column_names: Optional[Dict[str, str]] = None
) -> str:
    """
    Generate a LaTeX table from a list of dictionaries (cases).

    Args:
        data (List[Dict[str, any]]): List of rows (cases), each a dict with the same keys (columns).
        caption (str): LaTeX table caption.
        label (str): LaTeX label for referencing.
        column_names (Optional[Dict[str, str]]): Optional mapping of keys to column headers.

    Returns:
        str: LaTeX-formatted table as a string.
    """
    if not data:
        return "%% Empty table: no data provided"

    # Extract column keys from the first row
    keys = list(data[0].keys())

    # Generate readable column headers
    headers = [column_names.get(k, k.capitalize().replace("_", " ")) if column_names else k.capitalize().replace("_", " ") for k in keys]

    # Start LaTeX table
    table = "\\begin{table}[ht]\n\\centering\n"
    table += "\\begin{tabular}{" + " ".join(["l"] * len(keys)) + "}\n"
    table += "\\toprule\n"
    table += " & ".join(headers) + " \\\\\n"
    table += "\\midrule\n"

    # Add rows
    for row in data:
        row_values = [f"{row[k]}" for k in keys]
        table += " & ".join(row_values) + " \\\\\n"

    table += "\\bottomrule\n"
    table += "\\end{tabular}\n"
    table += f"\\caption{{{caption}}}\n"
    table += f"\\label{{{label}}}\n"
    table += "\\end{table}"

    return table
