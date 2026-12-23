"""Render the Markdown research report and its figures into a PDF."""

from pathlib import Path
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports/final_research_report.md"
PDF = ROOT / "reports/final_research_report_v6.pdf"
FIGURES = ROOT / "reports/figures"


def clean_line(line: str) -> str:
    match = re.match(r"!\[(.*?)\]\((.*?)\)", line.strip())
    if match:
        return f"[Figure: {match.group(1)}]"
    return line.replace("|", "  |  ").replace("**", "").replace(chr(96), "")


def main() -> None:
    if PDF.exists():
        raise FileExistsError(f"Refusing to overwrite {PDF}")
    source = REPORT.read_text(encoding="utf-8").splitlines()
    lines: list[tuple[str, str]] = []
    in_code = False
    for raw in source:
        if raw.strip().startswith(chr(96) * 3):
            in_code = not in_code
            continue
        if not raw.strip():
            lines.append(("", "body"))
            continue
        line = clean_line(raw)
        if line.startswith("# "):
            lines.append((line[2:], "title"))
            continue
        if line.startswith("## "):
            lines.append((line[3:], "h2"))
            continue
        if line.startswith("### "):
            lines.append((line[4:], "h3"))
            continue
        width = 125 if not in_code else 118
        for part in textwrap.wrap(
            line, width=width, replace_whitespace=False, drop_whitespace=True,
            subsequent_indent="   ",
        ) or [""]:
            lines.append((part, "code" if in_code else "body"))

    page_capacity = 60
    with PdfPages(PDF) as pdf:
        page_num = 0
        for start in range(0, len(lines), page_capacity):
            page_num += 1
            fig = plt.figure(figsize=(11.7, 8.3))
            ax = fig.add_axes([0.06, 0.07, 0.88, 0.86])
            ax.axis("off")
            y = 1.0
            for text, style in lines[start:start + page_capacity]:
                if style == "title":
                    ax.text(0, y, text, fontsize=17, weight="bold", va="top")
                    y -= .055
                elif style == "h2":
                    ax.text(0, y, text, fontsize=12, weight="bold", va="top")
                    y -= .035
                elif style == "h3":
                    ax.text(0, y, text, fontsize=9.5, weight="bold", va="top")
                    y -= .027
                elif style == "code":
                    ax.text(.02, y, text, fontsize=7.5, family="monospace", va="top")
                    y -= .021
                elif text:
                    ax.text(0, y, text, fontsize=8.0, va="top")
                    y -= .022
                else:
                    y -= .012
            ax.text(1, -.04, f"{page_num}", ha="right", fontsize=8, transform=ax.transAxes)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        figure_files = [
            ("CWRU Decision Tree visualization", "decision_tree_visualization.png"),
            ("CWRU Decision Tree feature importance", "cwru_decision_tree_feature_importance.png"),
            ("LOLO Macro-F1 by held-out load", "lolo_macro_f1_by_load.png"),
            ("Test Macro-F1 under AWGN", "noise_macro_f1_test.png"),
            ("Test accuracy under AWGN", "noise_accuracy_test.png"),
            ("LOLO feature-group ablation", "lolo_feature_ablation.png"),
            ("Pooled LOLO per-class F1", "lolo_per_class_f1.png"),
            ("Cross-class load-prediction probe", "cross_class_load_probe.png"),
            ("Step 5 test vs Step 6 LOLO", "step5_test_vs_step6_lolo.png"),
            ("HUST grouped model comparison", "hust_grouped_model_comparison.png"),
            ("HUST validation-selected Logistic Regression confusion", "hust_validation_selected_logistic_regression_confusion.png"),
            ("HUST highest observed Gradient Boosting confusion", "hust_highest_observed_gradient_boosting_confusion.png"),
        ]
        for caption, filename in figure_files:
            image = mpimg.imread(FIGURES / filename)
            fig, ax = plt.subplots(figsize=(11.7, 8.3))
            ax.axis("off")
            ax.imshow(image)
            ax.set_title(caption, fontsize=13, pad=12)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print(f"Created {PDF}")


if __name__ == "__main__":
    main()
