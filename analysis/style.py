"""
style.py - one look for every thesis figure and one format for every table.

save_fig(fig, "fig1_throughput_vs_batch")  -> figures/<name>.pdf and .png (300 dpi)
save_table(df, "table5_plateau", caption)  -> tables/<name>.csv and .tex (LaTeX booktabs)
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as C  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.bbox": "tight",
})

PREC_ORDER = ["fp16", "bf16", "fp8w", "fp8kv", "fp8wkv"]
PREC_LABEL = C.PRECISION_LABEL
PREC_COLOR = C.PRECISION_COLOR
PREC_MARKER = {"fp16": "D", "bf16": "o", "fp8w": "s", "fp8kv": "v", "fp8wkv": "^"}
MODEL_ORDER = list(C.MODELS)
MODEL_LABEL = {"opt-1.3b": "OPT-1.3B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B",
               "llama3.1-8b": "Llama-3.1-8B", "qwen3-14b": "Qwen3-14B"}


def save_fig(fig, name: str) -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.pdf")
    fig.savefig(C.FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf/.png")


def _fmt(v):
    if isinstance(v, float):
        if math.isnan(v):
            return "--"
        if abs(v) >= 100:
            return f"{v:,.0f}"
        if abs(v) >= 10:
            return f"{v:.1f}"
        return f"{v:.2f}"
    return str(v)


def _tex_escape(s: str) -> str:
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    return s


def save_table(df, name: str, caption: str = "", label: str | None = None) -> None:
    """CSV (raw numbers) + LaTeX (formatted, booktabs) for the thesis."""
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = [r"\begin{table}[ht]", r"\centering", r"\small",
             rf"\caption{{{_tex_escape(caption)}}}", rf"\label{{{label or 'tab:' + name}}}",
             r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule",
             " & ".join(_tex_escape(str(c)) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(_tex_escape(_fmt(row[c])) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (C.TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"  table  -> tables/{name}.csv/.tex  ({len(df)} rows)")
