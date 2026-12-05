import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def console_png(text_path, out_png, max_lines=60, width=11.5):
    txt = open(text_path, encoding="utf-8", errors="replace").read().splitlines()[:max_lines]
    h = 0.19 * (len(txt) + 2)
    fig = plt.figure(figsize=(width, h))
    fig.patch.set_facecolor("#0c0c0c")
    for i, ln in enumerate(txt):
        col = "#7ee787" if ln.startswith("$") else "#d0d0d0"
        fig.text(0.01, 1 - (0.19 * (i + 1)) / h, ln[:165], color=col, family="monospace", fontsize=8, va="top")
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
