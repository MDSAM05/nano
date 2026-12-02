from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

Path("results/plots").mkdir(parents=True, exist_ok=True)

metrics_path = Path("results/training_metrics.csv")
if metrics_path.exists():
    df = pd.read_csv(metrics_path)
    if not df.empty:
        plt.figure(figsize=(9, 5))
        for name, group in df.groupby("model"):
            group = group.sort_values("step")
            plt.plot(group["step"], group["val_loss"], marker="o", label=name)
        plt.xlabel("Training step")
        plt.ylabel("Validation next-token loss")
        plt.title("nanoGPT: validation loss by training condition")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("results/plots/validation_loss.png", dpi=160)
        plt.show()

eval_path = Path("results/evaluation_metrics.csv")
if eval_path.exists():
    ev = pd.read_csv(eval_path)
    if not ev.empty:
        for metric in ["exact_match", "rougeL", "sentence_bleu"]:
            pivot = ev.pivot(index="task", columns="model", values=metric)
            ax = pivot.plot(kind="bar", figsize=(10, 5))
            ax.set_title(f"{metric} by task and training condition")
            ax.set_ylabel(metric)
            ax.set_xlabel("Held-out task")
            ax.grid(axis="y", alpha=0.3)
            plt.xticks(rotation=0)
            plt.tight_layout()
            plt.savefig(f"results/plots/{metric}.png", dpi=160)
            plt.show()

        # Compact heatmap-like table, using matplotlib only.
        p = ev.pivot(index="model", columns="task", values="rougeL")
        fig, ax = plt.subplots(figsize=(7, 4))
        im = ax.imshow(p.values, aspect="auto")
        ax.set_xticks(range(len(p.columns)), labels=p.columns)
        ax.set_yticks(range(len(p.index)), labels=p.index)
        ax.set_title("ROUGE-L: model × task")
        for i in range(len(p.index)):
            for j in range(len(p.columns)):
                ax.text(j, i, f"{p.values[i, j]:.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax, label="ROUGE-L")
        plt.tight_layout()
        plt.savefig("results/plots/rougeL_heatmap.png", dpi=160)
        plt.show()

print("Plots saved in results/plots/")
