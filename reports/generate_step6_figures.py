"""Regenerate report figures from the saved Step 5 and Step 6 CSV artifacts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments_out" / "step6_v1"
FIG = ROOT / "reports" / "figures"
MODELS = ["logistic_regression", "svm_rbf", "random_forest", "extra_trees", "gradient_boosting"]
COLORS = dict(zip(MODELS, plt.get_cmap("tab10").colors[:5]))
LEVELS = ["clean", "20", "15", "10", "5", "0", "-5"]


def main() -> None:
    if not OUT.is_dir():
        raise FileNotFoundError(f"Missing Step 6 artifacts: {OUT}")
    FIG.mkdir(parents=True, exist_ok=True)
    outputs = [
        "step5_test_vs_step6_lolo.png", "lolo_macro_f1_by_load.png",
        "noise_macro_f1_test.png", "noise_accuracy_test.png",
        "lolo_feature_ablation.png", "lolo_per_class_f1.png",
        "cross_class_load_probe.png",
    ]
    existing = [name for name in outputs if (FIG / name).exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite report figures: " + ", ".join(existing))

    comparison = pd.read_csv(ROOT / "models/step5_v1/model_comparison.csv")
    lolo_sum = pd.read_csv(OUT / "lolo/lolo_summary.csv")
    x = np.arange(len(MODELS)); width = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    old = comparison.set_index("model").loc[MODELS, "test_macro_f1"].to_numpy()
    new = lolo_sum.set_index("model").loc[MODELS, "oof_macro_f1"].to_numpy()
    ax.bar(x-width/2, old, width, label="Step 5 Load 3 test", color="#4c78a8")
    ax.bar(x+width/2, new, width, label="Step 6 pooled LOLO OOF", color="#f58518")
    ax.set_xticks(x, MODELS, rotation=20, ha="right"); ax.set_ylim(0.85, 1.01)
    ax.set_ylabel("Macro-F1"); ax.set_title("Step 5 held-out test vs Step 6 cross-load evaluation")
    ax.legend(); ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(FIG/outputs[0], dpi=180); plt.close(fig)

    fold = pd.read_csv(OUT / "lolo/lolo_fold_metrics.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for model in MODELS:
        d=fold[fold.model==model].sort_values("test_load_hp")
        ax.plot(d.test_load_hp,d.macro_f1,marker="o",linewidth=1.8,label=model,color=COLORS[model])
    ax.set_xticks(range(4),["0 HP","1 HP","2 HP","3 HP"]); ax.set_ylim(.80,1.02)
    ax.set_xlabel("Held-out load"); ax.set_ylabel("Macro-F1")
    ax.set_title("Leave-One-Load-Out Macro-F1 by held-out load")
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIG/outputs[1],dpi=180); plt.close(fig)

    levels_num=np.arange(len(LEVELS))
    for metric,filename,ylabel in [("macro_f1_mean",outputs[2],"Macro-F1"),("acc_mean",outputs[3],"Accuracy")]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
        for ax,mode,title in zip(axes,["proportional","fixed_floor"],["Per-window proportional SNR","Fixed healthy-RMS noise floor"]):
            d=pd.read_csv(OUT/f"noise_robustness/noise_{mode}_summary.csv")
            d=d[d.split=="test"].copy()
            d["snr_label"]=d.target_snr_db.astype(str).str.replace(".0","",regex=False)
            for model in MODELS:
                dm=d[d.model==model].set_index("snr_label").reindex(LEVELS)
                errcol="macro_f1_std" if metric=="macro_f1_mean" else "acc_std"
                ax.errorbar(levels_num,dm[metric],yerr=dm[errcol],marker="o",capsize=2,
                            linewidth=1.6,label=model,color=COLORS[model])
            ax.set_xticks(levels_num,LEVELS);ax.set_xlabel("Clean / target SNR (dB)")
            ax.set_title(title);ax.grid(alpha=.25)
        axes[0].set_ylabel(ylabel);axes[0].set_ylim(0,1.04)
        axes[1].legend(fontsize=7,loc="lower left")
        fig.suptitle(f"Test-set {ylabel} under synthetic AWGN (mean ± seed SD)")
        fig.tight_layout();fig.savefig(FIG/filename,dpi=180);plt.close(fig)

    abl=pd.read_csv(OUT/"lolo/lolo_ablation.csv")
    groups=["time_only","freq_only","envelope_only","all_29"]
    means=abl.groupby(["model","feature_group"]).macro_f1.mean().unstack().reindex(index=MODELS,columns=groups)
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(groups));w=.15
    for i,model in enumerate(MODELS): ax.bar(x+(i-2)*w,means.loc[model],w,label=model,color=COLORS[model])
    ax.set_xticks(x, ["Time (11)","Frequency (12)","Envelope (6)","All (29)"])
    ax.set_ylim(.85,1.02);ax.set_ylabel("Mean fold Macro-F1")
    ax.set_title("Feature-group ablation across the four LOLO folds")
    ax.grid(axis="y",alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(FIG/outputs[4],dpi=180);plt.close(fig)

    cls=pd.read_csv(OUT/"lolo/lolo_per_class_metrics.csv")
    cls=cls[cls.scope=="pooled_oof"].pivot(index="class_name",columns="model",values="f1").reindex(index=["healthy","inner_race","ball","outer_race"],columns=MODELS)
    fig,ax=plt.subplots(figsize=(9,5));im=ax.imshow(cls.to_numpy(),vmin=.85,vmax=1,cmap="viridis",aspect="auto")
    ax.set_xticks(range(len(MODELS)),MODELS,rotation=20,ha="right");ax.set_yticks(range(4),cls.index)
    for i in range(4):
        for j in range(5): ax.text(j,i,f"{cls.iloc[i,j]:.3f}",ha="center",va="center",color="white" if cls.iloc[i,j]<.94 else "black",fontsize=8)
    ax.set_title("Pooled LOLO per-class F1");fig.colorbar(im,ax=ax,label="F1")
    fig.tight_layout();fig.savefig(FIG/outputs[5],dpi=180);plt.close(fig)

    probe=pd.read_csv(OUT/"diagnostics/load_probe_results.csv")
    means=probe.groupby(["feature_set","model"]).load_accuracy.mean().unstack()
    fig,ax=plt.subplots(figsize=(7,4.5));sets=["all_29","shape_only_21"];x=np.arange(2);w=.32
    for i,model in enumerate(["logistic_regression","random_forest"]):
        ax.bar(x+(i-.5)*w,[means.loc[s,model] for s in sets],w,label=model)
    ax.axhline(.25,color="black",linestyle="--",label="Chance (0.25)")
    ax.set_xticks(x,["All 29","Shape-only 21"]);ax.set_ylim(0,.35)
    ax.set_ylabel("Mean load accuracy across held-out fault classes")
    ax.set_title("Cross-class load-prediction probe (exploratory)")
    ax.legend(fontsize=8);ax.grid(axis="y",alpha=.25);fig.tight_layout()
    fig.savefig(FIG/outputs[6],dpi=180);plt.close(fig)
    print("Generated:")
    for name in outputs: print(FIG/name)


if __name__ == "__main__":
    main()
