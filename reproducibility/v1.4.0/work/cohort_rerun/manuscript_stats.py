"""Create manuscript-specific analyses and figures from the fixed replay."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from analyze import block_draws, ci
from rerun import ARCHIVES, HERE, ROOT, study
from validate import FIGURE_IDS, HERE as AUDIT

OUT = HERE / "manuscript"
OUT.mkdir(exist_ok=True)
MODELS = {"LaMa": "LaMa-Zoo", "MI-GAN": "MI-GAN-zero-hard"}
COLORS = {"LaMa": "#154a73", "MI-GAN": "#a24822"}


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def rank(x):
    order = np.argsort(x)
    _, first, counts = np.unique(x[order], return_index=True, return_counts=True)
    result = np.empty(len(x))
    result[order] = np.repeat(first + (counts - 1) / 2, counts)
    return result


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def main(skip_figure2=False):
    scores = {(r["cohort"],r["image"],r["placement"],r["pipeline"]): r
              for r in rows(HERE/"cohort_scores.csv")}
    transitions = {(c,r["image"],r["placement"]): float(r["transition_rate"])
                   for c,p in ARCHIVES.items() for r in rows(p) if r["model"]=="LaMa"}
    groups = {(c,i): r["group"] for (c,i,p,m),r in scores.items() if p=="low"}
    summary = json.loads((HERE/"summary.json").read_text())
    report = {"texture": {}, "correlation": {}, "difference": {}}
    values = {}
    fig, ax = plt.subplots(1,2, figsize=(7.8,3.45), sharey=True, layout="constrained")
    for j,dataset in enumerate(("ADE20K", "CamVid")):
        core = sorted((c,i) for c,i in groups if c in ARCHIVES and c.startswith(dataset))
        sequences = np.array([groups[c,i] for c,i in core])
        descriptors = {r["image"]: r["retained"]=="1" for r in rows(
            ROOT/f"work/mtap_screening/results/{dataset}_features.csv")}
        keep = np.array([descriptors[i] for c,i in core])
        assert len(descriptors)==len(core) and 2*keep.sum()==len(core)
        features = block_draws(sequences[keep], 4 if j else None, 917355)
        draws = block_draws(sequences, 4 if j else None, 20261211 + j)
        gap = 100*np.array([transitions[c,i,"high"] - transitions[c,i,"low"] for c,i in core])
        report["texture"][dataset] = {}
        report["correlation"][dataset] = {}
        values[dataset] = {}
        changes = []
        for model,pipeline in MODELS.items():
            delta = 100*np.array([float(scores[c,i,"high",pipeline]["boundary_mae"])
                                  -float(scores[c,i,"low",pipeline]["boundary_mae"]) for c,i in core])
            changes.append(delta)
            values[dataset][model] = delta[draws].mean(axis=1)
            report["texture"][dataset][model] = [float(delta[keep].mean()),ci(delta[keep], features)]
            report["correlation"][dataset][model] = spearman(gap, delta)
            ax[j].scatter(gap,delta,color=COLORS[model],label=model,s=10,alpha=.46,
                          marker="o" if model=="LaMa" else "^",linewidths=0)
        report["correlation"][dataset]["between_models"] = spearman(*changes)
        ax[j].axhline(0,color=".55",linewidth=.8)
        ax[j].set(title=dataset,xlabel="Transition-rate gap (percentage points)")
        ax[j].grid(alpha=.15)
    ax[0].set_ylabel("High minus low boundary MAE (points)")
    ax[0].legend(loc="lower right",fontsize=8)
    fig.savefig(OUT/"figure3.png",dpi=320)
    plt.close(fig)
    for model in MODELS:
        delta = values["CamVid"][model]-values["ADE20K"][model]
        report["difference"][model] = np.quantile(delta,[.025,.975]).tolist()
    (OUT/"extra_stats.json").write_text(json.dumps(report,indent=2)+"\n")

    fig, ax = plt.subplots(figsize=(7.75,3.35),layout="constrained")
    for j,name in enumerate(("ADE20K-primary","ADE20K-holdout","ADE20K","CamVid")):
        for model,pipeline in MODELS.items():
            stats=summary["main"][name]["pipelines"][pipeline]["boundary_mae"]
            m=stats["high_minus_low"]
            low,high=stats["ci95"]
            ax.errorbar(m, j+(-.13 if model=="LaMa" else .13), xerr=[[m-low],[high-m]],
                        color=COLORS[model], fmt="o" if model=="LaMa" else "^",
                        capsize=3, label=model if not j else None)
    ax.axvline(0,color=".45",linewidth=.8,linestyle="--")
    ax.set_yticks(range(4),["ADE20K primary (128)","ADE20K held out (144)",
                            "ADE20K pooled (272)","CamVid (128)"])
    ax.set(xlabel="High minus low boundary MAE (points)",ylim=(3.45,-.45))
    ax.grid(axis="x",alpha=.15)
    ax.legend(loc="lower right",fontsize=9)
    fig.savefig(OUT/"figure1.png",dpi=320)
    plt.close(fig)

    if skip_figure2:
        return

    fig, axes = plt.subplots(4,3,figsize=(7.4,8.0),gridspec_kw={"hspace":.28,"wspace":.04})
    fig.subplots_adjust(left=.095,right=.99,top=.955,bottom=.01)
    for index,(stem,placement) in enumerate((s,p) for s in FIGURE_IDS for p in ("low","high")):
        c = "ADE20K-primary"
        r = scores[c,stem,placement,"LaMa-Zoo"]
        x,y = int(r["x"]),int(r["y"])
        rgb = np.asarray(Image.open(ROOT/f"provider_audit/figure2_rasters/{stem}_{placement}_reference.png").convert("RGB"))
        hole = np.zeros((256,256),bool)
        hole[y:y+96,x:x+96] = True
        lama = np.asarray(Image.open(AUDIT/f"images/{stem}_{placement}_LaMa_provider_zero.png"))
        mi = np.asarray(Image.open(OUT/f"{stem}_{placement}_migan.png").convert("RGB"))
        mi = np.where(hole[...,None],mi,rgb)
        for col,image in enumerate((rgb,lama,mi)):
            a=axes[index,col]
            a.imshow(image)
            a.add_patch(Rectangle((x-.5,y-.5),96,96,edgecolor="#ffd93d",linewidth=1,fill=False))
            a.set_axis_off()
            if col:
                pipeline = list(MODELS.values())[col-1]
                m = study.metrics(rgb,image,y,x)["boundary_mae"]
                assert abs(m-float(scores[c,stem,placement,pipeline]["boundary_mae"])) < 1e-5
                a.text(.5,.04,f"MAE {100*m:.2f}",color="white",fontsize=9,ha="center",va="bottom",
                       transform=a.transAxes,bbox={"facecolor":"#101820","alpha":.88,"pad":2,"linewidth":0})
            if index==0:
                a.set_title(("Reference","LaMa (Zoo)","MI-GAN (hard composite)")[col],fontsize=10)
            if not col:
                label = f"{'AB'[index//2]} · {placement.capitalize()}\n{100*transitions[c,stem,placement]:.2f}%"
                a.text(-.045,.5,label,ha="right",va="center",fontsize=8,transform=a.transAxes)
    fig.savefig(OUT/"figure2.png",dpi=320,bbox_inches="tight",pad_inches=.04)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-figure2", action="store_true")
    main(skip_figure2=parser.parse_args().skip_figure2)
