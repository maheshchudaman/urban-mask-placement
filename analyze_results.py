import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

import urban_boundary_experiment as exp

evidence = Path(__file__).resolve().parent / "evidence"
names = ["LaMa", "MI-GAN"]
colors = ["#225b86", "#9a4d27"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": "#21262e",
                     "savefig.dpi": 325})

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def select(rows, name):
    pairs = {}
    for r in rows:
        if r["model"] == name:
            pairs.setdefault(r["image"], {})[r["placement"]] = r
    assert all(set(p) == {"low", "high"} for p in pairs.values())
    return pairs

def vec(pairs, metric):
    return np.array([[float(p[s][metric]) * 100 for s in ["low", "high"]] for p in pairs.values()])

def stat(v):
    rng = np.random.default_rng(43117)
    samples = rng.integers(0, len(v), (10000, len(v)))
    return {"mean": float(v.mean()),
            "ci": np.quantile(v[samples].mean(axis=1), [.025, .975]).tolist(),
            "quantiles": np.quantile(v, [.1, .25, .5, .75, .9]).tolist(),
            "positive": int((v > 0).sum()), "ties": int((v == 0).sum())}

def examples(primary, dataset, models, dst):
    p = select(primary, names[0])
    per_model = [np.diff(vec(select(primary, n), "boundary_mae"), axis=1).ravel() for n in names]
    order = np.argsort(np.mean(per_model, axis=0), kind="stable")
    cases = [list(p)[order[i]] for i in [31, 95]]
    fig, axs = plt.subplots(4, 4, figsize=(8.3, 8.65), layout="constrained")
    sessions = {name: exp.session(models / file, sha, 2) for name, (file,sha) in exp.MODELS.items()}
    for i, stem in enumerate(cases):
        rgb, label = exp.load_pair(dataset, stem)
        for j,s in enumerate(["low", "high"]):
            row = 2*i+j
            info = p[stem][s]
            x,y,side = (int(info[k]) for k in ["x","y","mask_side"])
            hole = np.zeros(rgb.shape[:2], dtype=bool)
            hole[y:y+side,x:x+side] = True
            inside = rgb.copy()
            inside[hole] = 0
            axs[row,0].imshow(rgb)
            axs[row,0].add_patch(Rectangle((x-.5,y-.5),side,side,linewidth=1.5,
                                         facecolor="none",edgecolor="#fbd64e"))
            axs[row,1].imshow(inside)
            for m,name in enumerate(names):
                output = exp.infer(name, sessions[name], inside, hole)
                measured = exp.metrics(rgb, output,y,x)["boundary_mae"]
                assert abs(measured-float(select(primary,name)[stem][s]["boundary_mae"])) < 1e-5
                axs[row,m+2].imshow(output)
                axs[row,m+2].text(.02,.04,f"MAE {measured*100:.1f}", transform=axs[row,m+2].transAxes,
                                  fontsize=8,color="white",bbox={"facecolor":"#20242e","edgecolor":"none","pad":2})
            axs[row,0].set_ylabel(f"{'A' if i == 0 else 'B'}  {s.capitalize()}\n{100*float(info['transition_rate']):.1f}%")
            for ax in axs[row]:
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
    for ax,title in zip(axs[0],["Reference and mask","Masked input","LaMa","MI-GAN"]):
        ax.set_title(title)
    fig.savefig(dst / "examples.png", facecolor="white")
    plt.close(fig)
    return cases

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    if bool(args.dataset) != bool(args.models):
        parser.error("--dataset and --models must be supplied together")
    dst = args.output
    dst.mkdir(parents=True, exist_ok=True)
    primary = read(evidence / "primary" / "per_image.csv")
    if args.dataset:
        print(json.dumps(examples(primary, args.dataset, args.models, dst)))
    holdout = read(evidence / "holdout" / "per_image.csv")
    gray = read(evidence / "gray_fill" / "per_image.csv")
    assert len(primary)==512 and len(holdout)==576 and len(gray)==64
    assert not ({r["image"] for r in primary}&{r["image"] for r in holdout})
    result={}
    for cohort,rows in [("Primary",primary),("Held out",holdout),("All eligible",primary+holdout)]:
        result[cohort]={}
        for name in names:
            pairs = select(rows,name)
            result[cohort][name] = res = {}
            for key in ["transition_rate","boundary_mae","interior_mae","hole_mae"]:
                matrix=vec(pairs,key)
                delta=np.diff(matrix,axis=1).ravel()
                res[key]={"low":float(matrix[:,0].mean()),"high":float(matrix[:,1].mean()),**stat(delta)}
            res["correlation"]=float(spearmanr(np.diff(vec(pairs,"transition_rate"),axis=1).ravel(),
                                                  np.diff(vec(pairs,"boundary_mae"),axis=1).ravel()).statistic)
            res["scenes"]=dict(Counter(p["low"]["scene"] for p in pairs.values()))
    result["paired_model_correlation"] = float(spearmanr(*[
        np.diff(vec(select(primary+holdout,name),"boundary_mae"),axis=1).ravel() for name in names]).statistic)
    result["fill"] = {}
    for name in names:
        p = select(primary,name)
        g = select(gray,name)
        zdelta = np.diff(vec({k:p[k] for k in g},"boundary_mae"),axis=1).ravel()
        gdelta = np.diff(vec(g,"boundary_mae"),axis=1).ravel()
        result["fill"][name] = {"zero":stat(zdelta),"gray":stat(gdelta),"interaction":stat(gdelta-zdelta)}
    (dst/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")

    fig,ax=plt.subplots(figsize=(7.2,3.18),layout="constrained")
    ys=[5,4,3,2,1,0]
    for i,(cohort,yy) in enumerate(zip(["Primary","Held out","All eligible"],[5,3,1])):
        for j,name in enumerate(names):
            m=result[cohort][name]["boundary_mae"]
            ax.errorbar(m["mean"],yy-j,xerr=[[m["mean"]-m["ci"][0]],[m["ci"][1]-m["mean"]]],fmt="o",
                        color=colors[j],capsize=3,zorder=3)
        if i<2:
            ax.axhline(yy-1.5,color="#e3e8ed",lw=0.8)
    ax.set_yticks(ys,[f"{c} · {n}" for c in ["Primary","Held out","All eligible"] for n in names])
    ax.axvline(0,color="#565c64",ls="--",lw=1)
    ax.set_xlabel("High minus low boundary MAE (points)")
    ax.set_ylim(-.6,5.6)
    ax.grid(axis="x",color="#e3e8ed",lw=.65)
    fig.savefig(dst/"forest.png",facecolor="white")
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(7.2,3.4),sharey=True,layout="constrained")
    for j,(ax,name) in enumerate(zip(axes,names)):
        p=select(primary+holdout,name)
        x=np.diff(vec(p,"transition_rate"),axis=1).ravel()
        y=np.diff(vec(p,"boundary_mae"),axis=1).ravel()
        ax.scatter(x[:128],y[:128],s=12,color=colors[j],alpha=.62,label="Primary")
        ax.scatter(x[128:],y[128:],s=17,marker="x",color="#5a646e",linewidths=.8,alpha=.62,label="Held out")
        ax.axhline(0,color="#565c64",ls="--",lw=.9)
        ax.set_title(name)
        ax.set_xlabel("Increase in transition rate (pp)")
        ax.grid(color="#e8ecef",lw=.6)
    axes[0].set_ylabel("High minus low boundary MAE (points)")
    axes[1].legend(loc="lower right",fontsize=8)
    fig.savefig(dst/"dispersion.png",facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    main()
