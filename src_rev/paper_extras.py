"""Figures of the article (main figures as single-panel JPEG, supplementary figures as PNG, 300 dpi)
and the post hoc sensitivity analysis excluding record 232 (Supplementary Table S4).

Run after run_revision.py and analyze_revision.py:
    python src_rev/paper_extras.py
Outputs: results_rev/analysis/paper_figures/ and results_rev/analysis/tables/TableS4_excluding_record232.csv
"""
import csv, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rconfig as C  # noqa: E402
import rmetrics      # noqa: E402

RES = C.OUT
OUT = RES / "analysis" / "paper_figures"
(OUT / "main").mkdir(parents=True, exist_ok=True)
(OUT / "supp").mkdir(parents=True, exist_ok=True)
S = json.load(open(RES / "analysis" / "summary.json"))

plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.8, "savefig.dpi": 300})
MM = 1 / 25.4
C_CNN, C_RR, C_RES = "#1f4e79", "#7fb2dd", "#3a7d44"
C_PB, C_PL, C_BB, C_BL = "#1f4e79", "#7fb2dd", "#b22222", "#f19c8f"
CLS = ["N", "S", "V", "F"]


AUTHOR = "M. Sait Dündar"
KEYWORDS = "electrocardiography; arrhythmia; MIT-BIH; deep learning; inter-patient evaluation; cross-validation"
SUBJECT = "ECG arrhythmia classification: patient-wise versus beat-wise evaluation"
TITLES = {"Figure1": "Figure 1. Study design", "Figure2": "Figure 2. Macro-F1 by evaluation protocol",
          "Figure3": "Figure 3. Per-class F1 under patient-wise and beat-wise cross-validation",
          "Figure4": "Figure 4. Class-mean Grad-CAM maps of the primary 1D-CNN",
          "FigureS1_training_curves": "Supplementary Figure S1. Training and validation curves",
          "FigureS2_confusion_matrices": "Supplementary Figure S2. Confusion matrices",
          "FigureS3_focal_gamma": "Supplementary Figure S3. Effect of the focal-loss parameter gamma"}


def _exif(title):
    """EXIF block with the Windows XP tags (Title, Subject, Tags, Authors; UTF-16)."""
    from PIL import Image
    ex = Image.Exif()
    u16 = lambda t: t.encode("utf-16-le") + b"\x00\x00"
    ex[0x010E] = title                 # ImageDescription (ASCII)
    ex[0x9C9B] = u16(title)            # XPTitle
    ex[0x9C9F] = u16(SUBJECT)          # XPSubject
    ex[0x9C9E] = u16(KEYWORDS)         # XPKeywords
    ex[0x9C9D] = u16(AUTHOR)           # XPAuthor
    return ex.tobytes()


def _xmp(title):
    """XMP packet (UTF-8) with Dublin Core title, creator, description, subject and rights."""
    from xml.sax.saxutils import escape as e
    kw = "".join(f"<rdf:li>{e(k.strip())}</rdf:li>" for k in KEYWORDS.split(";"))
    return ('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">'
            f'<dc:title><rdf:Alt><rdf:li xml:lang="x-default">{e(title)}</rdf:li></rdf:Alt></dc:title>'
            f'<dc:creator><rdf:Seq><rdf:li>{e(AUTHOR)}</rdf:li></rdf:Seq></dc:creator>'
            f'<dc:description><rdf:Alt><rdf:li xml:lang="x-default">{e(SUBJECT)}</rdf:li></rdf:Alt></dc:description>'
            f'<dc:rights><rdf:Alt><rdf:li xml:lang="x-default">{e(AUTHOR)}</rdf:li></rdf:Alt></dc:rights>'
            f'<dc:subject><rdf:Bag>{kw}</rdf:Bag></dc:subject>'
            '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>').encode("utf-8")


def save_main(fig, name):
    fig.savefig(OUT / "main" / f"{name}.jpg", dpi=300, pil_kwargs={"quality": 95, "exif": _exif(TITLES[name]), "xmp": _xmp(TITLES[name])})
    plt.close(fig)


def save_supp(fig, name):
    fig.savefig(OUT / "supp" / f"{name}.jpg", dpi=300, pil_kwargs={"quality": 95, "exif": _exif(TITLES[name]), "xmp": _xmp(TITLES[name])})


def err(mean, ci):
    return np.array([[mean - ci[0]], [ci[1] - mean]])


# ---------------------------------------------------------------- Figure 1: pipeline
def fig1():
    fig = plt.figure(figsize=(180 * MM, 125 * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 180); ax.set_ylim(0, 125); ax.axis("off")

    def box(x, y, w, h, text, fc="#e8f0f8", ec="#1f4e79", bold_first=True, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=1.0))
        lines = text.split("\n")
        n = len(lines); lh = 3.6
        y0 = y + h / 2 + (n - 1) * lh / 2
        for i, t in enumerate(lines):
            ax.text(x + w / 2, y0 - i * lh, t, ha="center", va="center", fontsize=fs,
                    fontweight="bold" if (i == 0 and bold_first) else "normal")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#1f4e79", lw=1.0, mutation_scale=9))

    # top row
    box(4, 104, 52, 16, "MIT-BIH Arrhythmia Database\n44 nonpaced records\nlead MLII, 360 Hz")
    box(64, 104, 52, 16, "Preprocessing\n0.5–40 Hz band-pass filter\n280-sample beats, z-score; RR features")
    box(124, 104, 52, 16, "AAMI EC57 labels\nN, S, V, F\n(15 Q beats excluded)")
    arrow(56.8, 112, 63.2, 112); arrow(116.8, 112, 123.2, 112)
    # branches
    ax.plot([150, 150], [103.2, 98], color="#1f4e79", lw=1.0)
    ax.plot([45, 150], [98, 98], color="#1f4e79", lw=1.0)
    arrow(45, 98, 45, 93.6); arrow(135, 98, 135, 93.6)
    fcA, fcB = "#eef5ec", "#fbefe9"; ecA, ecB = "#3a6b35", "#9c3b25"
    box(4, 80, 82, 12, "Held-out inter-patient benchmark\nTrain DS1 (22 records) → test DS2 (22 records)", fc=fcA, ec=ecA)
    box(4, 61, 82, 14, "Hyperparameter tuning on DS1 only\ninner patient-wise 3-fold CV\n(learning rate, batch size, weight decay; epochs)", fc=fcA, ec=ecA)
    box(4, 33, 82, 23, "Models, 5 seeds each\n1D-CNN, cross-entropy (primary)\nclass weighting; oversampling; focal loss (γ 0.5–5)\n1D-CNN + RR features; 1D-ResNet; random forest", fc=fcA, ec=ecA)
    box(4, 7, 82, 21, "Outputs on DS2\nSe, PPV, F1 per class; accuracy; macro-F1\nrecord-level bootstrap 95% CI, paired tests\nGrad-CAM and CPU efficiency (primary model)", fc=fcA, ec=ecA)
    box(94, 80, 82, 12, "Matched protocol comparison\nAll 44 records pooled; 5-fold cross-validation", fc=fcB, ec=ecB)
    box(94, 54, 39, 21, "Patient-wise CV\nall beats of a record\nin one fold\n(StratifiedGroupKFold)", fc=fcB, ec=ecB, fs=7.5)
    box(137, 54, 39, 21, "Beat-wise CV\nbeats split at random\n(same patient in\ntraining and test)", fc=fcB, ec=ecB, fs=7.5)
    box(94, 33, 82, 16, "Identical for both protocols\n1D-CNN, 1D-CNN + RR and 1D-ResNet\nsame hyperparameters, epochs and 5 seeds\nretrained in every fold", fc=fcB, ec=ecB)
    box(94, 7, 82, 21, "Outputs (2 × 2 design and 1D-ResNet)\npooled out-of-fold and fold-wise metrics\nprotocol effect, model effect, interaction\npaired record-level bootstrap", fc=fcB, ec=ecB)
    for (x, y1, y2) in [(45, 79, 76.2), (45, 60, 57.2), (45, 32, 29.2)]:
        arrow(x, y1, x, y2)
    arrow(120, 79, 113.5, 76.2); arrow(150, 79, 156.5, 76.2)
    arrow(113.5, 53, 120, 50.2); arrow(156.5, 53, 150, 50.2)
    arrow(135, 32, 135, 29.2)
    save_main(fig, "Figure1")


# ---------------------------------------------------------------- Figure 2: macro-F1
def fig2():
    ds, cv = S["ds"], S["cv"]
    groups = ["Held-out test\n(DS1 → DS2)", "Patient-wise\n5-fold CV", "Beat-wise\n5-fold CV"]
    fams = [("cnn", C_CNN, "1D-CNN (beat morphology)", None), ("cnnrr", C_RR, "1D-CNN + RR-interval features", None)]
    if "resnet_patient" in cv:
        fams.append(("resnet", C_RES, "1D-ResNet (higher capacity)", "///"))
    nb = len(fams)
    fig, ax = plt.subplots(figsize=((120 if nb == 2 else 150) * MM, 100 * MM))
    x = np.arange(3); w = 0.8 / nb
    for k, (fam, col, lab, hatch) in enumerate(fams):
        vals = [ds[f"{fam}_ce"], cv[f"{fam}_patient"], cv[f"{fam}_beat"]]
        for i, d in enumerate(vals):
            m, ci = d["macro_f1_mean"], d["macro_f1_ci"]
            xpos = x[i] + (k - (nb - 1) / 2) * w
            ax.bar(xpos, m, w, color=col, edgecolor="white", hatch=hatch, label=lab if i == 0 else None)
            ax.errorbar(xpos, m, yerr=err(m, ci), color="black", capsize=3, lw=0.9)
            ax.text(xpos, ci[1] + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("Macro-F1 (N, S, V, F)"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout(); save_main(fig, "Figure2")


# ---------------------------------------------------------------- Figure 3: per-class F1 by protocol
def fig3():
    cv = S["cv"]
    cells = [("cnn_patient", C_PB, "1D-CNN, patient-wise", None), ("cnnrr_patient", C_PL, "1D-CNN + RR, patient-wise", None)]
    if "resnet_patient" in cv:
        cells.append(("resnet_patient", C_PB, "1D-ResNet, patient-wise", "///"))
    cells += [("cnn_beat", C_BB, "1D-CNN, beat-wise", None), ("cnnrr_beat", C_BL, "1D-CNN + RR, beat-wise", None)]
    if "resnet_beat" in cv:
        cells.append(("resnet_beat", C_BB, "1D-ResNet, beat-wise", "///"))
    nb = len(cells)
    fig, ax = plt.subplots(figsize=((150 if nb == 4 else 170) * MM, 100 * MM))
    x = np.arange(4); w = 0.84 / nb
    for k, (key, col, lab, hatch) in enumerate(cells):
        d = cv[key]
        for c in range(4):
            m = d["f1_mean"][c]; ci = d["f1_ci"][c]
            xpos = x[c] + (k - (nb - 1) / 2) * w
            ax.bar(xpos, m, w, color=col, edgecolor="white", hatch=hatch, label=lab if c == 0 else None)
            ax.errorbar(xpos, m, yerr=err(m, ci), color="black", capsize=2, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["N (normal)", "S (supraventricular\nectopic)", "V (ventricular\nectopic)", "F (fusion)"])
    ax.set_ylabel("F1 score (pooled out-of-fold)"); ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.tight_layout(); save_main(fig, "Figure3")


# ---------------------------------------------------------------- Figure 4: Grad-CAM
def fig4():
    g = np.load(RES / "gradcam" / "gradcam_cnn_ce_s0.npz", allow_pickle=True)
    prof = g["prof_true_all"]; cnt = g["count_true_all"]; bounds = g["region_bounds"]
    beat = g["beat_mean"]
    t = (np.arange(280) - 140) / 360 * 1000
    fig, ax = plt.subplots(figsize=(160 * MM, 105 * MM))
    P = prof / prof.max(1, keepdims=True)
    edges = np.concatenate([[t[0] - 1.389], (t[:-1] + t[1:]) / 2, [t[-1] + 1.389]])
    mesh = ax.pcolormesh(edges, np.arange(5) - 0.5, P, cmap="YlOrRd", vmin=0, vmax=1, shading="flat")
    for c in range(4):
        b = beat[c]; b = (b - b.min()) / (b.max() - b.min())
        ax.plot(t, c + 0.38 - 0.76 * b, color="black", lw=1.0)
    for a_, b_ in bounds[1:]:
        ax.axvline(t[a_], color="#333333", ls="--", lw=0.7)
    names = ["Pre-beat", "P wave / PR", "QRS", "ST-T"]
    for (a_, b_), nm in zip(bounds, names):
        ax.text((t[a_] + t[min(b_, 279)]) / 2, -0.62, nm, ha="center", va="bottom", fontsize=8)
    ax.set_ylim(3.5, -0.5)
    ax.set_yticks(range(4)); ax.set_yticklabels([f"{n}\n(n = {cnt[i]:,})" for i, n in enumerate(CLS)])
    ax.set_xlabel("Time from R peak (ms)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    cb = fig.colorbar(mesh, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Mean Grad-CAM (normalized per class)")
    fig.tight_layout(); save_main(fig, "Figure4")


# ---------------------------------------------------------------- Supplementary figures
def figS1():
    fams = [("cnn", "1D-CNN"), ("cnnrr", "1D-CNN + RR"), ("resnet", "1D-ResNet")]
    fig, axs = plt.subplots(3, 3, figsize=(180 * MM, 150 * MM), sharex="col")
    for j, (fam, title) in enumerate(fams):
        sel = S["tuning_selected"][fam]
        r = json.load(open(RES / "tune" / f"{fam}_cfg{sel['cfg_index']:02d}.json"))
        for f, curve in enumerate(r["curves"]):
            e = [c["epoch"] for c in curve]
            axs[0, j].plot(e, [c["train_loss"] for c in curve], lw=0.9, label=f"inner fold {f + 1}")
            axs[1, j].plot(e, [c.get("val_macro_f1", np.nan) for c in curve], lw=0.9, label=f"inner fold {f + 1}")
        axs[1, j].axvline(sel["epochs"], color="k", ls="--", lw=0.8, label="selected epochs")
        name = {"cnn": "cnn_ce", "cnnrr": "cnnrr_ce", "resnet": "resnet_ce"}[fam]
        for s in range(5):
            d = json.load(open(RES / "ds" / f"{name}_s{s}.json"))
            axs[2, j].plot([c["epoch"] for c in d["curve"]], [c["train_loss"] for c in d["curve"]], lw=0.9, label=f"seed {s}")
        axs[0, j].set_title(title)
        axs[2, j].set_xlabel("Epoch")
    axs[0, 0].set_ylabel("Training loss\n(inner folds)"); axs[1, 0].set_ylabel("Validation macro-F1\n(inner folds)")
    axs[2, 0].set_ylabel("Training loss\n(final models, DS1)")
    axs[1, 0].legend(frameon=False, fontsize=6.5); axs[2, 0].legend(frameon=False, fontsize=6.5, ncol=2)
    fig.tight_layout(); save_supp(fig, "FigureS1_training_curves"); plt.close(fig)


def figS2():
    ds = S["ds"]; gam = [0.5, 1, 2, 3, 5]
    keys = ["cnn_ce"] + [f"cnn_focal_g{g}" for g in ["0.5", "1", "2", "3", "5"]]
    xs = [0] + gam
    fig, ax = plt.subplots(figsize=(140 * MM, 100 * MM))
    for lab, col, fn in [("Macro-F1", "#1f4e79", lambda d: (d["macro_f1_mean"], d["macro_f1_sd"])),
                         ("V F1", "#b22222", lambda d: (d["f1_mean"][2], d["f1_sd"][2])),
                         ("S sensitivity", "#e08214", lambda d: (d["se_mean"][1], d["se_sd"][1])),
                         ("F sensitivity", "#3a7d44", lambda d: (d["se_mean"][3], d["se_sd"][3]))]:
        m = np.array([fn(ds[k])[0] for k in keys]); sd = np.array([fn(ds[k])[1] for k in keys])
        ax.errorbar(xs, m, yerr=sd, color=col, marker="o", ms=3.5, capsize=2.5, lw=1.1, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(["0\n(CE)"] + [str(g) for g in gam])
    ax.set_xlabel("Focal-loss focusing parameter γ (γ = 0 is cross-entropy)")
    ax.set_ylabel("DS2 metric (mean ± SD, 5 seeds)"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
    fig.tight_layout(); save_supp(fig, "FigureS3_focal_gamma"); plt.close(fig)


def figS3():
    panels = [("Held-out DS2 test, primary 1D-CNN", S["ds"]["cnn_ce"]["cm_pooled_over_seeds"]),
              ("Patient-wise 5-fold CV, 1D-CNN", S["cv"]["cnn_patient"]["cm_pooled_over_seeds"]),
              ("Beat-wise 5-fold CV, 1D-CNN", S["cv"]["cnn_beat"]["cm_pooled_over_seeds"])]
    fig, axs = plt.subplots(2, 2, figsize=(160 * MM, 150 * MM))
    for ax, (title, cm) in zip(axs.flat, panels):
        cm = np.array(cm, float); rn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{100 * rn[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if rn[i, j] > 0.55 else "black")
        ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(CLS); ax.set_yticklabels(CLS)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title, fontsize=9)
    last = axs[1, 1]; last.axis("off")
    cax = last.inset_axes([0.1, 0.55, 0.8, 0.07])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Row-normalized proportion of true beats", fontsize=8.5)
    last.text(0.5, 0.25, "Cell values: percentage of the true\nclass assigned to each predicted class",
              ha="center", va="center", fontsize=8.5, transform=last.transAxes)
    fig.tight_layout(); save_supp(fig, "FigureS2_confusion_matrices"); plt.close(fig)


def sensitivity_without_232():
    L = np.load(RES / "ds" / "labels.npz"); y, rec = L["y"], L["rec"]
    m = rec != 232
    rows = []
    for k in ["cnn_ce", "cnn_cw", "cnn_os", "cnn_focal_g2", "cnn_focal_g3", "cnnrr_ce", "resnet_ce", "rf"]:
        v = []
        for s in C.SEEDS:
            p = np.load(RES / "ds" / f"{k}_s{s}.npz")["probs"].astype(np.float32).argmax(1)
            a = rmetrics.summarize(y[m], p[m])
            v.append([a["acc"], a["macro_f1"], a["se"][1], a["ppv"][1], a["f1"][1]])
        v = np.array(v)
        rows.append([k] + [f"{v[:, j].mean():.3f} ± {v[:, j].std(ddof=1):.3f}" for j in range(5)])
    out = RES / "analysis" / "tables" / "TableS4_excluding_record232.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["config", "accuracy", "macro_F1", "S_se", "S_ppv", "S_f1"]); w.writerows(rows)
    print("written", out)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); figS1(); figS2(); figS3()
    sensitivity_without_232()
    print("figures written to", OUT)
