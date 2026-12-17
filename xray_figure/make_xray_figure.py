"""Build the X-ray example figure for the alarm-gap paper (Figure 3 in main.tex).

Each panel shows one chest X-ray from IU Open-i next to a report sentence taken from that
same report, with the sentence's finding tier and its mean lay alarm (1-9).

QUICK START (Kaggle "archive" download: images/images_normalized + indiana_projections.csv
+ indiana_reports.csv)
-----------------------------------
    pip install matplotlib pillow pandas
    python make_xray_figure.py --archive "/path/to/archive"

With --archive the script reads indiana_reports.csv to check that each sentence really is in the
report it is paired with (and finds the right report if not), uses indiana_projections.csv to take
the Frontal view, and loads the PNG from images/images_normalized/.

OTHER LAYOUTS
-----------------------------------
    python make_xray_figure.py --images /path/to/openi_images --out fig_xray_examples

    --images   folder that holds the Open-i PNGs. Sub-folders are searched too.
               Works with both common downloads:
                 * NLM Open-i  NLMCXR_png.tgz      -> files like CXR996_IM-0012-1001.png
                 * Kaggle raddar/chest-xrays-indiana-university
                                                   -> files like 996_IM-0012-1001.dcm.png
    --projections  (optional) Kaggle's indiana_projections.csv. If given, the frontal
               view is used for every report. Without it, the script lists every image it
               finds for each report and uses the first one; set the image_file column in
               xray_examples.csv to pick a specific file (just the file name).
    --placeholder  draw grey boxes instead of images (this is what the LaTeX ships with).

In Colab: upload this script and xray_examples.csv, mount Google Drive (where your Open-i
folder is) with
    from google.colab import drive; drive.mount('/content/drive')
then run
    !python make_xray_figure.py --images /content/drive/MyDrive/<your Open-i folder>
and download fig_xray_examples.pdf. Do not upload the whole 14 GB archive: only the six
reports listed in xray_examples.csv are read.

Copy fig_xray_examples.pdf into the paper's figures/ folder on Overleaf, replacing the
placeholder with the same name. main.tex needs no change.

Licence: Open-i images are CC BY-NC-ND 4.0. Cite Demner-Fushman et al. (2016) in the caption
(main.tex already does).
"""
import argparse, os, re, sys, textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TIER_COLOUR = {0: "#4C78A8", 1: "#2F8F83", 2: "#C77C02", 3: "#D1495B"}

# Computer Modern for text, to match the LaTeX default font.
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 8,
})


def report_number(uid):
    m = re.search(r"(\d+)", str(uid))
    if not m:
        raise ValueError(f"cannot read a report number from {uid!r}")
    return m.group(1)


def index_images(folder):
    """Map report number -> sorted list of image paths."""
    pat = re.compile(r"^(?:CXR)?(\d+)_", re.I)
    found = {}
    for root, _, files in os.walk(folder):
        for f in files:
            if not f.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            m = pat.match(f)
            if m:
                found.setdefault(m.group(1), []).append(os.path.join(root, f))
    for k in found:
        found[k].sort()
    return found


def frontal_files(projections_csv):
    if not projections_csv:
        return set()
    p = pd.read_csv(projections_csv)
    return set(p.loc[p["projection"].str.lower() == "frontal", "filename"].astype(str))


def pick_image(row, index, frontal):
    num = report_number(row.report_uid)
    cands = index.get(num, [])
    if isinstance(row.image_file, str) and row.image_file.strip():
        want = row.image_file.strip()
        hit = [c for c in cands if os.path.basename(c) == want]
        if not hit:
            sys.exit(f"[{row.panel}] image_file {want!r} not found among: {[os.path.basename(c) for c in cands]}")
        return hit[0], cands
    front = [c for c in cands if os.path.basename(c) in frontal]
    return (front or cands or [None])[0], cands


def draw(df, images, out, placeholder):
    n = len(df)
    ncol = 3 if n > 4 else 2
    nrow = -(-n // ncol)
    fig = plt.figure(figsize=(7.0, 3.1 * nrow))  # 7 in = full text width
    for i, row in enumerate(df.itertuples()):
        r, c = divmod(i, ncol)
        # image area (top 72% of the cell) and text area (bottom)
        w, h = 1.0 / ncol, 1.0 / nrow
        x0, y0 = c * w, 1 - (r + 1) * h
        ax = fig.add_axes([x0 + 0.012, y0 + 0.27 * h, w - 0.024, 0.67 * h])
        ax.set_xticks([]); ax.set_yticks([])
        path = images.get(row.panel)
        if placeholder or not path:
            ax.add_patch(Rectangle((0, 0), 1, 1, color="#D9D9D9", transform=ax.transAxes))
            ax.text(0.5, 0.5, f"Open-i image\n{row.report_uid}\n(placeholder)", ha="center", va="center",
                    transform=ax.transAxes, color="#555555", fontsize=8)
        else:
            from PIL import Image
            img = Image.open(path).convert("L")
            # centre-crop to the panel's shape so every panel has the same frame
            pos = ax.get_position()
            box_ratio = (pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight())
            iw, ih = img.size
            if iw / ih > box_ratio:
                nw = int(ih * box_ratio); left = (iw - nw) // 2
                img = img.crop((left, 0, left + nw, ih))
            else:
                nh = int(iw / box_ratio); top = (ih - nh) // 2
                img = img.crop((0, top, iw, top + nh))
            ax.imshow(img, cmap="gray", aspect="auto")
        for s in ax.spines.values():
            s.set_color(TIER_COLOUR[int(row.tier)]); s.set_linewidth(2)
        ax.set_title(f"({row.panel})  {row.report_uid}", loc="left", fontsize=8, pad=2)
        # text block
        tx = fig.add_axes([x0 + 0.012, y0 + 0.01 * h, w - 0.024, 0.24 * h]); tx.axis("off")
        sent = "\n".join(textwrap.wrap(row.sentence, 44))
        tx.text(0, 1, sent, va="top", ha="left", fontsize=7.5, transform=tx.transAxes)
        gap = "" if row.gap == "in line" else f" ({row.gap})"
        tx.text(0, 1 - 0.155 * (sent.count("\n") + 1), f"Tier {int(row.tier)} ({row.tier_name})\nLay alarm {row.lay_mean:.1f} / 9{gap}",
                va="top", ha="left", fontsize=7.5, color=TIER_COLOUR[int(row.tier)],
                fontfamily="cmb10", transform=tx.transAxes)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    print("saved", f"{out}.pdf", "and", f"{out}.png")


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()


def archive_images(df, archive, list_only=False):
    """Kaggle raddar layout: verify uid by sentence text, take the Frontal image."""
    rep = pd.read_csv(os.path.join(archive, "indiana_reports.csv"))
    proj = pd.read_csv(os.path.join(archive, "indiana_projections.csv"))
    img_dir = None
    for cand in [os.path.join(archive, "images", "images_normalized"), os.path.join(archive, "images_normalized"),
                 os.path.join(archive, "images")]:
        if os.path.isdir(cand):
            img_dir = cand
            break
    if img_dir is None:
        if not list_only:
            sys.exit(f"no images folder found under {archive}")
        img_dir = archive
    rep["text"] = (rep["findings"].fillna("") + " " + rep["impression"].fillna("")).map(norm)
    images = {}
    for row in df.itertuples():
        uid = int(report_number(row.report_uid))
        want = norm(row.sentence).replace(" xxxx", "")[:60]
        ok = rep.loc[rep.uid == uid, "text"].str.replace(" xxxx", "", regex=False).str.contains(want, regex=False).any()
        if not ok:
            hits = rep.loc[rep["text"].str.replace(" xxxx", "", regex=False).str.contains(want, regex=False), "uid"].tolist()
            if hits:
                print(f"({row.panel}) sentence not found in report {uid}; using report {hits[0]} instead")
                uid = int(hits[0])
                df.loc[df.panel == row.panel, "report_uid"] = f"CXR{uid}"
            else:
                print(f"({row.panel}) WARNING: sentence not found in any report text; keeping report {uid}")
        p = proj[proj.uid == uid]
        if isinstance(row.image_file, str) and row.image_file.strip():
            fname = row.image_file.strip()
        else:
            front = p[p.projection.str.lower() == "frontal"]
            fname = (front if len(front) else p).filename.iloc[0] if len(p) else None
        path = os.path.join(img_dir, fname) if fname else None
        if list_only:
            images[row.panel] = fname
            continue
        if path and not os.path.exists(path):
            print(f"({row.panel}) WARNING: {fname} listed but not in {img_dir}")
            path = None
        print(f"({row.panel}) report {uid}: {fname or 'NO IMAGE'}  (all views: {', '.join(p.filename + ' [' + p.projection + ']')})")
        images[row.panel] = path
    return images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", help="Kaggle 'archive' folder (images/, indiana_projections.csv, indiana_reports.csv)")
    ap.add_argument("--images", help="folder with Open-i PNGs")
    ap.add_argument("--examples", default=os.path.join(HERE, "xray_examples.csv"))
    ap.add_argument("--projections", help="Kaggle indiana_projections.csv (optional)")
    ap.add_argument("--out", default="fig_xray_examples")
    ap.add_argument("--placeholder", action="store_true")
    ap.add_argument("--list", action="store_true", help="with --archive: only print the 6 image files needed")
    a = ap.parse_args()
    df = pd.read_csv(a.examples, dtype={"image_file": str})
    images = {}
    if a.archive and a.list:
        need = archive_images(df, a.archive, list_only=True)
        print("\nYou need these 6 files from images_normalized:")
        for k, f in need.items():
            print("  ", f)
        with open("needed_images.txt", "w") as fh:
            fh.write("\n".join(f for f in need.values() if f))
        return
    if a.archive and not a.placeholder:
        images = archive_images(df, a.archive)
    elif not a.placeholder:
        if not a.images:
            sys.exit("give --archive <folder>, --images <folder>, or --placeholder")
        index = index_images(a.images)
        frontal = frontal_files(a.projections)
        missing = []
        for row in df.itertuples():
            path, cands = pick_image(row, index, frontal)
            print(f"({row.panel}) {row.report_uid}: {len(cands)} image(s) found -> "
                  f"{os.path.basename(path) if path else 'NONE'}")
            for cnd in cands:
                print("      ", os.path.basename(cnd))
            if path is None:
                missing.append(row.report_uid)
            images[row.panel] = path
        if missing:
            print("WARNING: no image found for", ", ".join(missing), "- those panels stay grey.")
        print("If a panel shows a lateral view, put the frontal file name in the image_file column "
              "of xray_examples.csv and run again.")
    draw(df, images, a.out, a.placeholder)


if __name__ == "__main__":
    main()
