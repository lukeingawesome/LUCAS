"""Choose the demo radiographs (run once by the authors; kept for transparency).

Inputs come from the NIH ChestX-ray14 release (https://nihcc.app.box.com/v/ChestXray-NIHCC):
images_001.tar.gz (see download_nih.py) and Data_Entry_2017_v2020.csv.

20 posteroanterior films of 20 patients from images_001, each the patient's earliest posteroanterior film in that
archive (8 with no finding, 6 with cardiomegaly, 6 with effusion), are copied unchanged into demo/images/.

    python demo/select_demo_images.py --images nih/images --labels Data_Entry_2017_v2020.csv
"""
import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
QUOTA = {"No Finding": 8, "Cardiomegaly": 6, "Effusion": 6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    img = Path(a.images)
    d = pd.read_csv(a.labels)
    d = d[(d["View Position"] == "PA") & d["Image Index"].map(lambda f: (img / f).exists())].reset_index(drop=True)
    rng = np.random.default_rng(0)
    first = d[d["Follow-up #"] == d.groupby("Patient ID")["Follow-up #"].transform("min")]
    chosen, used = [], set()
    for label, k in QUOTA.items():
        pool = first[first["Finding Labels"].str.split("|").map(lambda s: label in s) & ~first["Patient ID"].isin(used)]
        pick = pool.iloc[rng.choice(len(pool), k, replace=False)]
        chosen.append(pick)
        used |= set(pick["Patient ID"])
    demo = pd.concat(chosen).sort_values("Image Index")
    (HERE / "images").mkdir(exist_ok=True)
    for f in demo["Image Index"]:
        shutil.copyfile(img / f, HERE / "images" / f)
    demo.assign(sha256=[hashlib.sha256((HERE / "images" / f).read_bytes()).hexdigest() for f in demo["Image Index"]])[
        ["Image Index", "Finding Labels", "Patient Age", "Patient Gender", "View Position", "sha256"]
    ].rename(columns={"Image Index": "image", "Finding Labels": "nih_labels", "Patient Age": "age",
                      "Patient Gender": "sex", "View Position": "view"}).to_csv(HERE / "images" / "manifest.csv", index=False)


if __name__ == "__main__":
    main()
