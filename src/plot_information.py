"""Figure 6. Derive both statistics from the complete transcript distribution."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import (BLUE, GRAY, RULE, TEAL, TEXT, box, figure, finish,
                          one, read, select, text, title)

METHODS = ("Common", "Opt70", "Cap70", "Drop")
CASES = ("random70", "correlated70", "shifted20", "balanced_correlated",
         "known_value_balanced")
LABELS = ("70% random", "70% linked", "20% linked", "50% linked", "50% fixed x")


def measures(folder):
    stored = select(read(folder/"inference.csv"), family="field_full_transcript")
    if len(stored) != 20:
        raise ValueError("Expected four methods and five scenarios")
    values = np.empty((2, len(CASES), len(METHODS)))
    with np.load(folder/"exact_joint_probabilities.npz", allow_pickle=False) as data:
        for i, case in enumerate(CASES):
            for j, method in enumerate(METHODS):
                joint = data[case+"_"+method+"_joint"]
                if not np.all(joint >= 0) or abs(joint.sum()-1) > 1e-10:
                    raise ValueError("Invalid joint distribution")
                prior = joint.sum(axis=1)
                product = np.outer(prior, joint.sum(axis=0))
                mask = joint > 0
                bits = np.sum(joint[mask]*np.log2(joint[mask]/product[mask]))
                accuracy = joint.max(axis=0).sum()
                row = one(stored, scenario=case, method=method)
                if (abs(accuracy-float(row["map_accuracy"])) > 1e-10 or
                        abs(bits-float(row["mutual_information_bits"])) > 1e-10):
                    raise ValueError("Statistics disagree with the released transcript table")
                values[:, i, j] = (100*(accuracy-prior.max()), 1000*bits)
    values[np.abs(values) < 1e-9] = 0
    return values


def draw(values, folder):
    fig = figure(186)
    for k, (letter, label, color, limit) in enumerate([
            ("a", "Accuracy gain (percentage points)", BLUE, 20),
            ("b", "Mutual information (millibits)", TEAL, 100)]):
        top = (6, 102)[k]
        title(fig, top, letter, label)
        text(fig, 194, top, "0", 7.05, GRAY, ha="right")
        box(fig, 197, top-1.05, 24, 2.1, color)
        text(fig, 224, top, str(limit), 7.05, GRAY)
        for j, name in enumerate(("Common", "Opt-70", "Cap-70", "Drop†")):
            text(fig, 79+45*j, top+13, name, 7.4, TEXT, True, "center")
        for i, tag in enumerate(LABELS):
            y = top+26+i*12.3
            text(fig, 1, y+1, tag, 7.4)
            for j in range(len(METHODS)):
                val = values[k, i, j]
                if not 0 <= val <= limit:
                    raise ValueError("Metric outside the indicated in-cell scale")
                left = 60+45*j
                label = "0" if val == 0 else (f"{val:.3f}" if val < .01 else f"{val:.2f}")
                text(fig, left+19, y-.3, label, 7.2, TEXT, ha="center")
                box(fig, left, y+4.0, 38, 1.55, RULE)
                if val:
                    box(fig, left, y+4.0, 38*val/limit, 1.55, color, z=2)
    finish(fig, folder, "tier_inference")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root/"results/examples")
    parser.add_argument("--out", type=Path, default=root/"figures")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    values = measures(args.input)
    draw(values, args.out)
    print("Checked", values.size, "statistics from 20 complete transcript distributions")

