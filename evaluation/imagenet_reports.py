"""Export ImageNet benchmark tables (CSV and LaTeX) and comparison galleries."""

import csv
import json
from pathlib import Path

import numpy as np

from data_preparation.prepare_imagenet_noisy import SEED


METHODS = {
    "noisy": "Observação ruidosa",
    "wiener_local": "Wiener local",
    "wiener_spectral": "Wiener espectral",
    "dps": "DPS",
    "dps_armijo": "DPS + Armijo",
    "dps_projection": "DPS + projeção",
    "ddrm": "DDRM",
}
PAIRS = (                       # (variant, baseline) for paired differences
    ("dps_armijo", "dps"),
    ("dps", "ddrm"),
    ("dps_projection", "dps"),
    ("dps_projection", "ddrm"),
)
SUMMARY_METRICS = ("psnr_db", "ssim", "mse", "discrepancy", "total_seconds", "projection_seconds",
                   "sampling_steps", "network_calls", "input_backwards", "peak_cuda_mib")
SPREAD_METRICS = ("psnr_db", "ssim", "total_seconds")
DELTA_METRICS = ("psnr_db", "ssim", "total_seconds", "network_calls", "input_backwards")
BOOTSTRAP_RESAMPLES = 2000


def restoration_path(output, method, name, sigma8):
    return output / "restorations" / method / f"sigma_{sigma8}" / f"{Path(name).stem}.npy"


def write_csv(path, rows):
    """Write through a temporary file so readers never see a partial CSV."""
    temporary = path.with_suffix(".part")
    with temporary.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def summarize(grouped, target):
    """Mean (and spread) of each metric per noise level and method."""
    summary = []
    for (sigma8, method), cases in grouped.items():
        if method not in METHODS:
            continue
        items = list(cases.values())
        entry = dict(sigma_8bit=sigma8, method=method, n_images=len(items), target_images=target)
        for metric in SUMMARY_METRICS:
            values = [item[metric] for item in items if item[metric] is not None]
            entry[f"{metric}_mean"] = float(np.mean(values)) if values else None
            if metric in SPREAD_METRICS:
                entry[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        entry["total_seconds_median"] = float(np.median([item["total_seconds"] for item in items]))
        entry["projection_active_pct"] = (
            100 * sum(item["projection_active"] for item in items) / len(items)
            if method.endswith("_projection") else None)
        summary.append(entry)
    order = list(METHODS)
    return sorted(summary, key=lambda row: (row["sigma_8bit"], order.index(row["method"])))


def paired_deltas(grouped):
    """Mean paired difference with a bootstrap 95% interval, on the images both methods share."""
    deltas = []
    for sigma8 in sorted({sigma for sigma, _ in grouped}):
        for variant, baseline in PAIRS:
            left = grouped.get((sigma8, variant), {})
            right = grouped.get((sigma8, baseline), {})
            names = sorted(left.keys() & right.keys())
            if not names:
                continue
            rng = np.random.default_rng(SEED)
            sample = (rng.integers(0, len(names), size=(BOOTSTRAP_RESAMPLES, len(names)))
                      if len(names) >= 2 else None)
            for metric in DELTA_METRICS:
                differences = np.array([left[name][metric] - right[name][metric] for name in names])
                low, high = (None, None) if sample is None else np.quantile(
                    differences[sample].mean(axis=1), [0.025, 0.975])
                deltas.append(dict(
                    sigma_8bit=sigma8, variant=variant, baseline=baseline, metric=metric,
                    n_images=len(names), mean_delta=float(differences.mean()),
                    ci95_low=low, ci95_high=high,
                ))
    return deltas


def latex_table(caption, columns, header, rows):
    return [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}",
            rf"\begin{{tabular}}{{{columns}}}", header + r" \\ \hline",
            *(row + r" \\" for row in rows), r"\end{tabular}", r"\end{table}", ""]


def latex_tables(summary, deltas):
    tex = ["% Generated from the benchmark database. Review evaluation coverage before publishing."]
    for sigma8 in sorted({row["sigma_8bit"] for row in summary}):
        rows = [row for row in summary if row["sigma_8bit"] == sigma8]
        tex += latex_table(
            rf"ImageNet, ruído ${sigma8}/255$.", "lrrrr",
            r"Método & $N$ & PSNR (dB) & SSIM & s/img",
            [f"{METHODS[row['method']]} & {row['n_images']} & {row['psnr_db_mean']:.2f} & "
             f"{row['ssim_mean']:.3f} & {row['total_seconds_median']:.3f}" for row in rows])

        lines = []
        for row in deltas:
            if row["metric"] == "psnr_db" and row["sigma_8bit"] == sigma8:
                low, high = row["ci95_low"], row["ci95_high"]
                ci = "--" if low is None else f"[{low:+.2f}, {high:+.2f}]"
                lines.append(rf"\shortstack[l]{{{METHODS[row['variant']]} \\ vs. "
                             rf"{METHODS[row['baseline']]}}} & {row['n_images']} & "
                             f"{row['mean_delta']:+.2f} {ci}")
        if lines:
            tex += latex_table(rf"Ganho pareado em PSNR; ruído ${sigma8}/255$.", "lrr",
                               r"Comparação & $N$ & dB [IC 95\%]", lines)

        cost = []
        for row in rows:
            if row["method"] == "noisy":
                continue
            gpu = row["peak_cuda_mib_mean"]
            cost.append(f"{METHODS[row['method']]} & {row['total_seconds_median']:.3f} & "
                        f"{row['sampling_steps_mean']:.0f} & {row['network_calls_mean']:.1f} & "
                        f"{row['input_backwards_mean']:.0f} & {'--' if gpu is None else f'{gpu:.0f}'}")
        tex += latex_table(rf"Custo por imagem com ruído ${sigma8}/255$.", "lrrrrr",
                           r"Método & s/img & Passos & NFE & Backward & MiB", cost)
    return tex


def export_results(connection, output, target):
    """Write per_image.csv, summary.csv, paired_deltas.csv and tables.tex from the database."""
    rows = {}
    for payload, in connection.execute("SELECT payload FROM cases ORDER BY image, sigma, family"):
        for row in json.loads(payload):
            rows[(row["image"], row["sigma_8bit"], row["method"])] = row
    rows = list(rows.values())
    grouped = {}
    for row in rows:
        grouped.setdefault((row["sigma_8bit"], row["method"]), {})[row["image"]] = row
    summary, deltas = summarize(grouped, target), paired_deltas(grouped)

    write_csv(output / "per_image.csv", rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_deltas.csv", deltas)
    temporary = output / "tables.tex.part"
    temporary.write_text("\n".join(latex_tables(summary, deltas)), encoding="utf-8")
    temporary.replace(output / "tables.tex")


def save_gallery(output, name, sigma8, clean, estimates):
    """Save a comparison grid for one image and noise level; clipping is for display only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gallery = output / "gallery"
    gallery.mkdir(exist_ok=True)
    tiles = [("Referência", clean)]
    tiles.extend((label, estimates[key]) for key, label in METHODS.items() if key in estimates)
    nrows = (len(tiles) + 3) // 4
    fig, axes = plt.subplots(nrows, 4, figsize=(13, 3 * nrows), squeeze=False,
                             layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (label, image) in zip(axes.flat, tiles):
        ax.imshow(np.clip(image, 0, 1))
        ax.set_title(label)
    fig.suptitle(f"{name} | sigma = {sigma8}/255")
    fig.savefig(gallery / f"{Path(name).stem}_sigma{sigma8}.png", dpi=120)
    plt.close(fig)


def export_gallery(connection, output, names, sigmas, prepared):
    """Render the selected cases with every restoration saved so far."""
    for name in names:
        for sigma8 in sigmas:
            estimates = {}
            for payload, in connection.execute(
                "SELECT payload FROM cases WHERE image = ? AND sigma = ?", (name, sigma8),
            ):
                for row in json.loads(payload):
                    if row["method"] != "noisy":
                        estimates[row["method"]] = np.load(
                            restoration_path(output, row["method"], name, sigma8), allow_pickle=False)
            if estimates:
                estimates["noisy"] = prepared.load(name, sigma8)
                save_gallery(output, name, sigma8, prepared.load(name), estimates)
