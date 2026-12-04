"""Export ImageNet restorations, comparison galleries, and result tables."""

import csv
import json
from pathlib import Path

import numpy as np

from data_preparation.prepare_imagenet_noisy import SEED
from evaluation.imagenet_evaluation import load_case


METHODS = {
    "noisy": "Observação ruidosa",
    "wiener_local": "Wiener local",
    "wiener_spectral": "Wiener espectral",
    "dps": "DPS",
    "dps_armijo": "DPS + Armijo",
    "dps_1000": "DPS (1.000 passos)",
    "dps_projection": "DPS + projeção",
    "dps_armijo_projection": "DPS + Armijo + projeção",
    "ddrm": "DDRM",
    "ddrm_projection": "DDRM + projeção",
}
PAIRS = (
    ("dps_armijo", "dps"),
    ("dps_1000", "dps"),
    ("dps_1000", "ddrm"),
    ("dps", "ddrm"),
    ("dps_projection", "dps"),
    ("dps_armijo_projection", "dps"),
    ("dps_armijo_projection", "dps_armijo"),
    ("dps_armijo_projection", "dps_projection"),
    ("ddrm_projection", "ddrm"),
)


def save_gallery(output, name, sigma8, clean, estimates):
    """Save a comparison grid for a predetermined image and noise level."""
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


def write_csv(path, rows):
    """Publish a complete report without exposing partially written CSVs."""
    temporary = path.with_suffix(".part")
    with temporary.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def export_results(connection, output, target):
    """Summarize completed cases and emit article tables with explicit coverage."""
    unique = {}
    for payload, in connection.execute("SELECT payload FROM cases ORDER BY image, sigma, family"):
        for row in json.loads(payload):
            unique[(row["image"], row["sigma_8bit"], row["method"])] = row
    rows = list(unique.values())
    write_csv(output / "per_image.csv", rows)
    grouped = {}
    for row in rows:
        grouped.setdefault((row["sigma_8bit"], row["method"]), {})[row["image"]] = row
    summary, deltas = [], []
    tex = ["% Generated from the benchmark database. Review evaluation coverage before publishing."]
    for sigma8 in sorted({sigma for sigma, _ in grouped}):
        tex.extend([
            r"\begin{table}[htbp]", r"\centering",
            rf"\caption{{ImageNet, ruído ${sigma8}/255$.}}",
            r"\begin{tabular}{lrrrr}",
            r"Método & $N$ & PSNR (dB) & SSIM & s/img \\ \hline",
        ])
        for method, label in METHODS.items():
            items = list(grouped.get((sigma8, method), {}).values())
            if not items:
                continue
            entry = dict(sigma_8bit=sigma8, method=method, n_images=len(items), target_images=target)
            for metric in ("psnr_db", "ssim", "mse", "discrepancy", "total_seconds",
                           "projection_seconds", "sampling_steps", "network_calls", "input_backwards",
                           "peak_cuda_mib"):
                values = [item[metric] for item in items if item[metric] is not None]
                entry[f"{metric}_mean"] = float(np.mean(values)) if values else None
                if metric in ("psnr_db", "ssim", "total_seconds"):
                    entry[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            entry["total_seconds_median"] = float(np.median([item["total_seconds"] for item in items]))
            entry["projection_active_pct"] = (
                100 * sum(item["projection_active"] for item in items) / len(items)
                if method.endswith("_projection") else None)
            summary.append(entry)
            tex.append(f"{label} & {len(items)} & {entry['psnr_db_mean']:.2f} & "
                       f"{entry['ssim_mean']:.3f} & {entry['total_seconds_median']:.3f} " + r"\\")
        tex.extend([r"\end{tabular}", r"\end{table}", ""])

        for variant, baseline in PAIRS:
            left = grouped.get((sigma8, variant), {})
            right = grouped.get((sigma8, baseline), {})
            names = sorted(left.keys() & right.keys())
            if not names:
                continue
            rng = np.random.default_rng(SEED)
            sample = rng.integers(0, len(names), size=(2000, len(names))) if len(names) >= 2 else None
            for metric in ("psnr_db", "ssim", "total_seconds", "network_calls", "input_backwards"):
                differences = np.array([left[name][metric] - right[name][metric] for name in names])
                low, high = (None, None) if sample is None else np.quantile(
                    differences[sample].mean(axis=1), [0.025, 0.975])
                deltas.append(dict(
                    sigma_8bit=sigma8, variant=variant, baseline=baseline, metric=metric,
                    n_images=len(names), mean_delta=float(differences.mean()),
                    ci95_low=low, ci95_high=high,
                ))
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_deltas.csv", deltas)
    if deltas:
        noise_levels = sorted({row["sigma_8bit"] for row in deltas})
        for sigma8 in noise_levels:
            tex.extend([
                r"\begin{table}[htbp]", r"\centering",
                rf"\caption{{Ganho pareado em PSNR; ruído ${sigma8}/255$.}}",
                r"\begin{tabular}{lrr}",
                r"Comparação & $N$ & dB [IC 95\%] \\ \hline",
            ])
            for row in deltas:
                if row["metric"] != "psnr_db" or row["sigma_8bit"] != sigma8:
                    continue
                low, high = row["ci95_low"], row["ci95_high"]
                ci = "--" if low is None else f"[{low:+.2f}, {high:+.2f}]"
                tex.append(rf"\shortstack[l]{{{METHODS[row['variant']]} \\ vs. "
                           rf"{METHODS[row['baseline']]}}} & {row['n_images']} & "
                           f"{row['mean_delta']:+.2f} {ci} " + r"\\")
            tex.extend([r"\end{tabular}", r"\end{table}", ""])

    for sigma8 in sorted({row["sigma_8bit"] for row in summary}):
        tex.extend([
            r"\begin{table}[htbp]", r"\centering",
            rf"\caption{{Custo por imagem com ruído ${sigma8}/255$.}}",
            r"\begin{tabular}{lrrrrr}",
            r"Método & s/img & Passos & NFE & Backward & MiB \\ \hline",
        ])
        for row in summary:
            if row["sigma_8bit"] != sigma8 or row["method"] == "noisy":
                continue
            gpu = row["peak_cuda_mib_mean"]
            gpu_cell = "--" if gpu is None else f"{gpu:.0f}"
            tex.append(f"{METHODS[row['method']]} & {row['total_seconds_median']:.3f} & "
                       f"{row['sampling_steps_mean']:.0f} & {row['network_calls_mean']:.1f} & "
                       f"{row['input_backwards_mean']:.0f} & {gpu_cell} " + r"\\")
        tex.extend([r"\end{tabular}", r"\end{table}", ""])
    temp_tex = output / "tables.tex.part"
    temp_tex.write_text("\n".join(tex), encoding="utf-8")
    temp_tex.replace(output / "tables.tex")


def restoration_path(output, method, name, sigma8):
    return output / "restorations" / method / f"sigma_{sigma8}" / f"{Path(name).stem}.npy"


def export_gallery(connection, output, names, sigmas, images, prepared):
    """Render selected cases using the available restorations in SQLite."""
    for name in names:
        for sigma8 in sigmas:
            estimates = {}
            for payload, in connection.execute(
                "SELECT payload FROM cases WHERE image = ? AND sigma = ?", (name, sigma8),
            ):
                for row in json.loads(payload):
                    method = row["method"]
                    if method != "noisy":
                        estimates[method] = np.load(
                            restoration_path(output, method, name, sigma8), allow_pickle=False)
            if estimates:
                clean, estimates["noisy"] = load_case(images, prepared, name, sigma8)
                save_gallery(output, name, sigma8, clean, estimates)
