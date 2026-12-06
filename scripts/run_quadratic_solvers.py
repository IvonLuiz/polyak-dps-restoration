#!/usr/bin/env python3
"""Compare quadratic solvers on MAP restoration of a blurred Tiny ImageNet image.

1. Validation: every solver's minimizer must match the closed-form Wiener filter.
2. Conditioning of the Hessian Q as blur and noise vary.
3. Solvers (GD, CG, nonlinear CG, PCG) on easy, medium and hard cases.
4. Early stopping of least squares without the prior (oracle PSNR peaks are diagnostic only).
5. Cost of Newton with a dense Hessian on small patches.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import optimization_quadratic as R
from denoising import load_image


def save_json(path, value, indent):
    path.write_text(json.dumps(value, indent=indent))


class Setup:
    """Clean reference, fitted prior and the degraded problems built from them."""

    def __init__(self, size, demo_index, seed, output):
        manifest = json.loads((ROOT / "outputs/wiener_rgb256/experimento.json").read_text())
        dataset = ROOT / "data/tiny-imagenet-200"
        reference = dataset / manifest["evaluation_paths"][demo_index]
        training_paths = manifest["prior_paths"]
        assert str(reference.relative_to(dataset)) not in training_paths
        self.N, self.seed = size, seed
        self.x_true = load_image(reference, "L", image_size=size)
        training = [load_image(dataset / path, "L", image_size=size) for path in training_paths]
        save_json(output / "manifest.json", dict(
            size=size, mode="L", seed=seed, reference=str(reference.relative_to(dataset)),
            training_paths=training_paths,
            prior="fitted radial power law; empirical observation mean",
            boundary="periodic", metrics="unclipped PSNR",
            early_stopping="oracle PSNR peaks are diagnostic, not deployable stopping rules"), 2)
        self.A, self.alpha = R.ajustar_psd(training, size)
        self.S = R.psd_modelo((size, size), self.A, self.alpha)
        print(f"PSD ajustada: S(r) = {self.A:.3g} (r^2 + r0^2)^(-{self.alpha:.2f}/2)")

    def problem(self, sigma_blur, sigma, weight=1.0):
        """Blur and noise the reference; return (otf, observation, quadratic problem)."""
        otf = R.otf_gaussiana((self.N, self.N), sigma_blur)
        y = R.degradar(self.x_true, otf, sigma, np.random.default_rng(self.seed))
        return otf, y, R.ProblemaQuadratico(otf, self.S, sigma, y, weight)


def validation(setup):
    print("\n=== Exp 1: validação (todos os métodos devem coincidir com o Wiener) ===")
    sigma_blur, sigma = 2.0, 0.05
    otf, y, problem = setup.problem(sigma_blur, sigma)
    restored = R.wiener(otf, setup.S, sigma, y)
    minimizer = problem.solucao() + problem.media
    print(f"|minimizador de f - Wiener|/|Wiener| = "
          f"{np.linalg.norm(minimizer - restored) / np.linalg.norm(restored):.2e}")
    print(f"PSNR: observação {R.psnr(setup.x_true, y):.2f} dB | Wiener "
          f"{R.psnr(setup.x_true, restored):.2f} dB | kappa(Q) = {problem.kappa():.3g}")


def conditioning(setup, output):
    print("\n=== Exp 2: condicionamento ===")
    blurs, sigmas = [0.5, 1, 1.5, 2, 3, 4], [0.01, 0.05, 0.1]
    table = []
    for sigma in sigmas:
        for sigma_blur in blurs:
            otf, y, problem = setup.problem(sigma_blur, sigma)
            table.append(dict(sigma_blur=sigma_blur, sigma=sigma, kappa=problem.kappa(),
                              qmin=float(problem.q.min()), qmax=float(problem.q.max()),
                              psnr_obs=R.psnr(setup.x_true, y),
                              psnr_wiener=R.psnr(setup.x_true, R.wiener(otf, setup.S, sigma, y))))
    print(f"{'blur':>5} {'sigma':>6} {'kappa(Q)':>10} {'qmin':>9} {'qmax':>9} {'PSNR obs':>9} {'PSNR Wiener':>12}")
    for row in table:
        print(f"{row['sigma_blur']:5.1f} {row['sigma']:6.2f} {row['kappa']:10.3g} {row['qmin']:9.3g} "
              f"{row['qmax']:9.3g} {row['psnr_obs']:9.2f} {row['psnr_wiener']:12.2f}")
    save_json(output / "condicionamento.json", table, 1)

    N = setup.N
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for sigma in sigmas:
        ax[0].semilogy(blurs, [row["kappa"] for row in table if row["sigma"] == sigma], "o-",
                       label=f"σ ruído = {sigma}")
    ax[0].set(xlabel="σ do desfoque (pixels)", ylabel="κ(Q) = q_max / q_min",
              title="Número de condição da Hessiana")
    _, _, problem = setup.problem(2.0, 0.05)
    frequencies = np.fft.fftfreq(N)[:N // 2]
    ax[1].semilogy(frequencies, (problem.h2 / problem.sigma**2)[0, :N // 2], label="dado: |H|²/σ²")
    ax[1].semilogy(frequencies, (1 / setup.S)[0, :N // 2], label="prior: 1/S(ω)")
    ax[1].semilogy(frequencies, problem.q[0, :N // 2], "k--", lw=2, label="Q = soma")
    ax[1].set(xlabel="frequência (ciclos/pixel)", ylabel="autovalor",
              title="Autovalores de Q ao longo de um eixo\n(blur 2 px, σ = 0.05)")
    for sigma_blur, sigma in [(1, 0.1), (2, 0.05), (4, 0.01)]:
        _, _, problem = setup.problem(sigma_blur, sigma)
        ax[2].semilogy(np.sort(problem.q.ravel())[::-1],
                       label=f"blur {sigma_blur}, σ {sigma}  (κ={problem.kappa():.1e})")
    ax[2].set(xlabel="índice do autovalor (ordenado)", title="Espectro completo de Q")
    for axis in ax:
        axis.legend()
        axis.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "fig_condicionamento.png", dpi=130)
    plt.close()


def solvers(setup, output):
    print("\n=== Exp 3: comparação de algoritmos no subproblema quadrático ===")
    cases = {"fácil (blur 1, σ=0.1)": (1.0, 0.1), "médio (blur 2, σ=0.05)": (2.0, 0.05),
             "difícil (blur 4, σ=0.01)": (4.0, 0.01)}
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, (case, (sigma_blur, sigma)) in zip(axs, cases.items()):
        _, _, problem = setup.problem(sigma_blur, sigma)
        solution = problem.solucao()
        start = np.zeros_like(solution)
        kappa = problem.kappa()
        common = dict(x_ref=solution, x_true=setup.x_true)
        methods = [
            ("GD passo fixo 1/L", lambda: R.gradiente(problem, start, "fixo", **common)),
            ("GD busca exata", lambda: R.gradiente(problem, start, "exato", **common)),
            ("GD Armijo", lambda: R.gradiente(problem, start, "armijo", **common)),
            ("GC linear", lambda: R.cg_linear(problem, start, **common)),
            ("GC não linear FR+Armijo", lambda: R.cg_nao_linear(problem, start, "FR", **common)),
            ("GC não linear PR+Armijo", lambda: R.cg_nao_linear(problem, start, "PR", **common)),
            ("PCG (M = prior)", lambda: R.cg_linear(problem, start, precond=problem.precond_prior, **common)),
            ("PCG (M = Q, ~Newton)", lambda: R.cg_linear(problem, start, precond=problem.precond_exato, **common)),
        ]
        print(f"\n-- {case}: κ(Q) = {kappa:.3g}")
        print(f"{'método':<26}{'iter':>6}{'FFTs':>8}{'tempo(s)':>10}{'erro rel.':>11}  parada")
        for label, solve in methods:
            problem.ffts = 0
            history = solve()
            ax.semilogy(history["it"], np.maximum(history["errQ"], 1e-16),
                        "--" if "PCG" in label else "-", label=label)
            print(f"{label:<26}{history['iters']:6d}{history['ffts_total']:8d}{history['tempo']:10.3f}"
                  f"{history['err'][-1]:11.2e}  {history['motivo']}")
            rows.append(dict(caso=case, kappa=kappa, metodo=label, iters=history["iters"],
                             ffts=history["ffts_total"], tempo=history["tempo"],
                             diagnostic_seconds=history["diagnostic_seconds"],
                             diagnostic_ffts=history["diagnostic_ffts"],
                             erro_rel=float(history["err"][-1]), parada=history["motivo"]))
        k = np.arange(0, 4001)
        rate_cg = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)
        ax.semilogy(k, (1 - 1 / kappa) ** k, "k:", lw=1.2, label=r"GD 1/L: $(1-1/\kappa)^k$")
        ax.semilogy(k, 2 * rate_cg ** k, "k-.", lw=1.2,
                    label="teoria CG: $2((\\sqrt{\\kappa}-1)/(\\sqrt{\\kappa}+1))^k$")
        ax.set(xlim=(0, 4000), ylim=(1e-08, 3),
               xlabel="iterações (limites teóricos: GD 1/L e CG linear)",
               ylabel="$\\|x_k-x^*\\|_Q/\\|x^*\\|_Q$", title=f"{case}\nκ(Q) = {kappa:.2g}")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(output / "fig_convergencia.png", dpi=130)
    plt.close()
    save_json(output / "algoritmos.json", rows, 1)


def early_stopping(setup, output):
    print("\n=== Exp 4: parada antecipada (mínimos quadrados SEM prior) ===")
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, (sigma_blur, sigma) in zip(axs, [(1.5, 0.05), (2.0, 0.05), (2.0, 0.1)]):
        otf, y, with_prior = setup.problem(sigma_blur, sigma)
        least_squares = R.ProblemaQuadratico(otf, setup.S, sigma, y, peso_prior=0.0)
        psnr_wiener = R.psnr(setup.x_true, R.wiener(otf, setup.S, sigma, y))
        solution = with_prior.solucao()
        start = np.zeros_like(solution)
        least_squares.ffts = 0
        gd = R.gradiente(least_squares, start, "fixo", maxit=3000, tol=0, x_ref=solution, x_true=setup.x_true)
        least_squares.ffts = 0
        cg = R.cg_linear(least_squares, start, maxit=120, tol=0, x_ref=solution, x_true=setup.x_true)
        k_gd, k_cg = int(np.nanargmax(gd["psnr"])), int(np.nanargmax(cg["psnr"]))
        rows.append(dict(
            blur=sigma_blur, sigma=sigma, wiener_psnr=psnr_wiener,
            gd_oracle_iteration=k_gd, gd_oracle_psnr=float(gd["psnr"][k_gd]),
            cg_oracle_iteration=k_cg, cg_oracle_psnr=float(cg["psnr"][k_cg]),
            gd_last_psnr=float(gd["psnr"][-1]),
            gd_last_relative_gradient=float(gd["gnorm"][-1] / gd["gnorm"][0]),
            cg_last_psnr=float(cg["psnr"][-1]),
            note="Finite iteration budgets, not proof of convergence; oracle maxima use reference."))
        ax.semilogx(np.maximum(gd["it"], 1), gd["psnr"], label="GD (passo 1/L); máximo é oráculo")
        ax.semilogx(np.maximum(cg["it"], 1), cg["psnr"], label="GC; máximo é oráculo")
        ax.axhline(psnr_wiener, color="k", ls="--", label=f"Wiener ({psnr_wiener:.2f} dB)")
        ax.plot(max(k_gd, 1), gd["psnr"][k_gd], "o", color="C0")
        ax.plot(max(k_cg, 1), cg["psnr"][k_cg], "o", color="C1")
        ax.set(xlabel="iteração", ylabel="PSNR (dB)", title=f"blur {sigma_blur}, σ = {sigma}")
        ax.grid(alpha=0.3)
        print(f"blur {sigma_blur}, σ {sigma}: Wiener {psnr_wiener:.2f} dB | GD melhor k={k_gd} -> "
              f"{gd['psnr'][k_gd]:.2f} dB | GC melhor k={k_cg} -> {cg['psnr'][k_cg]:.2f} dB | "
              f"GD final -> {gd['psnr'][-1]:.2f} dB")
    axs[0].legend()
    plt.tight_layout()
    plt.savefig(output / "fig_parada_antecipada.png", dpi=130)
    plt.close()
    save_json(output / "early_stopping.json", rows, 2)


def newton_cost(setup, output):
    print("\n=== Exp 5: Newton (Hessiana densa) em patches n x n ===")
    print(f"{'patch':>6}{'n=pixels':>9}{'t Newton(s)':>13}{'t CG(s)':>10}{'t Fourier(s)':>14}"
          f"{'|x_N - Wiener|/|Wiener|':>26}")
    times = []
    for P in [8, 16, 24, 32]:
        patch = setup.x_true[:P, :P]
        otf = R.otf_gaussiana((P, P), 2.0)
        y = R.degradar(patch, otf, 0.05, np.random.default_rng(setup.seed))
        problem = R.ProblemaQuadratico(otf, R.psd_modelo((P, P), setup.A, setup.alpha), 0.05, y)
        started = time.perf_counter()
        dense = R.hessiana_densa(problem.q)
        t_build = time.perf_counter() - started
        started = time.perf_counter()
        newton = R.newton_um_passo(dense, problem.b.ravel(), np.zeros(P * P)).reshape(P, P)
        t_newton = time.perf_counter() - started
        t_cg = R.cg_linear(problem, np.zeros((P, P)), tol=1e-08)["tempo"]
        started = time.perf_counter()
        exact = problem.solucao()
        t_fourier = time.perf_counter() - started
        error = np.linalg.norm(newton - exact) / np.linalg.norm(exact)
        print(f"{P:>4}x{P:<2}{P * P:9d}{t_newton:13.4f}{t_cg:10.4f}{t_fourier:14.6f}{error:26.2e}")
        times.append((P * P, t_build + t_newton, t_cg, t_fourier))
    save_json(output / "newton_times.json", times, 2)

    times = np.array(times)
    plt.figure(figsize=(5.5, 4))
    plt.loglog(times[:, 0], times[:, 1], "o-", label="Newton denso (montagem + solve)")
    plt.loglog(times[:, 0], times[:, 2], "s-", label="GC; máximo é oráculo")
    plt.loglog(times[:, 0], times[:, 3], "^-", label="Fourier (forma fechada)")
    plt.xlabel("n = nº de pixels do patch")
    plt.ylabel("tempo (s)")
    plt.title("Custo: Newton vs GC vs Fourier")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(output / "fig_newton_custo.png", dpi=130)
    plt.close()


def wiener_example(setup, output):
    otf, y, _ = setup.problem(2.0, 0.05)
    restored = R.wiener(otf, setup.S, 0.05, y)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    titles = ["original", f"observação ({R.psnr(setup.x_true, y):.1f} dB)",
              f"Wiener ({R.psnr(setup.x_true, restored):.1f} dB)"]
    for axis, image, title in zip(ax, [setup.x_true, y, restored], titles):
        axis.imshow(np.clip(image, 0, 1), cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.axis("off")
    plt.tight_layout()
    plt.savefig(output / "fig_wiener_exemplo.png", dpi=130)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--demo-index", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.size < 16:
        parser.error("--size must be at least 16")
    output = ROOT / "outputs" / f"quadratic_solvers_l{args.size}_seed{args.seed}_image{args.demo_index}"
    output.mkdir(parents=True, exist_ok=True)

    setup = Setup(args.size, args.demo_index, args.seed, output)
    validation(setup)
    conditioning(setup, output)
    solvers(setup, output)
    early_stopping(setup, output)
    newton_cost(setup, output)
    wiener_example(setup, output)
    print(f"\nFiguras e tabelas salvas em {output}")


if __name__ == "__main__":
    main()
