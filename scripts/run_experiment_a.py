"""Run the five supplied quadratic experiments with corrected metrics, cost accounting and theory labels."""
import os, json, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import optimization_quadratic as R
from denoising import load_image
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--size', type=int, default=128)
parser.add_argument('--demo-index', type=int, default=10)
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
if args.size < 16:
    parser.error('--size must be at least 16')
SAIDA = ROOT / 'outputs' / f'experiment_a_l{args.size}_seed{args.seed}_image{args.demo_index}'
os.makedirs(SAIDA, exist_ok=True)
N = args.size
SEED = args.seed
manifest = json.loads((ROOT / 'outputs/wiener_rgb256/experimento.json').read_text())
dataset = ROOT / 'data/tiny-imagenet-200'
reference_path = dataset / manifest['evaluation_paths'][args.demo_index]
x_true = load_image(reference_path, 'L', image_size=N)
training_paths = manifest['prior_paths']
treino = [load_image(dataset / p, 'L', image_size=N) for p in training_paths]
assert str(reference_path.relative_to(dataset)) not in training_paths
(SAIDA / 'manifest.json').write_text(json.dumps(dict(size=N, mode='L', seed=SEED,
    reference=str(reference_path.relative_to(dataset)), training_paths=training_paths,
    prior='fitted radial power law; empirical observation mean',
    boundary='periodic', metrics='unclipped PSNR',
    early_stopping='oracle PSNR peaks are diagnostic, not deployable stopping rules'), indent=2))
(A_psd, alpha_psd) = R.ajustar_psd(treino, N)
S = R.psd_modelo((N, N), A_psd, alpha_psd)
print(f'PSD ajustada: S(r) = {A_psd:.3g} (r^2 + r0^2)^(-{alpha_psd:.2f}/2)')

def montar(sigma_blur, sigma, seed=SEED, peso=1.0):
    rng = np.random.default_rng(seed)
    otf = R.otf_gaussiana((N, N), sigma_blur)
    y = R.degradar(x_true, otf, sigma, rng)
    return (otf, y, R.ProblemaQuadratico(otf, S, sigma, y, peso))
print('\n=== Exp 1: validação (todos os métodos devem coincidir com o Wiener) ===')
(sb, sg) = (2.0, 0.05)
(otf, y, prob) = montar(sb, sg)
xw = R.wiener(otf, S, sg, y)
x_min = prob.solucao() + prob.media
print(f'|minimizador de f - Wiener|/|Wiener| = {np.linalg.norm(x_min - xw) / np.linalg.norm(xw):.2e}')
print(f'PSNR: observação {R.psnr(x_true, y):.2f} dB | Wiener {R.psnr(x_true, xw):.2f} dB | kappa(Q) = {prob.kappa():.3g}')
print('\n=== Exp 2: condicionamento ===')
blurs = [0.5, 1, 1.5, 2, 3, 4]
sigmas = [0.01, 0.05, 0.1]
tab = []
for sg_ in sigmas:
    for sb_ in blurs:
        (o, yy, pr) = montar(sb_, sg_)
        w_ = R.wiener(o, S, sg_, yy)
        tab.append(dict(sigma_blur=sb_, sigma=sg_, kappa=pr.kappa(), qmin=float(pr.q.min()), qmax=float(pr.q.max()), psnr_obs=R.psnr(x_true, yy), psnr_wiener=R.psnr(x_true, w_)))
print(f"{'blur':>5} {'sigma':>6} {'kappa(Q)':>10} {'qmin':>9} {'qmax':>9} {'PSNR obs':>9} {'PSNR Wiener':>12}")
for t in tab:
    print(f"{t['sigma_blur']:5.1f} {t['sigma']:6.2f} {t['kappa']:10.3g} {t['qmin']:9.3g} {t['qmax']:9.3g} {t['psnr_obs']:9.2f} {t['psnr_wiener']:12.2f}")
json.dump(tab, open(os.path.join(SAIDA, 'condicionamento.json'), 'w'), indent=1)
(fig, ax) = plt.subplots(1, 3, figsize=(15, 4.2))
for sg_ in sigmas:
    ks = [t['kappa'] for t in tab if t['sigma'] == sg_]
    ax[0].semilogy(blurs, ks, 'o-', label=f'σ ruído = {sg_}')
ax[0].set_xlabel('σ do desfoque (pixels)')
ax[0].set_ylabel('κ(Q) = q_max / q_min')
ax[0].set_title('Número de condição da Hessiana')
ax[0].legend()
ax[0].grid(alpha=0.3)
(o, yy, pr) = montar(2.0, 0.05)
r_ax = np.fft.fftfreq(N)[:N // 2]
ax[1].semilogy(r_ax, (pr.h2 / pr.sigma ** 2)[0, :N // 2], label='dado: |H|²/σ²')
ax[1].semilogy(r_ax, (1 / S)[0, :N // 2], label='prior: 1/S(ω)')
ax[1].semilogy(r_ax, pr.q[0, :N // 2], 'k--', lw=2, label='Q = soma')
ax[1].set_xlabel('frequência (ciclos/pixel)')
ax[1].set_ylabel('autovalor')
ax[1].set_title('Autovalores de Q ao longo de um eixo\n(blur 2 px, σ = 0.05)')
ax[1].legend()
ax[1].grid(alpha=0.3)
for (sb_, sg_) in [(1, 0.1), (2, 0.05), (4, 0.01)]:
    (o, yy, p2) = montar(sb_, sg_)
    ax[2].semilogy(np.sort(p2.q.ravel())[::-1], label=f'blur {sb_}, σ {sg_}  (κ={p2.kappa():.1e})')
ax[2].set_xlabel('índice do autovalor (ordenado)')
ax[2].set_title('Espectro completo de Q')
ax[2].legend()
ax[2].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAIDA, 'fig_condicionamento.png'), dpi=130)
plt.close()
print('\n=== Exp 3: comparação de algoritmos no subproblema quadrático ===')
casos = {'fácil (blur 1, σ=0.1)': (1.0, 0.1), 'médio (blur 2, σ=0.05)': (2.0, 0.05), 'difícil (blur 4, σ=0.01)': (4.0, 0.01)}
linhas = []
(fig, axs) = plt.subplots(1, 3, figsize=(17, 4.6))
for (ax, (nome, (sb_, sg_))) in zip(axs, casos.items()):
    (o, yy, pr) = montar(sb_, sg_)
    xs = pr.solucao()
    z = np.zeros_like(xs)
    kap = pr.kappa()
    cfg = [('GD passo fixo 1/L', lambda : R.gradiente(pr, z, 'fixo', x_ref=xs, x_true=x_true)), ('GD busca exata', lambda : R.gradiente(pr, z, 'exato', x_ref=xs, x_true=x_true)), ('GD Armijo', lambda : R.gradiente(pr, z, 'armijo', x_ref=xs, x_true=x_true)), ('GC linear', lambda : R.cg_linear(pr, z, x_ref=xs, x_true=x_true)), ('GC não linear FR+Armijo', lambda : R.cg_nao_linear(pr, z, 'FR', x_ref=xs, x_true=x_true)), ('GC não linear PR+Armijo', lambda : R.cg_nao_linear(pr, z, 'PR', x_ref=xs, x_true=x_true)), ('PCG (M = prior)', lambda : R.cg_linear(pr, z, precond=pr.precond_prior, x_ref=xs, x_true=x_true)), ('PCG (M = Q, ~Newton)', lambda : R.cg_linear(pr, z, precond=pr.precond_exato, x_ref=xs, x_true=x_true))]
    print(f'\n-- {nome}: κ(Q) = {kap:.3g}')
    print(f"{'método':<26}{'iter':>6}{'FFTs':>8}{'tempo(s)':>10}{'erro rel.':>11}  parada")
    for (rot, fn) in cfg:
        pr.ffts = 0
        h = fn()
        ls = '--' if 'PCG' in rot else '-'
        ax.semilogy(h['it'], np.maximum(h['errQ'], 1e-16), ls, label=rot)
        print(f"{rot:<26}{h['iters']:6d}{h['ffts_total']:8d}{h['tempo']:10.3f}{h['err'][-1]:11.2e}  {h['motivo']}")
        linhas.append(dict(caso=nome, kappa=kap, metodo=rot, iters=h['iters'], ffts=h['ffts_total'], tempo=h['tempo'], diagnostic_seconds=h['diagnostic_seconds'], diagnostic_ffts=h['diagnostic_ffts'], erro_rel=float(h['err'][-1]), parada=h['motivo']))
    k = np.arange(0, 4001)
    rg = 1 - 1 / kap
    rc = (np.sqrt(kap) - 1) / (np.sqrt(kap) + 1)
    ax.semilogy(k, rg ** k, 'k:', lw=1.2, label=r'GD 1/L: $(1-1/\kappa)^k$')
    ax.semilogy(k, 2 * rc ** k, 'k-.', lw=1.2, label='teoria CG: $2((\\sqrt{\\kappa}-1)/(\\sqrt{\\kappa}+1))^k$')
    ax.set_xlim(0, 4000)
    ax.set_ylim(1e-08, 3)
    ax.set_xlabel('iterações (limites teóricos: GD 1/L e CG linear)')
    ax.set_ylabel('$\\|x_k-x^*\\|_Q/\\|x^*\\|_Q$')
    ax.set_title(f'{nome}\nκ(Q) = {kap:.2g}')
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(SAIDA, 'fig_convergencia.png'), dpi=130)
plt.close()
json.dump(linhas, open(os.path.join(SAIDA, 'algoritmos.json'), 'w'), indent=1)
print('\n=== Exp 4: parada antecipada (mínimos quadrados SEM prior) ===')
early_rows = []
(fig, axs) = plt.subplots(1, 3, figsize=(16, 4.3))
for (ax, (sb_, sg_)) in zip(axs, [(1.5, 0.05), (2.0, 0.05), (2.0, 0.1)]):
    (o, yy, pr_w) = montar(sb_, sg_)
    pr_ls = R.ProblemaQuadratico(o, S, sg_, yy, peso_prior=0.0)
    xw_ = R.wiener(o, S, sg_, yy)
    psnr_w = R.psnr(x_true, xw_)
    xs_ = pr_w.solucao()
    z = np.zeros_like(xs_)
    pr_ls.ffts = 0
    hg = R.gradiente(pr_ls, z, 'fixo', maxit=3000, tol=0, x_ref=xs_, x_true=x_true)
    pr_ls.ffts = 0
    hc = R.cg_linear(pr_ls, z, maxit=120, tol=0, x_ref=xs_, x_true=x_true)
    (kg, kc) = (int(np.nanargmax(hg['psnr'])), int(np.nanargmax(hc['psnr'])))
    early_rows.append(dict(blur=sb_, sigma=sg_, wiener_psnr=psnr_w,
        gd_oracle_iteration=kg, gd_oracle_psnr=float(hg['psnr'][kg]),
        cg_oracle_iteration=kc, cg_oracle_psnr=float(hc['psnr'][kc]),
        gd_last_psnr=float(hg['psnr'][-1]), gd_last_relative_gradient=float(hg['gnorm'][-1]/hg['gnorm'][0]),
        cg_last_psnr=float(hc['psnr'][-1]),
        note='Finite iteration budgets, not proof of convergence; oracle maxima use reference.'))
    ax.semilogx(np.maximum(hg['it'], 1), hg['psnr'], label='GD (passo 1/L); máximo é oráculo')
    ax.semilogx(np.maximum(hc['it'], 1), hc['psnr'], label='GC; máximo é oráculo')
    ax.axhline(psnr_w, color='k', ls='--', label=f'Wiener ({psnr_w:.2f} dB)')
    ax.plot(max(kg, 1), hg['psnr'][kg], 'o', color='C0')
    ax.plot(max(kc, 1), hc['psnr'][kc], 'o', color='C1')
    # Show the full trajectory, including noise amplification.
    ax.set_xlabel('iteração')
    ax.set_ylabel('PSNR (dB)')
    ax.set_title(f'blur {sb_}, σ = {sg_}')
    ax.grid(alpha=0.3)
    print(f"blur {sb_}, σ {sg_}: Wiener {psnr_w:.2f} dB | GD melhor k={kg} -> {hg['psnr'][kg]:.2f} dB | GC melhor k={kc} -> {hc['psnr'][kc]:.2f} dB | GD final -> {hg['psnr'][-1]:.2f} dB")
axs[0].legend()
plt.tight_layout()
plt.savefig(os.path.join(SAIDA, 'fig_parada_antecipada.png'), dpi=130)
plt.close()
json.dump(early_rows, open(os.path.join(SAIDA, 'early_stopping.json'), 'w'), indent=2)
print('\n=== Exp 5: Newton (Hessiana densa) em patches n x n ===')
print(f"{'patch':>6}{'n=pixels':>9}{'t Newton(s)':>13}{'t CG(s)':>10}{'t Fourier(s)':>14}{'|x_N - Wiener|/|Wiener|':>26}")
tempos = []
for P in [8, 16, 24, 32]:
    patch = x_true[:P, :P]
    rng = np.random.default_rng(SEED)
    otf_p = R.otf_gaussiana((P, P), 2.0)
    yp = R.degradar(patch, otf_p, 0.05, rng)
    Sp = R.psd_modelo((P, P), A_psd, alpha_psd)
    prp = R.ProblemaQuadratico(otf_p, Sp, 0.05, yp)
    t0 = time.perf_counter()
    Qd = R.hessiana_densa(prp.q)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    x1 = R.newton_um_passo(Qd, prp.b.ravel(), np.zeros(P * P)).reshape(P, P)
    t_newton = time.perf_counter() - t0
    t0 = time.perf_counter()
    hc = R.cg_linear(prp, np.zeros((P, P)), tol=1e-08)
    t_cg = hc["tempo"]
    t0 = time.perf_counter()
    xf = prp.solucao()
    t_f = time.perf_counter() - t0
    err = np.linalg.norm(x1 - xf) / np.linalg.norm(xf)
    print(f'{P:>4}x{P:<2}{P * P:9d}{t_newton:13.4f}{t_cg:10.4f}{t_f:14.6f}{err:26.2e}')
    tempos.append((P * P, t_build + t_newton, hc["tempo"], t_f))
json.dump(tempos, open(os.path.join(SAIDA, 'newton_times.json'), 'w'), indent=2)
tempos = np.array(tempos)
plt.figure(figsize=(5.5, 4))
plt.loglog(tempos[:, 0], tempos[:, 1], 'o-', label='Newton denso (montagem + solve)')
plt.loglog(tempos[:, 0], tempos[:, 2], 's-', label='GC; máximo é oráculo')
plt.loglog(tempos[:, 0], tempos[:, 3], '^-', label='Fourier (forma fechada)')
plt.xlabel('n = nº de pixels do patch')
plt.ylabel('tempo (s)')
plt.title('Custo: Newton vs GC vs Fourier')
plt.legend()
plt.grid(alpha=0.3, which='both')
plt.tight_layout()
plt.savefig(os.path.join(SAIDA, 'fig_newton_custo.png'), dpi=130)
plt.close()
(o, yy, pr) = montar(2.0, 0.05)
xw = R.wiener(o, S, 0.05, yy)
(fig, ax) = plt.subplots(1, 3, figsize=(11, 3.8))
for (a, im, t) in zip(ax, [x_true, yy, xw], ['original', f'observação ({R.psnr(x_true, yy):.1f} dB)', f'Wiener ({R.psnr(x_true, xw):.1f} dB)']):
    a.imshow(np.clip(im, 0, 1), cmap='gray', vmin=0, vmax=1)
    a.set_title(t)
    a.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(SAIDA, 'fig_wiener_exemplo.png'), dpi=130)
plt.close()
print(f'\nFiguras e tabelas salvas em {SAIDA}')
