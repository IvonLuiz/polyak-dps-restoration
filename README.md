Título: Difusão e flow matching como prior para restauração e controle de sinais: comparação com o filtro de Wiener, de imagens a áudio musical

## Experimento inicial disponível

O ponto de partida está em [notebooks/01_wiener_tiny_imagenet.ipynb](notebooks/01_wiener_tiny_imagenet.ipynb), em português, para o venv Python 3.10 existente. Ele executa em CPU:

- ruído gaussiano aditivo com desvio padrão 15, 25 e 50 na escala de 8 bits;
- Wiener local adaptativo e Wiener espectral com prior estimado no treino;
- escolha da janela em calibração separada da avaliação;
- MSE, PSNR, SSIM, tempo de filtragem, imagens e espectros;
- descida de gradiente para o MAP gaussiano, comparada à solução fechada de Wiener;
- exportação de CSVs, figuras e manifesto com imagens, sementes e versões.

Esta entrega estabelece os baselines clássicos. Difusão, flow matching e áudio são etapas posteriores, descritas no final do notebook.

### Executar

Na raiz do projeto:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_tiny_imagenet.py
python -m jupyterlab notebooks/01_wiener_tiny_imagenet.ipynb
```

Também é possível abrir o notebook no VS Code e escolher `.venv/bin/python` como kernel. Para executar sem interface e salvar uma cópia com as saídas:

```bash
.venv/bin/python scripts/run_notebook.py
```

A cópia executada fica em `outputs/01_wiener_tiny_imagenet_executado.ipynb`. Métricas e figuras ficam em `outputs/wiener_l/` (cinza) ou `outputs/wiener_rgb/` (RGB). Execuções com o mesmo modo substituem seus resultados anteriores; copie a pasta para preservar experimentos citados no trabalho.

### Primeira execução verificada

O notebook foi executado integralmente no venv Python 3.10: nove células de código, sem erros, com quatro figuras. Na configuração padrão em cinza, com 64 imagens de avaliação e três realizações de ruído por imagem:

| Sigma (escala 8 bits) | PSNR ruidosa (dB) | PSNR Wiener local (dB) | PSNR Wiener espectral (dB) |
| --- | --- | --- | --- |
| 15 | 24,60 | 27,14 | 25,99 |
| 25 | 20,18 | 23,87 | 23,12 |
| 50 | 14,16 | 20,19 | 20,27 |

Essas são médias exploratórias, não resultados de uma comparação com IA. Os valores completos, incluindo SSIM e dispersão entre imagens, estão em `outputs/wiener_l/resumo.csv`. A descida de gradiente convergiu em 39 iterações, com erro relativo de aproximadamente `9.5e-8` em relação à solução fechada.

Sete testes numéricos verificam casos de ruído zero, canais RGB independentes, solução gaussiana escalar, gradiente por diferenças finitas, sementes, escala das métricas e parâmetros inválidos:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

### Dados e protocolo

Usamos o **Tiny ImageNet-200**, distribuído pelo [Stanford CS231n](https://cs231n.stanford.edu/tiny-imagenet-200.zip): 200 classes, imagens 64×64, 100 mil de treino, 10 mil de validação e 10 mil de teste. O ZIP tem aproximadamente 248 MB (237 MiB); reserve pelo menos 2 GiB para ZIP e arquivos extraídos. A descrição dos splits está neste [relatório de Stanford](https://cs231n.stanford.edu/reports/2017/pdfs/930.pdf).

O script baixa para `data/`, retoma downloads parciais quando o servidor permite, verifica o CRC ao extrair e confere as contagens. O manifesto `data/tiny-imagenet-200/.download_manifest.json` registra origem e SHA-256 local para rastreabilidade; esse hash não é uma assinatura publicada pela fonte. Uma execução posterior reutiliza o dataset existente.

**Tiny ImageNet não é o ImageNet-1k completo.** No [acesso oficial ao ILSVRC2012](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php), o treino tem cerca de 138 GB e a validação 6,3 GB, com login para obter as imagens. Para esta etapa inicial foi escolhido o Tiny ImageNet.

Por padrão, o notebook usa 200 imagens de treino para o prior espectral, 32 imagens da validação para calibrar a janela e outras 64 para avaliação, com três sementes de ruído. Não há sobreposição entre calibração e avaliação. Os splits estão registrados em `experimento.json`; essa avaliação é uma divisão interna da validação oficial. A amostra é exploratória, não balanceada por classe.

Não fazemos clipping antes da filtragem nem das métricas, mantendo o modelo `X = S + N` gaussiano. Apenas as figuras limitam valores a `[0, 1]`. A potência do ruído é `sigma**2`, com `sigma = sigma_8bit/255`. Média e desvio padrão dos resultados são calculados entre imagens, depois de agregar as sementes de cada imagem.

### Ligação com as disciplinas

As equações do notebook seguem a notação da Aula 06 de PPGEE0035, do Prof. Eduardo Simas: `S` é o sinal desejado, `N` o ruído, `X = S + N` a observação e `S_hat = a + hX` o estimador escalar. A seção 2 relaciona esses símbolos às variáveis Python e deriva as equações de Wiener com as correlações `R_XX`, `R_XS` e os espectros `S_SS`, `S_NN`.

Em PSE, o Wiener espectral é o estimador linear de mínimo erro quadrático para a covariância adotada. Sob prior e ruído gaussianos, a posterior também é gaussiana, e MAP e MMSE coincidem. O Wiener local usa momentos estimados da própria observação e é adaptativo; ele não é o MMSE exato de imagens naturais.

Em Otimização, o notebook minimiza a soma da fidelidade gaussiana aos dados com uma regularização quadrática espectral. A descida de gradiente converge para a solução fechada do Wiener espectral. Isso estabelece uma referência antes de substituir o prior gaussiano por um prior aprendido.

Para a próxima etapa, compare um restaurador condicionado à observação com os mesmos dados e ruídos. Amostrar uma posterior com difusão não é automaticamente calcular MAP ou MMSE. Em música, a extensão proposta é comparar Wiener na STFT com restauração generativa, dividindo os dados por obra/gravação e avaliando reconstrução, espectro e escuta. O controle da geração via D-Flow pode ficar como segunda frente, depois da comparação de restauração.

## Proposta de pesquisa

Foco da pesquisa

O trabalho investiga como modelos generativos de difusão e flow matching se relacionam com a estimação estatística clássica e com a otimização. Começaremos por imagens, porque nelas é fácil observar visualmente o ruído sendo removido passo a passo e comparar os resultados a olho nu. Depois, as mesmas ideias serão transferidas para áudio musical.

O estudo tem duas frentes:

Restauração (problema inverso): remover ruído e preencher partes faltantes usando o modelo generativo como conhecimento prévio sobre como são os sinais reais. O resultado será comparado ao filtro de Wiener (método clássico de Processamento Estatístico de Sinais), analisando quando a abordagem generativa supera o método clássico e quando não supera (Wiener, 1949; Ho et al., 2020; Chung et al., 2023).
Controle da geração (otimização): em vez de retreinar o modelo, otimizar o ruído inicial por descida de gradiente para que a amostra gerada satisfaça uma restrição desejada (por exemplo, um padrão de brilho em imagens ou uma curva de volume em áudio), seguindo a ideia do D-Flow (Ben-Hamu et al., 2024).

Base de dados

Imagens (etapa inicial): Tiny ImageNet para o experimento implementado; CIFAR-10 é outra alternativa pequena. ImageNet completo exige mais armazenamento e processamento; CelebA pode ser considerado com modelo pré-treinado compatível. As degradações (inicialmente ruído gaussiano; depois máscaras) serão aplicadas artificialmente em vários níveis, fornecendo a referência limpa para medir o erro.

Áudio (etapa final): MAESTRO (piano) ou MUSDB18.

Métricas: PSNR/SSIM para imagens; SDR e FAD para áudio.

Justificativa

Modelos de difusão e flow matching são abordagens relevantes para música generativa. Há uma ligação teórica direta com a estimação: com prior gaussiano e ruído gaussiano independente, o estimador MMSE coincide com o Wiener para a covariância adotada. Um denoiser aprendido que minimize MSE pode aproximar a média condicional; um gerador que amostra uma posterior tem outro objetivo. Para sinais reais, modelos aprendidos podem capturar estruturas além do prior gaussiano, mas a vantagem precisa ser medida. Controlar a saída do modelo também introduz um problema de otimização. O trabalho integra as duas disciplinas e prepara a base experimental para a pesquisa de mestrado em música generativa. Começar por imagens pequenas reduz o custo computacional e facilita a interpretação antes de passar ao áudio.

## artigos
Base teórica (difusão e flow matching)

Ho, Jain, Abbeel (2020). Denoising Diffusion Probabilistic Models (o artigo fundamental da difusão).
Song et al. (2021). Score-Based Generative Modeling through Stochastic Differential Equations.
Lipman et al. (2023). Flow Matching for Generative Modeling.
Liu et al. (2023). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.
Vincent (2011). A Connection Between Score Matching and Denoising Autoencoders. Mostra que treinar um removedor de ruído equivale a estimar o score, o elo com a estimação estatística.

Wiener / métodos clássicos e a ligação com difusão

Wiener (1949). Extrapolation, Interpolation, and Smoothing of Stationary Time Series (referência original).
Dabov et al. (2007). Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering (BM3D, que usa filtragem de Wiener em uma de suas etapas; ótimo baseline clássico para imagens).
Wang e Vastola (2023). The Unreasonable Effectiveness of Gaussian Score Approximation for Diffusion Models and its Applications. Trata exatamente do caso gaussiano ≈ Wiener.

Difusão para denoising e problemas inversos (imagens)

Kawar et al. (2022). Denoising Diffusion Restoration Models (DDRM).
Chung et al. (2023). Diffusion Posterior Sampling for General Noisy Inverse Problems (DPS).
Venkatakrishnan et al. (2013). Plug-and-Play Priors for Model Based Reconstruction e Romano, Elad, Milanfar (2017). The Little Engine that Could: Regularization by Denoising (RED). Conectam denoisers à otimização.

Controle por otimização

Ben-Hamu et al. (2024). D-Flow: Differentiating through Flows for Controlled Generation.

Áudio

Richter et al. (2023). Speech Enhancement and Dereverberation with Diffusion-based Generative Models (IEEE/ACM TASLP).
Lemercier et al. (2023). Analysing Diffusion-based Generative Approaches versus Discriminative Approaches for Speech Restoration (ICASSP). Compara difusão com métodos discriminativos, muito parecido com o que você quer fazer.
Moliner, Lehtinen, Välimäki (2023). Solving Audio Inverse Problems with a Diffusion Model (ICASSP).
