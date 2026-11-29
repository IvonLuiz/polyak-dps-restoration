Título: Difusão e flow matching como prior para restauração e controle de sinais: comparação com o filtro de Wiener, de imagens a áudio musical

## Experimento inicial disponível

O ponto de partida está em [notebooks/wiener_tiny_imagenet.ipynb](notebooks/wiener_tiny_imagenet.ipynb), em português, para o venv Python 3.10 existente. Ele executa em CPU, agora em **RGB 256×256**, com o mesmo redimensionamento bicúbico do DDRM aplicado antes do ruído:

- ruído gaussiano aditivo com desvio padrão 15, 25 e 50 na escala de 8 bits;
- Wiener local adaptativo e Wiener espectral com prior estimado no treino;
- escolha da janela em calibração separada da avaliação;
- MSE, PSNR, SSIM, tempo de filtragem, imagens e espectros;
- descida de gradiente para o MAP gaussiano, comparada à solução fechada de Wiener;
- exportação de CSVs, figuras e manifesto com imagens, sementes e versões.

Esta entrega estabelece os baselines clássicos e prepara um piloto com DDRM pré-treinado. A avaliação do DDRM depende da GPU; flow matching e áudio ficam para etapas posteriores.

### Executar

Na raiz do projeto:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_tiny_imagenet.py
python -m jupyterlab notebooks/wiener_tiny_imagenet.ipynb
```

Também é possível abrir o notebook no VS Code e escolher `.venv/bin/python` como kernel. Para executar sem interface e salvar uma cópia com as saídas:

```bash
.venv/bin/python scripts/run_notebook.py
```

A cópia executada fica em `outputs/01_wiener_tiny_imagenet_executado.ipynb`. Métricas e figuras ficam em `outputs/wiener_rgb256/` na configuração atual (a pasta inclui modo e resolução). Execuções com o mesmo modo substituem seus resultados anteriores; copie a pasta para preservar experimentos citados no trabalho.

### Primeira execução verificada — histórico em cinza 64×64

O notebook foi executado integralmente no venv Python 3.10: nove células de código, sem erros, com quatro figuras. Na configuração antiga em cinza 64×64, com 64 imagens de avaliação e três realizações de ruído por imagem:

| Sigma (escala 8 bits) | PSNR ruidosa (dB) | PSNR Wiener local (dB) | PSNR Wiener espectral (dB) |
| --- | --- | --- | --- |
| 15 | 24,60 | 27,14 | 25,99 |
| 25 | 20,18 | 23,87 | 23,12 |
| 50 | 14,16 | 20,19 | 20,27 |

Esses números históricos não correspondem à configuração atual RGB 256×256. As novas métricas são geradas em `outputs/wiener_rgb256/resumo.csv`. Essas são médias exploratórias, não resultados de uma comparação com IA. Os valores completos, incluindo SSIM e dispersão entre imagens, estão em `outputs/wiener_l/resumo.csv`. A descida de gradiente convergiu em 39 iterações, com erro relativo de aproximadamente `9.5e-8` em relação à solução fechada.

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

## Piloto de difusão: DDRM

O [notebook DDRM](notebooks/ddrm_denoising_pilot.ipynb) compara Wiener local, Wiener espectral e DDRM na mesma observação. Usamos o [código oficial](https://github.com/bahjat-kawar/ddrm) do [artigo de Kawar et al. (2022)](https://arxiv.org/abs/2201.11793), com o modelo incondicional ImageNet-256 pré-treinado: não há treinamento nesta etapa.

Na nossa notação, $X=AS+N$. Para remoção de ruído, $A=I$: todos os valores singulares são 1, e podemos escolher as bases da SVD como identidades. O espaço espectral da SVD do DDRM não é necessariamente o espaço de Fourier do Wiener. O DDRM usa um prior aprendido para produzir uma amostra de uma posterior aproximada; isso não equivale a resolver o MAP gaussiano nem garante o menor MSE.

**Protocolo piloto:** o checkpoint espera RGB 256×256. O notebook amplia a imagem limpa do Tiny ImageNet com interpolação bicúbica **antes** de adicionar ruído, recalcula o prior e calibra Wiener nessa mesma resolução. Isso não recupera detalhes reais de uma imagem nativa 256×256. Os resultados ficam separados em `outputs/ddrm_rgb256_pilot/` e não devem ser comparados diretamente com a tabela anterior em cinza 64×64. Uma avaliação definitiva precisa de imagens nativas compatíveis e verificação de sobreposição com o treino do modelo.

Para reproduzir a instalação no venv Python 3.10:

```bash
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-diffusion.txt
python scripts/setup_ddrm.py --download-model
python -m jupyterlab notebooks/ddrm_denoising_pilot.ipynb
```

O script fixa a revisão do código oficial, aplica uma alteração de portabilidade de dispositivo e baixa o checkpoint de aproximadamente 2,21 GB, com retomada de download e manifesto SHA-256 local. Veja [a procedência do código](third_party/README.md). O notebook depende do manifesto `outputs/wiener_rgb256/experimento.json`, criado pelo experimento Wiener na configuração atual. Ambos os notebooks usam a mesma função de carregamento e redimensionamento.

O código e o checkpoint já estão preparados nesta máquina. A instalação CUDA do PyTorch não substitui o driver NVIDIA do sistema: a execução da rede requer que `nvidia-smi` funcione e que `torch.cuda.is_available()` retorne `True`. O notebook interrompe com uma mensagem clara se a GPU estiver indisponível.

Começamos com uma imagem, $\sigma_N=25/255$ e 20 avaliações da rede. A conversão de imagens para a escala do modelo, $2X-1$, também duplica o desvio padrão do ruído. As métricas usam valores sem clipping; o clipping é apenas visual. Os testes pequenos em CPU verificam o adaptador, normalização, operador identidade e reprodutibilidade, mas não medem a qualidade do modelo pré-treinado.

## Comparação Wiener × DDRM × DPS

O [notebook comparativo](notebooks/diffusion_comparison_rgb256.ipynb) acrescenta **Diffusion Posterior Sampling (DPS)**, mantendo a mesma imagem RGB 256×256, realização de ruído e checkpoint usado pelo DDRM. Abra com:

```bash
.venv/bin/python -m jupyterlab notebooks/diffusion_comparison_rgb256.ipynb
```

O arquivo [dps_baseline.py](dps_baseline.py) implementa o caso $A=I$ com propostas DDPM, variância aprendida e correção pelo gradiente da norma $\|X_m-\widetilde S_t(Z_t)\|_2$, atravessando a previsão da rede. É uma implementação própria baseada no [artigo DPS](https://arxiv.org/abs/2209.14687) e no [código oficial](https://github.com/DPS2022/diffusion-posterior-sampling), não uma chamada direta ao pacote dos autores. Não há treinamento.

Parâmetros iniciais: `DPS_STEPS=1000`, `DPS_SCALE=1.0`, `DPS_CLIP_DENOISED=True`. O número de passos segue a configuração DDPM oficial; a escala 1 é exploratória e precisa ser calibrada fora da avaliação. Para ruído positivo, a regra oficial usada não divide o gradiente explicitamente por `sigma`; é preciso calibrar a escala para cada nível de ruído. O clipping afeta a previsão limpa intermediária, não a observação nem um pós-processamento das métricas. Reduzir para 100 passos é um experimento com saltos de passos, não a configuração original.

O novo notebook usa **FP32 para ambos os modelos generativos**, registra MSE/PSNR/SSIM, tempo, memória GPU, avaliações e retropropagações, e salva em `outputs/diffusion_comparison_rgb256/`. Os tempos são de uma execução, sem aquecimento, e excluem carregamento e ajuste do prior. O notebook DDRM anterior permanece disponível. A inferência completa de ambos continua pendente nesta máquina enquanto CUDA estiver indisponível.

Os testes verificam o gradiente por diferenças finitas, as marginais da difusão após saltos de passos, variância aprendida, escala da imagem/ruído, reprodutibilidade e ausência de atualização dos pesos. Incluem retropropagação em uma U-Net pequena usando a arquitetura do checkpoint; não constituem avaliação de qualidade do modelo pré-treinado. A atenção utiliza temporariamente checkpointing PyTorch compatível com pesos congelados e `autograd.grad`, restaurando a implementação anterior ao final.

## Experimento A — otimização quadrática e revisão do código externo

O [notebook de análise](notebooks/optimization_experiment_a.ipynb) integra e revisa os dois códigos fornecidos pelo usuário. A biblioteca está em [optimization_quadratic.py](optimization_quadratic.py), e os cinco experimentos são executados por:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/run_experiment_a.py --size 256 --demo-index 10 --seed 0
```

As saídas ficam em `outputs/experiment_a_l256_seed0_image10/`. A análise usa cinza 256×256, borramento periódico, ruído gaussiano e prior radial ajustado nas imagens de treino dos splits existentes. É um experimento separado do benchmark RGB de denoising; não compare diretamente seus PSNRs. O script também aceita `--size 128` para uma execução menor. Mudar imagem ou semente cria outra pasta.

O objetivo é validar métodos de otimização contra a solução conhecida de Wiener, não melhorar a fórmula fechada. Foram corrigidos: PSNR com clipping, limite teórico do GD com passo 1/L, eixo de comparação dos limites, contabilização dos diagnósticos, custo de montagem da Hessiana densa e tratamento de gradiente inicialmente nulo. Os máximos de PSNR da parada antecipada são explicitamente **oráculos**, e o último iterado não é declarado convergido sem evidência.

O notebook discute as limitações adicionais: média empírica, FR/PR+ com Armijo sem garantias Wolfe, pré-condicionador exato equivalente à inversa já conhecida, Newton estruturado em Fourier e ausência de transferência automática para difusão. Os resultados numéricos da outra IA não são tratados como reproduzidos: usamos outro dataset e convenção de métricas. Os testes conferem gradientes por diferenças finitas, Hessiana densa e convergência dos solvers em problemas pequenos independentes.

Direção adotada: A como validação; B2 como primeira integração com as saídas de difusão; B3 como variante experimental, contando todas as avaliações extras da rede. DDS fica como referência para CG dentro da difusão. B2 foi executado; B3 está implementado e testado numericamente, mas a execução completa depende de CUDA.

## TODO — próximos experimentos

- [x] **Integrar e revisar o Experimento A:** cinco experimentos, notebook explicativo e verificações numéricas.
- [ ] **Validar parada antecipada fora da avaliação:** selecionar iterações na calibração ou usar discrepância, com várias imagens e sementes; não selecionar pelo PSNR da imagem de teste.
- [x] **B2 — correções de consistência:** penalidade e bola de discrepância implementadas para operadores periódicos, com KKT, bisseção, testes e aplicação às saídas DDRM/DPS existentes.
- [x] **B3 — Armijo experimental no DPS:** busca local no mesmo timestep implementada, com contabilização de todas as avaliações extras da rede e testes em U-Net pequena. A execução completa do checkpoint permanece dependente de CUDA.

## Experimento B — consistência e Armijo no DPS

O [notebook do Experimento B](notebooks/optimization_experiment_b.ipynb) contém a formulação KKT, executa B2 e prepara B3. Os solvers de penalidade e projeção ficam em [optimization_consistency.py](optimization_consistency.py). A busca de Armijo do DPS fica em [optimization_line_search.py](optimization_line_search.py), e o cálculo do resíduo de difusão fica em [dps_baseline.py](dps_baseline.py). Para reproduzir B2 usando as restaurações já salvas:

```bash
.venv/bin/python scripts/run_experiment_b.py
```

Os resultados ficam em `outputs/experiment_b_identity/`. Com $A=I$, a igualdade exata é a própria observação ruidosa. A projeção na bola resolve o multiplicador por bisseção, registra os resíduos KKT e coincide numericamente com a penalidade no multiplicador correspondente. Usamos $\tau=c\,m\sigma_N^2$ como escala de discrepância; isso é uma expectativa estatística, não o ruído exato de cada realização.

Na imagem piloto, DDRM já tinha discrepância normalizada `0,99994`; por isso a bola com `c=1` não o alterou. Forçar maior fidelidade reduziu PSNR e SSIM. DPS começou em `1,1563`; uma penalidade efetiva `0,1` elevou o PSNR de `27,49` para `28,03` dB nessa imagem, mas esse peso ainda não foi calibrado e não deve ser apresentado como resultado geral.

B3 compara a escala fixa do DPS com uma busca de Armijo sobre o resíduo local no mesmo timestep:

```bash
.venv/bin/python scripts/run_dps_armijo.py --steps 100
```

Cada tentativa de backtracking realiza outra avaliação da rede. O passo aceito reduz a função proxy em $Z_t-a g_t$; não há garantia de redução após a transição estocástica, melhoria da imagem final ou preservação da posterior. O script registra chamadas, taxa de aceitação, escala, tempo, memória e métricas. Ele exige CUDA e não foi executado nesta sessão porque o driver NVIDIA está indisponível.

### Outros próximos experimentos

- [ ] **Combinar Wiener local e espectral em sequência:** comparar espectral → local e local → espectral com os filtros isolados. Calibrar a segunda etapa considerando que a primeira altera o sinal e a potência/correlação do ruído; não reutilizar automaticamente a variância original. Verificar perda de detalhes, PSNR, SSIM e tempo.
- [ ] **Combinar as estimativas em paralelo:** aplicar os dois filtros à mesma observação e testar `S_hat = alpha * S_hat_local + (1 - alpha) * S_hat_espectral`, com `0 <= alpha <= 1`. Escolher `alpha` na calibração e medir o resultado nas imagens reservadas para avaliação.
- [x] **Preparar o piloto DDRM:** adaptador do código oficial, checkpoint, notebook de comparação e testes numéricos.
- [x] **Adicionar DPS ao piloto:** mesmo checkpoint e observação, teoria, implementação para identidade, testes de gradiente e comparação de custo.
- [ ] **Calibrar e avaliar DPS em GPU:** selecionar escala de correção na calibração por nível de ruído, comparar 100/1.000 passos e medir qualidade versus tempo em várias imagens e sementes. Não escolher parâmetros pela imagem de avaliação.
- [ ] **Validar DDRM na GPU e avaliar em lotes:** executar o piloto; depois comparar com Wiener nos níveis 15, 25 e 50, usando as mesmas observações. Registrar métricas, dispersão, tempo, hardware e avaliações da rede. Calibrar hiperparâmetros fora da avaliação e comparar múltiplas sementes de amostragem sem selecionar pela referência limpa. Se usar a média de amostras, reportá-la separadamente com seu custo.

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
