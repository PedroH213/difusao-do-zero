# Difusão do Zero

Um modelo de difusão 2D implementado em NumPy. Uma rede MLP aprende a prever o ruído de pontos de uma espiral e gera novos pontos por denoising iterativo. O painel usa HTML, CSS e JavaScript puro.

## Demonstração

[Abrir o painel no GitHub Pages](https://pedroh213.github.io/difusao-do-zero/)

O painel permite escolher o calendário, a semente e a época, reproduzir os 100 passos reversos e explorar a adição de ruído. O gráfico mostra o erro de treino por época e a tabela visual compara as distâncias finais de Chamfer.

## Executar localmente

Requer Python 3.10 ou superior e NumPy.

```sh
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m http.server 8000 --directory web
```

Abra http://localhost:8000. Os dados do painel já estão incluídos. Para refazer o experimento completo, execute os comandos abaixo na raiz do projeto.

```sh
python -m spiral_diffusion.visualize_noise
python -m spiral_diffusion.train --epochs 1500 --seeds 0 1 2 --schedules linear cosine
```

O treino grava JSON e pesos NPZ em `web/data`. Os pesos ficam fora do controle de versão. Para uma execução curta de teste, use `--epochs 2 --seeds 0 --schedules linear --output trial-test`. Em máquinas com BLAS multithread, definir `OPENBLAS_NUM_THREADS=1` e `OMP_NUM_THREADS=1` antes do treino pode acelerar matrizes pequenas.

## Organização

- `spiral_diffusion/data.py` gera 5.000 pontos de uma espiral de uma volta e meia, com pequena dispersão e normalização global para [-1, 1].
- `network.py` contém a MLP, a representação temporal senoidal, a retropropagação e Adam.
- `diffusion.py` implementa os calendários, a corrupção, a geração e Chamfer.
- `train.py` treina e exporta amostras por época.
- `visualize_noise.py` exporta os passos diretos com o mesmo ruído para comparação.
- `web/` contém o painel e os dados exportados.
- `tests/` verifica gradientes por diferenças finitas, regressão simples e difusão.

## Matemática

### Processo direto

Para cada passo t, beta controla a variância do ruído acrescentado. No calendário linear, beta vai de 0,0001 a 0,1 em 100 passos. Definimos alpha_t = 1 − beta_t e alpha_bar_t = produto de alpha até t. O calendário cosseno usa uma curva de cosseno ao quadrado, com deslocamento 0,008, para definir o produto acumulado desejado. Os betas são obtidos pela razão entre valores consecutivos e limitados a [0,0001, 0,999].

```text
x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) epsilon
epsilon ~ Normal(0, I)
```

O primeiro fator reduz o sinal original e o segundo aumenta a contribuição do ruído. Como a distribuição resultante é gaussiana, podemos amostrar diretamente qualquer passo.

### Rede e treino

A entrada concatena as duas coordenadas com 16 valores senoidais e cossenoidais do passo. Três camadas densas de 128 unidades usam ReLU, seguida de uma saída linear de duas coordenadas de ruído. A perda é a média de `(epsilon_previsto − epsilon)^2` sobre todas as coordenadas do lote. Sua derivada em relação à previsão é `2 (epsilon_previsto − epsilon) / número_de_valores`.

Na camada `z = x W + b`, a regra da cadeia dá `dW = xᵀ dz`, `db = soma(dz)` e `dx = dz Wᵀ`. A derivada da ReLU é 1 para entradas positivas e 0 para as demais. Adam mantém médias móveis do gradiente e de seu quadrado, corrige o viés inicial e divide a atualização pela raiz da segunda média, com estabilizador 1e-8. Usamos taxas 0,9 e 0,999 e taxa de aprendizado 0,001.

O teste numérico compara cada derivada analítica de uma rede pequena com `(L(w+h) − L(w−h)) / (2h)`, com h = 1e-6.

### Processo reverso

```text
x_(t-1) = (x_t - beta_t / sqrt(1 - alpha_bar_t) epsilon_previsto) / sqrt(alpha_t)
          + sqrt(beta_t) z
```

Começamos com pontos normais e percorremos o calendário em ordem inversa. O termo z é ruído normal novo em cada passo, exceto no último, quando vale zero.

### Métrica

Chamfer é a média das distâncias euclidianas de cada ponto ao vizinho mais próximo no outro conjunto, calculada nas duas direções. Menor é melhor. O experimento compara 500 pontos gerados com os 5.000 reais, mantendo dados, arquitetura, otimizador, lotes e número de épocas iguais. As sementes 0, 1 e 2 controlam a inicialização e a amostragem do treino.

## Resultados

| Calendário | Semente 0 | Semente 1 | Semente 2 | Média |
| --- | ---: | ---: | ---: | ---: |
| Linear | 0,01542 | 0,01548 | 0,01631 | 0,01574 |
| Cosseno | 0,01038 | 0,01051 | 0,00994 | 0,01028 |

Após 1.500 épocas, o cosseno apresentou menor Chamfer nas três sementes. Os valores completos estão em `web/data/results.json`.

## Limitações

A métrica depende do número de pontos e pode favorecer distribuições com cobertura desigual. A espiral tem dispersão artificial e é bidimensional. O calendário linear termina com algum sinal residual, enquanto a geração começa de uma normal padrão. O painel exibe 250 dos 500 pontos usados na avaliação. Três sementes oferecem uma comparação exploratória, sem estabelecer significância estatística.

## Publicação

O fluxo em `.github/workflows/pages.yml` publica a pasta `web` no GitHub Pages ao atualizar seus arquivos na branch `main`. Em Settings → Pages, selecione GitHub Actions como origem.
