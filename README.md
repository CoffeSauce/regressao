# Desenvolvimento de Modelo Preditivo Baseado em Regressão para Análise de Dados Tabulares (California Housing)

Projeto desenvolvido para a **Unidade III da disciplina de Aprendizado Profundo (2026.2)**, na categoria **Regressão e Dados Tabulares**.

---

## 1. Introdução

A precificação de imóveis é um problema clássico de regressão em dados tabulares que envolve interações complexas e não lineares entre fatores socioeconômicos, estruturais e geográficos. Enquanto modelos lineares tradicionais assumem uma relação puramente aditiva e proporcional entre as variáveis e o preço, redes neurais profundas conseguem aprender representações intermediárias capazes de capturar efeitos combinados — como a valorização não linear associada à renda média de um bairro em conjunto com sua localização geográfica.

Neste trabalho, desenvolveu-se uma aplicação computacional baseada em **Redes Neurais Artificiais (Multilayer Perceptron — MLP)** para estimar o valor mediano das residências (`MedHouseVal`) em diferentes setores censitários (*block groups*) da Califórnia. Além de comparar a abordagem de Aprendizado Profundo com um modelo clássico de **Regressão Linear** (*baseline*), realizou-se um **estudo comparativo controlado entre seis configurações de MLP** para avaliar empiricamente o impacto da capacidade da rede, da regularização, da taxa de aprendizado e da função de ativação sobre o desempenho preditivo.

---

## 2. Desenvolvimento e Técnicas Utilizadas

### 2.1. Conjunto de Dados e Análise Exploratória
Utilizou-se o dataset **California Housing** (Pace & Barry, 1997), obtido via `scikit-learn`, composto por **20.640 registros** e **9 atributos** (8 variáveis preditoras numéricas e 1 variável alvo), sem valores ausentes:

| Variável | Descrição |
| :--- | :--- |
| `MedInc` | Renda mediana dos moradores do setor (em dezenas de milhares de US$) |
| `HouseAge` | Idade mediana das residências no setor (em anos) |
| `AveRooms` | Número médio de cômodos por domicílio |
| `AveBedrms` | Número médio de quartos por domicílio |
| `Population` | População total residente no setor |
| `AveOccup` | Número médio de ocupantes por domicílio |
| `Latitude` | Latitude geográfica do setor |
| `Longitude` | Longitude geográfica do setor |
| **`MedHouseVal`** | **Variável alvo: valor mediano das casas (em centenas de milhares de US$)** |

A análise de correlação de Pearson mostrou que a **renda mediana (`MedInc`, $r \approx 0,69$)** é o atributo linearmente mais associado ao valor dos imóveis, seguida pelo número médio de cômodos (`AveRooms`) e pela localização geográfica (`Latitude` e `Longitude`).

### 2.2. Pré-processamento e Divisão dos Dados
* **Particionamento:** Os dados foram divididos em **80% para treino** (16.512 amostras) e **20% para teste** (4.128 amostras), utilizando semente fixa (`random_state=42`) para reprodutibilidade. Durante o treinamento de cada rede neural, 20% do conjunto de treino foi reservado para validação (`validation_split=0.2`).
* **Padronização (Z-score):** Como as variáveis possuem escalas muito distintas (por exemplo, `Population` na casa dos milhares e `AveBedrms` próximo de 1), aplicou-se o `StandardScaler` ($\mu = 0, \sigma = 1$). O ajuste (`fit`) foi realizado **exclusivamente sobre o conjunto de treino** e posteriormente aplicado ao conjunto de teste (`transform`), evitando vazamento de dados (*data leakage*) e garantindo que todas as configurações fossem avaliadas exatamente sobre os mesmos dados.

### 2.3. Planejamento Experimental e Configurações Avaliadas
Para isolar o efeito de cada escolha arquitetural, definiu-se a **Configuração B (`64-32`)** como arquitetura base, e cada variação subsequente altera **apenas um hiperparâmetro por vez**, reiniciando a semente aleatória (`keras.utils.set_random_seed(42)`) antes de cada treinamento:

| Configuração | Camadas Ocultas | Ativação | Dropout | Taxa de Aprendizado (`lr`) | Parâmetros | Hipótese Avaliada |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A — Pequena** | `[16]` | `relu` | `0.0` | `0.001` | 161 | Uma arquitetura compacta já captura a não linearidade? |
| **B — Base** | `[64, 32]` | `relu` | `0.0` | `0.001` | 2.689 | Configuração de referência equilibrada |
| **C — Profunda** | `[128, 64, 32]` | `relu` | `0.0` | `0.001` | 11.521 | Aumentar profundidade e largura melhora a generalização? |
| **D — Base + Dropout** | `[64, 32]` | `relu` | `0.2` | `0.001` | 2.689 | Desligar 20% dos neurônios no treino reduz o *overfitting*? |
| **E — Base, `lr` alto** | `[64, 32]` | `relu` | `0.0` | `0.01` | 2.689 | Um passo 10× maior acelera a convergência ou instabiliza o treino? |
| **F — Base com `tanh`** | `[64, 32]` | `tanh` | `0.0` | `0.001` | 2.689 | A ativação tangente hiperbólica supera a ReLU neste domínio? |

**Protocolo de Treinamento e Seleção:**
* **Arquitetura Comum:** Camada de entrada com 8 atributos padronizados, camadas ocultas densas conforme a configuração e camada de saída linear com 1 neurônio (saída contínua).
* **Otimização:** Função de perda Erro Quadrático Médio (`MSE`), otimizador `Adam`, `batch_size = 32` e limite de até 100 épocas.
* **Controle de Overfitting e Critério de Escolha:** Utilizou-se `EarlyStopping` monitorando `val_loss` com paciência de 10 épocas e restauração automática dos melhores pesos (`restore_best_weights=True`). A melhor configuração é selecionada estritamente pelo menor **MSE de validação**, mantendo o conjunto de teste intocado para a avaliação final.

---

## 3. Resultados, Análise Crítica e Conclusões

### 3.1. Tabela Comparativa das Configurações (Validação e Teste)
A tabela abaixo consolida o custo computacional (parâmetros, melhor época e tempo de treino), o erro na etapa de ajuste (`MSE treino` e `MSE validação`) e o desempenho final sobre as 4.128 amostras inéditas de teste (**MAE**, **RMSE** e **$R^2$**):

| Modelo | Parâmetros | Melhor Época | Tempo (s) | MSE Treino | MSE Validação | MAE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Regressão Linear (*Baseline*) | 9 | — | — | — | — | 0,533 | 0,746 | 0,576 |
| A — Pequena (`16`) | 161 | — | — | — | — | — | — | — |
| B — Base (`64-32`) | 2.689 | — | — | — | — | — | — | — |
| C — Profunda (`128-64-32`) | 11.521 | — | — | — | — | — | — | — |
| D — Base + Dropout `0.2` | 2.689 | — | — | — | — | — | — | — |
| E — Base, `lr` alto (`0.01`) | 2.689 | — | — | — | — | — | — | — |
| F — Base com `tanh` | 2.689 | — | — | — | — | — | — | — |

### 3.2. Demonstração Prática (Inferência com a Melhor Configuração)
Ao submeter o primeiro setor censitário do conjunto de teste (índice `20046`: `MedInc = 1,68`, `HouseAge = 25`, `AveRooms = 4,19`, `Latitude = 36,06`, `Longitude = -119,01`) ao pipeline completo (`StandardScaler` + configuração vencedora pelo menor `MSE validação`), compara-se a estimativa do modelo com o valor real de **US$ 47.700**.

### 3.3. Análise Crítica
1. **Rigor Metodológico (Separação Validação vs. Teste):** Selecionar a configuração vencedora pelo `MSE validação` evita o vazamento de informação do conjunto de teste na escolha de hiperparâmetros, garantindo uma estimativa imparcial da capacidade de generalização.
2. **Impacto dos Hiperparâmetros (Análise de Ablação):**
   * **Capacidade (A, B, C):** Permite verificar o ponto de equilíbrio entre subajuste (*underfitting* na rede de 16 neurônios) e retornos decrescentes ao quadruplicar os parâmetros na arquitetura `128-64-32`.
   * **Regularização (D):** O uso de *dropout* eleva a perda medida durante o treino (pois neurônios são desligados estocasticamente), mas aproxima as curvas de treino e validação quando há tendência de memorização.
   * **Taxa de Aprendizado (E) e Ativação (F):** Contrastam a estabilidade da convergência entre `lr = 0.001` e `lr = 0.01`, além do comportamento dos gradientes entre `relu` e `tanh`.
3. **Limitação Estrutural do Dataset (Efeito Teto):** No gráfico de valores reais versus preditos, observa-se um corte vertical em `y = 5,0` (US$ 500.000). Isso decorre do truncamento (*capping*) aplicado no censo original aos imóveis acima de US$ 500 mil, restringindo a precisão das previsões na faixa superior de preços.

### 3.4. Conclusões e Trabalhos Futuros
A comparação sistemática entre múltiplas configurações torna o comportamento da MLP transparente e justifica empiricamente a escolha da arquitetura final frente ao *baseline* de Regressão Linear. Como trabalhos futuros, sugere-se a engenharia de atributos espaciais explícitos (distância aos grandes centros econômicos da Califórnia), validação cruzada *k-fold* e busca automatizada de hiperparâmetros (*Random Search* ou otimização bayesiana).

---

## 4. Tecnologias e Arquivos do Repositório
* **Notebook Principal:** `regressao_california_housing_comparacao_configs.ipynb`
* **Linguagem e Bibliotecas:** Python 3, NumPy, Pandas, Matplotlib, Scikit-Learn e TensorFlow / Keras.
* **Dataset:** Pace, R. Kelley, and Ronald Barry. *"Sparse spatial autoregressions."* Statistics & Probability Letters 33.3 (1997): 291-297.
