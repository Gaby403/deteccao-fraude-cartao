# Detecção de fraude em cartão de crédito

Notebook que treina, compara e explica modelos para encontrar fraudes em 284.807 transações reais de cartão de crédito.

**Resultado:** o modelo escolhido (XGBoost, limiar 0,3) encontrou **77 das 95 fraudes** do teste, com 32 alarmes falsos em 56.651 transações normais.

📓 [Abrir o notebook](deteccao_fraude.ipynb), com todas as tabelas e curvas salvas.

## O problema

Só 0,17% das transações são fraude. Um modelo que responde "não é fraude" para tudo tem 99,83% de acurácia e não encontra nenhuma. Por isso, a avaliação olha para a classe de fraude:

- **Recall:** das fraudes reais, quantas foram encontradas.
- **Precisão:** das transações marcadas, quantas eram mesmo fraude.
- **F1:** equilíbrio entre as duas.
- **AP:** resumo da curva de precisão e recall, sem depender de limiar.

## Preparação dos dados

- Remoção de 1.081 linhas duplicadas (19 delas fraudes), para a mesma transação não cair no treino e no teste.
- Log do valor com `np.log1p`, porque `Amount` é muito assimétrico.
- Separação de 80% para treino e 20% para teste, com `stratify`.
- `StandardScaler` dentro do `Pipeline`, ajustado só com dados de treino.
- Peso maior para a fraude (`class_weight` ou `scale_pos_weight`). Na comparação, undersampling chegou a 0,91 de recall com precisão de 0,04, e SMOTE empatou com o peso em recall, com mais alarmes falsos.

## Comparação dos modelos

Métricas da classe de fraude por validação cruzada no treino, com limiar 0,5. Foi com elas que o modelo foi escolhido:

| Modelo | Recall | Precisão | F1 | AP |
|---|---|---|---|---|
| Regressão logística | 0,598 | 0,856 | 0,704 | 0,749 |
| Regressão logística (balanced) | 0,907 | 0,056 | 0,106 | 0,741 |
| Random Forest (balanced) | 0,820 | 0,831 | 0,826 | 0,827 |
| **XGBoost (com peso)** | 0,823 | 0,912 | 0,865 | 0,846 |

![Curvas ROC e de precisão e recall](imagens/curvas_modelos.png)

A ROC mostra os modelos quase empatados. A curva de precisão e recall mostra a diferença.

Resultado no teste, aberto só depois das escolhas:

| Modelo | Limiar | Recall | Precisão | F1 | Alarmes falsos | Fraudes perdidas |
|---|---|---|---|---|---|---|
| Regressão logística | 0,5 | 0,589 | 0,848 | 0,696 | 10 | 39 |
| Regressão logística (balanced) | 0,5 | 0,874 | 0,055 | 0,104 | 1.422 | 12 |
| Random Forest (balanced) | 0,5 | 0,758 | 0,847 | 0,800 | 13 | 23 |
| Random Forest (balanced) | 0,3 | 0,800 | 0,760 | 0,779 | 24 | 19 |
| XGBoost (com peso) | 0,5 | 0,789 | 0,949 | 0,862 | 4 | 20 |
| XGBoost ajustado | 0,5 | 0,800 | 0,826 | 0,813 | 16 | 19 |
| **XGBoost ajustado (escolhido)** | **0,3** | **0,811** | **0,706** | **0,755** | **32** | **18** |

O ajuste rendeu pouco: 2 fraudes a mais que o XGBoost sem ajuste, ao custo de 28 alarmes falsos a mais. A escolha foi mantida porque trocar de modelo depois de ver o teste tiraria a validade dele. Se alarme falso custar caro, a versão sem ajuste é a melhor candidata para uma próxima rodada.

## Limiar de decisão

O limiar escolhido foi **0,3**, com base na validação cruzada: em relação a 0,5, o recall passa de 0,836 para 0,841 e a precisão cai de 0,821 para 0,776, um pouco abaixo dos 80% exigidos na busca (feita com limiar 0,5). A prioridade foi não deixar fraude passar, mas o ganho é pequeno, porque o peso na classe já leva quase todas as probabilidades para perto de 0 ou de 1.

## O que o SHAP mostrou

![Efeito das variáveis segundo o SHAP](imagens/shap_resumo.png)

- **V14** é a que mais pesa, seguida de V4, V12 e V10. Valores baixos de V14, V12 e V10 e altos de V4 empurram para fraude.
- Na fraude marcada com mais certeza, V14 foi decisiva. O valor da compra era de apenas 1,00.
- O alarme falso mais forte tem o mesmo padrão de uma fraude, e a fraude perdida com menor probabilidade tem o padrão de uma compra comum.

V1 a V28 passaram por PCA, então não é possível dizer o que cada uma representa.

## O que mudou em relação ao caminho da Expert

O roteiro do desafio (exploração, log, padronização, baseline, comparação, Pipeline, limiar 0,3, GridSearchCV e SHAP) foi seguido. Por cima dele:

- remoção das duplicatas antes de separar treino e teste;
- modelo, hiperparâmetros e limiar escolhidos por validação cruzada, com o teste usado só no fim;
- GridSearchCV escolhendo o maior recall **entre as opções com pelo menos 80% de precisão**, porque o recall sozinho premia quem marca tudo como fraude;
- comparação entre peso na classe, undersampling e SMOTE;
- ajuste de limiar também no Random Forest;
- variáveis de tempo testadas e descartadas, por não trazerem ganho claro;
- intervalo de confiança do resultado e explicação de um acerto, um alarme falso e uma fraude perdida.

## Limitações

- São dois dias de transações, com 95 fraudes no teste. O intervalo de 95% do recall vai de 0,73 a 0,88.
- A separação foi aleatória. Em produção, o certo seria treinar no passado e testar no futuro.

## Como executar

No Google Colab, abra o notebook e use **Ambiente de execução > Executar tudo**. Localmente:

```bash
pip install -r requirements.txt
jupyter notebook deteccao_fraude.ipynb
```

A base é lida direto do [link público](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) e não está no repositório, porque passa do limite de 100 MB do GitHub. Outras versões das bibliotecas podem mudar um pouco os números. Os daqui foram obtidos com Python 3.13, scikit-learn 1.10, XGBoost 3.5 e SHAP 0.54.
