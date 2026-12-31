# Detecção de fraude em cartão de crédito
Projeto Santander - BootCamp Dados com Python e IA

Projeto de classificação para identificar transações fraudulentas, comparando Regressão Logística, Random Forest e XGBoost.

## O problema

Apenas **0,17%** das transações são fraude (99,83% são normais). Um modelo que respondesse "não é fraude" para tudo teria mais de 99% de acurácia sem encontrar nenhuma fraude. Por isso a avaliação foca na classe de fraude:

- **Recall:** quantas das fraudes reais o modelo encontrou.
- **Precisão:** quantas das transações marcadas como fraude eram fraude.
- **F1:** equilíbrio entre precisão e recall.

## Base de dados

A base é lida direto pelo link, sem arquivo no repositório:
https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

- `Time`: momento da transação
- `Amount`: valor
- `V1` a `V28`: variáveis transformadas por PCA para proteger a privacidade
- `Class`: 1 para fraude, 0 para normal

## Preparação dos dados

1. Verificação da proporção de fraudes com `value_counts(normalize=True)`.
2. Criação de `Amount_log` com `np.log1p`.
3. Criação de `Amount_scaled` com `StandardScaler`.
4. Separação em treino (70%) e teste (30%) com `stratify` e `random_state=42`.

Também foram criadas amostras com undersampling e SMOTE, mas elas **não foram usadas** no treino dos modelos.

## Comparação dos modelos

Resultados da classe de fraude no conjunto de teste (148 fraudes em 85.443 transações):

| Modelo | Configuração | Precisão | Recall | F1 |
|---|---|---|---|---|
| Regressão Logística (baseline) | `max_iter=1000` | 0,86 | 0,65 | 0,74 |
| Random Forest | `n_estimators=50`, `max_depth=10`, `class_weight="balanced"` | 0,83 | 0,76 | 0,80 |
| XGBoost | `scale_pos_weight=10` | **0,94** | **0,78** | **0,85** |

O XGBoost teve o melhor resultado nas três métricas.

A regressão logística baseline obteve AUC ROC de 0,928, mas não convergiu dentro do limite de iterações. O notebook traz as curvas ROC e de precisão-recall desse modelo.

## Limiar de decisão

O limiar foi reduzido de 0,5 para 0,3 nas probabilidades da regressão logística baseline:

| Limiar | Precisão | Recall | F1 |
|---|---|---|---|
| 0,5 | 0,86 | 0,65 | 0,74 |
| 0,3 | 0,85 | 0,68 | 0,76 |

O recall subiu com uma pequena perda de precisão.

## Ajuste de hiperparâmetros

O `GridSearchCV` testou `max_depth` (3 e 5) e `n_estimators` (50 e 100) no XGBoost, com 3 folds e escolha pelo recall. A melhor combinação foi `max_depth=5` e `n_estimators=100`.

## Explicação do modelo

Foram gerados o gráfico de importância das variáveis do XGBoost e o gráfico de barras do SHAP, calculado sobre as 100 primeiras transações do teste. Ele mostra o peso médio de cada variável nessa amostra.

As variáveis de maior peso no SHAP foram: 
<img width="875" height="568" alt="download" src="https://github.com/user-attachments/assets/61bcd910-9ee2-4461-bdab-f092a989de06" />


Como `V1` a `V28` vêm de PCA, não é possível associá-las a características reais da transação.

## Limitações e próximos passos

- Ajustar o `StandardScaler` somente no treino e remover as colunas de valor repetidas.
- Avaliar no teste o Pipeline (padronização + regressão logística) e aplicar o limiar nele.
- Avaliar no teste o melhor modelo do `GridSearchCV`.
- Comparar undersampling e oversampling, aplicados somente no treino.
- Explicar transações individuais com o SHAP.
- Gerar as curvas para os três modelos.

## Como executar

1. Abra o notebook no Google Colab.
2. Execute todas as células em ordem.

Bibliotecas: pandas, numpy, scikit-learn, imbalanced-learn, xgboost, shap e matplotlib.
