# Relatório — Avaliação 16/06 (Sistemas Inteligentes Avançados)

Documento de entrega e análise: o que foi implementado, resultados obtidos, **decisão sobre `stalk-root`**, interpretação e conferência contra a matéria (Prof. Escobar).

**Data de referência dos testes:** execuções locais com `python treinar_modelo.py` e `python inferencia.py`.

---

## 1. Estrutura entregue

```
sistema-inteligente-cogumelos/
├── README.md
├── RELATORIO-AVALIACAO.md          ← este documento
├── requirements.txt
├── mushroom.csv
├── preprocessamento.py
├── treinar_modelo.py
├── inferencia.py
└── modelos/
    └── modelo_mushroom.joblib
```

---

## 2. Problema e tarefa escolhida

### 2.1 Enunciado

Utilizar `mushroom.csv` para determinar se um cogumelo desconhecido é **venenoso** (`poisonous` / `p`) ou **comestível** (`edible` / `e`).

### 2.2 Tarefa: classificação (supervisionada)

| Opção | Aplicável? | Motivo |
|-------|------------|--------|
| **Classificação** | **Sim** | O dataset possui rótulo `mushroom_type` (`p`/`e`); o objetivo é prever a classe de amostras novas. |
| Clusterização | Não | Agruparia amostras sem usar o rótulo; não responde diretamente “venenoso ou comestível?”. |

**Justificativa oral sugerida:**

> “O arquivo já traz a classe (`p` ou `e`). Queremos prever essa classe para cogumelos desconhecidos — isso é aprendizado supervisionado, ou seja, classificação.”

---

## 3. Dataset

| Item | Valor |
|------|-------|
| Amostras | 8.124 |
| Comestíveis (`e`) | 4.208 |
| Venenosos (`p`) | 3.916 |
| Atributos de entrada | 22 (todos categóricos, códigos de 1 letra) |
| Alvo | `mushroom_type` |
| Separador CSV | `;` |

Classes **relativamente balanceadas** (~52% comestível, ~48% venenoso). Não foi necessário oversampling/SMOTE.

---

## 4. Ponto crítico: coluna `stalk-root` incompleta

### 4.1 Diagnóstico

| Métrica | Valor |
|---------|-------|
| Registros com `"?"` | **2.480** |
| Total | 8.124 |
| Percentual ausente | **30,53%** |

Valores conhecidos em `stalk-root`: `b`, `c`, `e`, `r` (+ `"?"` = desconhecido).

Distribuição do alvo quando `stalk-root = "?"`:

| Classe | Quantidade | % |
|--------|------------|---|
| Venenoso (`p`) | 1.760 | **70,97%** |
| Comestível (`e`) | 720 | 29,03% |

**Conclusão:** a ausência em `stalk-root` é **informativa** — não é “faltou ao acaso”; correlaciona fortemente com venenosidade.

Moda global de `stalk-root` (ignorando `"?"`): **`b`**, com distribuição ~50/50 entre comestível e venenoso.

### 4.2 Estratégias avaliadas

Foram comparadas duas abordagens principais, com RF, SVM e Regressão Logística (validação cruzada 5 folds):

| Estratégia | Modelo | Acurácia | Erros **p→e** (grave) | Erros **e→p** (conservador) |
|------------|--------|----------|------------------------|-----------------------------|
| **Imputação por moda (adotada)** | **SVM** | **93,30%** | **8** | 536 |
| Imputação por moda | RF | 92,04% | 256 | 391 |
| Imputação por moda | Logística | 90,07% | 108 | 699 |
| `"?"` como categoria | SVM | 95,05% | **72** | 330 |
| `"?"` como categoria | RF | 93,33% | 256 | 286 |
| Remover coluna `stalk-root` | RF | 93,93% | — | — |

**Erro grave (`p→e`):** venenoso classificado como comestível — risco real de intoxicação.  
**Erro conservador (`e→p`):** comestível classificado como venenoso — falso alarme, mas seguro.

### 4.3 Decisão final: **manter imputação por moda + SVM**

**Não** adotamos `"?"` como categoria apesar da acurácia maior (+1,75 p.p.), porque:

1. Erros graves **p→e** sobem de **8 para 72** (9× pior) com SVM.
2. Neste domínio, **segurança > acurácia bruta**.
3. A imputação continua **tratando explicitamente** o dado incompleto (critério do enunciado).
4. A imputação ocorre **dentro do pipeline**, por fold — sem vazamento entre treino e teste.

**Justificativa oral sugerida:**

> “30,53% de `stalk-root` estão como `'?'`. Testamos manter `'?'` como categoria e imputar com a moda. A categoria subia a acurácia, mas multiplicava erros venenoso→comestível. Preferimos imputação no pipeline com SVM: 93,3% de acurácia e só 8 erros graves na validação cruzada.”

### 4.4 Implementação técnica

1. `"?"` → `NaN` em `preprocessamento.py`
2. `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder` no pipeline
3. Na inferência, `"?"` também vira `NaN` e é imputado pelo valor aprendido no treino

---

## 5. Pipeline de ML (matéria Escobar)

| Etapa | O que foi feito |
|-------|-----------------|
| 1. Normalizar | `OneHotEncoder` em atributos categóricos (não há numéricos → sem `StandardScaler`) |
| 2. Balancear | 100% dos dados + **validação cruzada 5 folds** |
| 3. Parametrizar | RF (`n_estimators=100`), SVM (`LinearSVC`), Regressão Logística |
| 4. Treinar | Melhor modelo treinado com 100% dos dados após seleção |
| 5. Analisar acurácia | `cross_val_score` + `classification_report` + matriz de confusão |

---

## 6. Resultados (execução de referência)

### 6.1 Comparação de estimadores (imputação + CV 5 folds)

| Estimador | Acurácia (CV) |
|-----------|---------------|
| **SVM (LinearSVC)** | **93,30%** ← produção |
| Random Forest | 92,03% |
| Regressão Logística | 90,06% |

### 6.2 Melhor modelo (SVM) — métricas detalhadas

```
               precision    recall  f1-score   support

   e (edible)       1.00      0.87      0.93      4208
p (poisonous)       0.88      1.00      0.93      3916

     accuracy                           0.93      8124
```

Matriz de confusão (linhas = real, colunas = predito):

|  | pred `e` | pred `p` |
|--|----------|----------|
| **real `e`** | 3.672 | 536 |
| **real `p`** | **8** | 3.908 |

- **Recall venenoso = 100%** (dos preditos como venenosos, captura quase todos os reais venenosos)
- **8 venenosos** escaparam como comestíveis — mínimo entre as estratégias testadas com SVM
- **536 comestíveis** marcados como venenosos — trade-off aceito (erro conservador)

### 6.3 Inferência

| Teste | Resultado esperado | Obtido |
|-------|-------------------|--------|
| Cogumelo comestível (exemplo do dataset) | `e` | `e (edible)` ✓ |
| Cogumelo venenoso com `stalk-root: ?` | `p` | `p (poisonous)` ✓ |

---

## 7. Interpretação

### 7.1 Por que ~93% e não ~100%?

- Dataset clássico UCI Mushroom costuma chegar perto de 100% com árvores usando principalmente `odor`.
- Aqui há combinações ambíguas (ex.: `odor=n` em linhas com `stalk-root=?`).
- Imputação de `stalk-root` reduz acurácia global, mas **melhora segurança** frente a manter `"?"` como categoria com SVM.

### 7.2 Atributo mais discriminante

Teste isolado: árvore de decisão só com `odor` → ~**98,5%** acurácia.  
`odor` (cheiro) é o principal preditor; os demais atributos refinam casos difíceis.

---

## 8. Conferência — matéria Escobar

| # | Requisito | Status | Evidência |
|---|-----------|--------|-----------|
| E1 | Comparar mais de um estimador | **OK** | RF, SVM, Regressão Logística |
| E2 | Escolher e salvar o melhor | **OK** | `modelos/modelo_mushroom.joblib` |
| E3 | Mostrar acurácia | **OK** | Saída de `treinar_modelo.py` |
| E4 | Módulo de inferência | **OK** | `inferencia.py` |
| E5 | Pode ser hardcoded | **OK** | Exemplos em dicionário |
| E6 | Foco: modelo + acurácia + inferência | **OK** | Seções 6 e 7 deste relatório |
| E7 | Pipeline sklearn (pré-proc + modelo) | **OK** | `Pipeline` + `ColumnTransformer` |
| E8 | Tratar dado incompleto conscientemente | **OK** | Seção 4 — diagnóstico, comparação, decisão |

---

## 9. Conferência — enunciado da avaliação

| # | Critério | Status | Evidência |
|---|----------|--------|-----------|
| A1 | Usar `mushroom.csv` | **OK** | `preprocessamento.py` |
| A2 | Classificar venenoso vs comestível | **OK** | Alvo `mushroom_type` |
| A3 | Escolha classificação vs clusterização | **OK** | Seção 2 |
| A4 | Tratar `stalk-root` incompleto | **OK** | Seção 4 — 30,53%, imputação documentada |
| A5 | Sistema permite cogumelo desconhecido | **OK** | `predict_mushroom()` em `inferencia.py` |

---

## 10. Como executar

```powershell
git clone https://github.com/joaofrancop/sistema-inteligente-cogumelos.git
cd sistema-inteligente-cogumelos
pip install -r requirements.txt
python treinar_modelo.py
python inferencia.py
```

---

## 11. Frases sugeridas para apresentação

**Abertura:**

> “Implementamos um classificador de cogumelos com 8.124 amostras e 22 atributos morfológicos. A tarefa é classificação supervisionada: prever `p` (venenoso) ou `e` (comestível).”

**Sobre `stalk-root`:**

> “30,53% dos registros têm `stalk-root` desconhecido (`?`). Avaliamos duas estratégias: manter `?` como categoria ou imputar com moda no pipeline. Escolhemos imputação porque reduz erros venenoso→comestível de 72 para 8 com SVM — priorizamos segurança.”

**Resultado:**

> “Comparamos Random Forest, SVM e Regressão Logística. SVM teve 93,30% na validação cruzada e foi salvo para produção. A inferência classifica cogumelos novos, inclusive com `stalk-root` desconhecido.”

---

## 12. Veredicto final

| Aspecto | Avaliação |
|---------|-----------|
| Conformidade com matéria Escobar | **OK (~95%)** |
| Tratamento de `stalk-root` | **OK** — diagnosticado, comparado e justificado |
| Decisão imputação vs categoria | **Correta** — não trocar; 72 erros graves é inaceitável |
| Pronto para entrega/apresentação | **Sim** |

---

## 13. Glossário rápido dos atributos

Todos os valores são códigos de uma letra (dataset UCI Mushroom). Principais:

| Atributo | Significado (resumo) |
|----------|----------------------|
| `cap-shape` | Forma do chapéu |
| `odor` | Cheiro (**muito discriminante**) |
| `bruises` | Manchas/hematomas |
| `gill-color` | Cor das lâminas |
| `stalk-root` | Raiz do pé (**30,53% `"?"`**) |
| `spore-print-color` | Cor da impressão esporal |
| `habitat` | Habitat |
| `population` | Abundância/população |

Códigos completos: documentação UCI Mushroom / cabeçalho do CSV.
