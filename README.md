# Avaliação 16/06 — Classificação de Cogumelos (Mushroom UCI)

Sistema inteligente que classifica um cogumelo desconhecido como **venenoso** (`p`) ou **comestível** (`e`) a partir de 22 atributos morfológicos.

## Estrutura

```
Avaliacao-16-06/
├── README.md
├── RELATORIO-AVALIACAO.md     ← documentação completa para entrega/apresentação
├── requirements.txt
├── mushroom.csv
├── preprocessamento.py
├── treinar_modelo.py
├── inferencia.py
└── modelos/
    └── modelo_mushroom.joblib   ← gerado ao treinar
```

## Como executar

```powershell
cd "C:\Users\joao_\OneDrive\Documents\Faculdade\Sistemas inteligentes avancados\Avaliacao-16-06"
pip install -r requirements.txt
python treinar_modelo.py
python inferencia.py
```

## Decisão principal (resumo)

| Tópico | Decisão |
|--------|---------|
| Tarefa | **Classificação supervisionada** (alvo `mushroom_type`) |
| `stalk-root` incompleto | `"?"` → `NaN` + **imputação por moda** no pipeline |
| Melhor estimador | **SVM (LinearSVC)** — 93,30% acurácia (CV 5 folds) |
| Por que não manter `"?"` como categoria? | Acurácia sobe ~2%, mas erros **venenoso→comestível** saltam de **8 para 72** |

Detalhes, justificativas e checklist na apresentação estão em `RELATORIO-AVALIACAO.md`.
