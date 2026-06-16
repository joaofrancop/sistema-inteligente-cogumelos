# Avaliação 16/06 — Classificação de Cogumelos (Mushroom UCI)

Sistema inteligente que classifica um cogumelo desconhecido como **venenoso** (`p`) ou **comestível** (`e`) a partir de 22 atributos morfológicos.

## Estrutura

```
sistema-inteligente-cogumelos/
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

Na raiz do projeto (pasta onde está este `README.md`):

```powershell
git clone https://github.com/joaofrancop/sistema-inteligente-cogumelos.git
cd sistema-inteligente-cogumelos
pip install -r requirements.txt
python treinar_modelo.py
python inferencia.py
```

Se você já clonou ou baixou o repositório, basta entrar na pasta do projeto e rodar os três últimos comandos.

## Decisão principal (resumo)

| Tópico | Decisão |
|--------|---------|
| Tarefa | **Classificação supervisionada** (alvo `mushroom_type`) |
| `stalk-root` incompleto | `"?"` → `NaN` + **imputação por moda** no pipeline |
| Melhor estimador | **SVM (LinearSVC)** — 93,30% acurácia (CV 5 folds) |
| Por que não manter `"?"` como categoria? | Acurácia sobe ~2%, mas erros **venenoso→comestível** saltam de **8 para 72** |

Detalhes, justificativas e checklist na apresentação estão em `RELATORIO-AVALIACAO.md`.
