# Analisi e valutazione del bias nell'imaging medico: uno studio su radiografie toraciche tramite Deep Learning ed Explainable AI

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![Domain](https://img.shields.io/badge/Medical%20Imaging-Chest%20X--Ray-0a66c2)
![Focus](https://img.shields.io/badge/AI-Fairness%20%26%20XAI-2e7d32)

Questo repository ospita il codice utilizzato nel progetto di tesi "Analisi e valutazione del bias nell'imaging medico: uno studio su radiografie toraciche tramite Deep Learning ed Explainable AI" per il corso di laurea triennale in Informatica presso l'Università degli Studi di Salerno, a.a 2025/2026.

## Struttura

```text
.
├── EDA/
│   └── eda.ipynb
├── Modelli/
│   ├── train_efficientnet_chexpert.ipynb
│   ├── train_efficientnet_mimic.ipynb
│   ├── train_efficientnet_fused.ipynb
│   ├── test_densenet.py
│   └── explainability.py
└── requirements.txt
```

## Requisiti
```text
pip install -r requirements.txt
```
Gli script prendono in input immagini `.npy` pre-elaborate e i relativi CSV di split (`train_split_*.csv`, `val_split_*.csv`, `test_split_*.csv`). Per il download da S3 nell'EDA servono `S3_ACCESS_POINT_ARN` e `S3_ACCESS_POINT_ARN_IV` in un file `.env`.

# Dataset
Per accedere ai dataset è necessario adempiere ai requisiti esplicitati su ciascun sito.
- Johnson, A., Bulgarelli, L., Pollard, T., Gow, B., Moody, B., Horng, S., Celi, L. A., & Mark, R. (2024). MIMIC-IV (version 3.1). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/kpb9-mt58
- Johnson, A., Lungren, M., Peng, Y., Lu, Z., Mark, R., Berkowitz, S., & Horng, S. (2024). MIMIC-CXR-JPG - chest radiographs with structured labels (version 2.1.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/jsn5-t979
- Stanford AIMI. (2026). CheXpert Plus (Version 1.0) [Dataset]. Redivis. https://doi.org/10.57761/fzna-pm76
