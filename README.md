# spatial-entity-extraction-methods-from-arabic-texts-in-the-context-of-epidemiological-surveillance
This repository provides the implementation of the spatial entity extraction strategy for Arabic texts in the context of epidemiological surveillance, as presented in the following paper: 

**Entity Extraction Methods from Arabic Texts in the Context of Epidemiological Surveillance: A Comparative Study**
## 📄 Abstract
<p align="justify">
The location of events plays a key role in epidemiological surveillance, as it allows epidemic outbreaks to be identified and their spread to be tracked. Several event-based surveillance systems rely on English translation before extracting spatial entities using pretrained models adapted to English. However, the step of translating Arabic texts prior to extraction can influence the quality of spatial entity recognition. This study compares two strategies for extracting spatial entities from
Arabic texts related to epidemiological surveillance evaluated in terms of precision, recall, and F-measure. The first approach relies on machine translation using DeepL, Microsoft Azure, and Reverso, followed by the extraction of entities using the spaCy (small, medium, and large) and GLiNER models. The second strategy consists of directly extracting entities from Arabic texts by fine-tuning the AraBERT, AraELECTRA, ARBERT, and MARBERT models. The results indicate that the second approach offers superior performance, particularly with the AraBERT and AraELECTRA models, demonstrating the effectiveness of direct extraction on Arabic data compared to the translation-based strategy.
</p>

## 🧩 Project Structure
```
├── Images/                      # Pipeline figures
├── scripts/
│   ├── translation_strategy/    # Translation-based approach
│   │   ├── common.py       
│   │   ├── spacy_extraction.py  # spaCy (small, medium, large)
│   │   ├── gliner_extraction.py # GLiNER
│   │   └── metrics.py           # Precision, recall, F-measure
│   └── direct_strategy/         # Direct extraction from Arabic texts
│       ├── data_loader.py       # Data loading
│       ├── train.py             # Fine-tuning of Arabic models
│       ├── config.py            # Configuration
│       └── metrics.py           # Precision, recall, F-measure
├── LICENSE
├── README.md
└── requirements.txt             # Dependencies
```
## 🔬 Methods

### 1. Translation-based approach

![Translation-based approach](Images/Pipline_translation.PNG)

### 2. English extraction strategy

![Pipeline English Extraction Strategy](Images/Pipeline_English_Extraction_Strategy.png)

### 3. Arabic extraction strategy

![Pipeline Arabic Extraction Strategy](Images/Pipeline_Arabic_Extraction_Strategy.png)
## ⚙️ How to Run

1. Clone the Repository
```
git clone https://github.com/elhoubri/spatial-entity-extraction-methods-from-arabic-texts-in-the-context-of-epidemiological-surveillance.git
```

## 📊 Results

We evaluated both strategies for extracting spatial entities from Arabic texts in the context of epidemiological surveillance using:

* **Data:** Arabic texts related to epidemiological surveillance
* **Translation-based approach:** DeepL, Microsoft Azure and Reverso, followed by `spaCy` (small, medium and large) and `GLiNER`
* **Direct extraction approach:** fine-tuned `AraBERT`, `AraELECTRA`, `ARBERT` and `MARBERT`
* **Metrics:** precision, recall and F-measure

The results show that direct extraction from Arabic texts outperforms the translation-based strategy, particularly with `AraBERT` and `AraELECTRA`.
## 📁 Citation

If you use this code, please cite the original paper:

***Spatial Entity Extraction Methods from Arabic Texts in the Context of Epidemiological Surveillance: A Comparative Study***

DOI:https://doi.org/10.26615/978-954-452-112-7_025

Dataset:

PADI-Location-AR-EN

DOI: https://doi.org/10.18167/DVN1/ZA1YUO

## 📬 Contact

If you have any questions, encounter issues with the code, or would like to know more about our work, please contact the corresponding author:

📧 Personal email (permanent): fatimaezzahraelhoubri@gmail.com

📧 Professional email: elhoubri.fatimaezzahra@usms.ac.ma
