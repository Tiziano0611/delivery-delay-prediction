# Previsione dei ritardi di consegna (machine learning per la logistica e-commerce)

![Python](https://img.shields.io/badge/Python-pandas%20%7C%20scikit--learn-blue) ![ML](https://img.shields.io/badge/ML-classificazione-orange) ![Dati](https://img.shields.io/badge/dati-reali%20(Olist)-green)

Modello che stima, **nel momento in cui un ordine viene approvato**, la probabilità che arrivi al cliente
dopo la data promessa. Dati reali di ~96.000 ordini di un marketplace e-commerce (Olist, Brasile, 2017-2018).

Il progetto nasce dai miei 10 anni in logistica: le variabili più utili del modello sono quelle costruite
ragionando come in un corriere (quanto è "stretta" la promessa rispetto ai tempi tipici della tratta,
come lavora il venditore, quanto è lunga la tratta).

➡️ **[Apri il notebook con tutti i risultati](notebooks/previsione_ritardi.ipynb)**

---

## Il problema di business

Un ordine in ritardo di oltre una settimana riceve una recensione negativa nell'80% dei casi
(vedi il mio progetto *olist-ecommerce-sql-analysis*). Sapere **prima** quali ordini sono a rischio permette di:

- avvisare il cliente in modo proattivo;
- spostare l'ordine su un servizio di consegna più veloce;
- sollecitare il venditore a spedire subito.

## Approccio

1. **Dataset a livello di ordine** ([`src/features.py`](src/features.py)): unione di 7 tabelle, distanza
   venditore-cliente calcolata dalle coordinate dei CAP (formula di Haversine).
2. **Nessun data leakage:** solo informazioni note all'approvazione dell'ordine. Le variabili "storiche"
   (ritardi passati del venditore, tempi tipici della tratta, stato della rete) sono calcolate con
   `merge_asof` e finestre mobili, usando **solo il passato** di ogni ordine.
3. **Validazione nel tempo:** addestramento su gen 2017 - mar 2018, test su apr - ago 2018.
   Uno split casuale, che mescola passato e futuro, dà un risultato leggermente più ottimista.
4. **Tre modelli a confronto:** una regola semplice (tasso storico di ritardo per stato), regressione
   logistica e gradient boosting.
5. **Metriche adatte a classi sbilanciate** (solo ~4% di ritardi nel test): ROC-AUC, PR-AUC e
   % di ritardi intercettati nel 10% di ordini più a rischio.

## Risultati

| Modello | ROC-AUC | PR-AUC | Ritardi intercettati nel top 10% |
|---|---|---|---|
| Regola semplice (stato del cliente) | 0,56 | 0,056 | 13% |
| **Regressione logistica** | **0,69** | **0,091** | **24%** |
| Gradient boosting | 0,69 | 0,086 | 24% |

Segnalando ogni giorno il **10% degli ordini più rischiosi**, il modello intercetta circa il **24% dei ritardi**,
2,4 volte più di una scelta casuale e quasi il doppio della regola per stato.

![Curva di cattura](images/03_curva_cattura.png)

**La variabile più importante** è il margine tra i giorni promessi al cliente e il tempo tipico della tratta:
una promessa "stretta" è il primo segnale di rischio.

![Importanza variabili](images/04_importanza_variabili.png)

**Il ritardo cambia molto nel tempo** (dall'1% al 19% al mese): eventi esterni come picchi di domanda
o scioperi pesano molto e non sono prevedibili dai dati dell'ordine. Per questo la validazione è temporale.

![Ritardi per mese](images/01_ritardi_per_mese.png)

## Scelte e conclusioni

- **Scelgo la regressione logistica:** prestazioni uguali al gradient boosting, più stabile quando i dati cambiano
  e più facile da spiegare a chi la userà.
- **Onestà sui limiti:** una ROC-AUC di ~0,7 è realistica per questo problema. Molti ritardi dipendono
  da eventi successivi all'ordine (meteo, scioperi, problemi del corriere) che nessun dato dell'ordine contiene.
- **Calibrazione:** nel test i ritardi sono la metà che nel train, quindi le probabilità sono sovrastimate.
  Per l'uso previsto (classifica giornaliera degli ordini più a rischio) conta l'ordine, non il valore assoluto.
- **Prossimi passi:** dati sul corriere, meteo e festività; riaddestramento mensile; test A/B per misurare
  se l'avviso proattivo migliora davvero le recensioni.

## Struttura del progetto

```
├── notebooks/previsione_ritardi.ipynb  # analisi completa, modelli e conclusioni
├── src/features.py                     # costruzione del dataset e delle variabili (senza leakage)
├── src/plot_style.py                   # stile comune dei grafici
├── scripts/download_data.py            # scarica il dataset pubblico
└── images/                             # grafici usati in questo README
```

## Come riprodurre

```bash
git clone https://github.com/Tiziano0611/delivery-delay-prediction.git
cd delivery-delay-prediction
pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook notebooks/previsione_ritardi.ipynb
```

## Dati

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(Kaggle, licenza CC BY-NC-SA 4.0). Ordini consegnati da gennaio 2017 ad agosto 2018: 96.203 ordini, 6,8% in ritardo.

---

<details>
<summary>🇬🇧 English summary</summary>

Binary classifier that predicts, at order approval time, whether an e-commerce order will be delivered after
the promised date (Olist dataset, ~96k orders). Focus on leakage-free feature engineering (time-aware seller
history, route transit time and "promise slack" built with `merge_asof`), time-based validation and
business-oriented evaluation. Logistic regression reaches ROC-AUC 0.69 on a later test period and captures
24% of late orders in the top 10% riskiest orders (2.4x lift over random, ~2x a simple rule-based baseline).
</details>
