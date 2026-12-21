# Stima HR (BPM) da segnale PPG — Baseline CNN + LSTM

Pipeline di pre-elaborazione, addestramento e valutazione di una rete neurale **CNN + LSTM** per la stima della frequenza cardiaca (Heart Rate, in BPM) da segnale PPG, con split per soggetto (valutazione su soggetti mai visti).

## Struttura del repository
- `CODICE/ispeziona_dati.py`: ispezione preliminare del dataset.
- `CODICE/preparazione_dati.py`: preparazione delle finestre e split per soggetto.
- `CODICE/train_cnn_lstm.py`: definizione della rete CNN + LSTM, addestramento, validazione, monitoraggio TensorBoard e test finale.

*(I dati grezzi/elaborati, il modello `.keras` e i log di TensorBoard sono esclusi dal repository tramite `.gitignore`.)*

- **Dimensione modello (`cnn_lstm_ppg_bpm`):** 46,017 parametri totali (45,825 trainable, 192 non-trainable; ~179.75 KB in float32)

- **Configurazione training:** max 30 epoche, `batch_size = 64`, `ReduceLROnPlateau` su `val_loss` (best checkpoint all'epoca 19)

## Risultati della baseline (test set — soggetti mai visti)
- **Miglior checkpoint di validazione:** epoca `19` (`val_loss = 8.1196 BPM ; val_rmse: 11.7797 ; lr = 5.0000e-04`)
- **Test MAE:** `6.09 BPM`
- **Test RMSE:** `11.05 BPM`

## Come avviare
Dalla cartella principale del progetto (con l'ambiente virtuale `env_ppg` attivo):

```bash
python CODICE/preparazione_dati.py
python CODICE/train_cnn_lstm.py