from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from datetime import datetime


def carica_dataset_per_soggetto(elaborati_dir: Path):
    """Carica tutti i file soggetto_*.npz e restituisce una lista di dizionari per soggetto."""
    file_paths = sorted(elaborati_dir.glob("soggetto_*.npz"))
    if not file_paths:
        raise FileNotFoundError(f"Nessun file soggetto_*.npz trovato in {elaborati_dir}")

    soggetti = []
    for path in file_paths:
        soggetto_id = path.stem.removeprefix("soggetto_")
        dati = np.load(path)
        X = np.asarray(dati["X"], dtype=np.float32)
        y = np.asarray(dati["y"], dtype=np.float32)

        # Assicura forma (n_finestre, 200, 1) per i layer Conv1D / LSTM
        if X.ndim == 2:
            X = X[..., np.newaxis]

        soggetti.append({
            "id": soggetto_id,
            "file": path.name,
            "X": X,
            "y": y,
        })

    return soggetti


def split_per_soggetto(soggetti, train_ratio=0.70, val_ratio=0.15, seed=42):
    """Divide gli interi soggetti in train, val e test senza sovrapposizioni di ID."""
    rng = np.random.default_rng(seed)
    indici = np.arange(len(soggetti))
    rng.shuffle(indici)

    n_tot = len(soggetti)
    n_train = max(1, int(round(n_tot * train_ratio)))
    n_val = max(1, int(round(n_tot * val_ratio)))

    # Evita che train + val consumino tutti i soggetti lasciando 0 test
    if n_train + n_val >= n_tot:
        n_val = max(1, n_tot - n_train - 1)

    idx_train = indici[:n_train]
    idx_val = indici[n_train : n_train + n_val]
    idx_test = indici[n_train + n_val :]

    def assembla(idxs):
        xs = [soggetti[i]["X"] for i in idxs]
        ys = [soggetti[i]["y"] for i in idxs]
        ids = [soggetti[i]["id"] for i in idxs]
        X_out = np.concatenate(xs, axis=0) if xs else np.empty((0, 200, 1), dtype=np.float32)
        y_out = np.concatenate(ys, axis=0) if ys else np.empty((0,), dtype=np.float32)
        return X_out, y_out, ids

    X_train, y_train, ids_train = assembla(idx_train)
    X_val, y_val, ids_val = assembla(idx_val)
    X_test, y_test, ids_test = assembla(idx_test)

    return {
        "train": (X_train, y_train, ids_train),
        "val": (X_val, y_val, ids_val),
        "test": (X_test, y_test, ids_test),
    }


def stampa_riepilogo_split(splits):
    """Mostra soggetti assegnati e numero di finestre per ciascun sottoinsieme."""
    for nome, (X_s, y_s, ids_s) in splits.items():
        bpm_info = (
            f"BPM medio: {np.mean(y_s):.1f} (min {np.min(y_s):.1f}, max {np.max(y_s):.1f})"
            if len(y_s) > 0
            else "nessun campione"
        )
        print(
            f"[{nome.upper():5s}] soggetti ({len(ids_s)}): {ids_s} | "
            f"finestre: {X_s.shape[0]} | shape X: {X_s.shape} | {bpm_info}"
        )


def costruisci_cnn_lstm(input_shape=(200, 1)):
    """Crea una rete CNN 1D + LSTM compatta per stimare il BPM (regressione)."""
    inputs = layers.Input(shape=input_shape)

    # Blocco 1: pattern locali fini sulla finestra PPG (200 -> 100 passi)
    x = layers.Conv1D(filters=32, kernel_size=5, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    # Blocco 2: caratteristiche morfologiche più ampie (100 -> 50 passi)
    x = layers.Conv1D(filters=64, kernel_size=5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    # Blocco 3: andamento temporale lungo la finestra (50 passi -> vettore)
    x = layers.LSTM(units=64)(x)
    x = layers.Dropout(rate=0.3)(x)

    # Testa di regressione per un singolo valore continuo di BPM
    x = layers.Dense(units=32, activation="relu")(x)
    outputs = layers.Dense(units=1, activation="linear")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="cnn_lstm_ppg_bpm")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mae",
        metrics=["mae", tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model


def allena_e_valuta(splits, out_model_path=Path("CODICE/modello_cnn_lstm.keras"), epochs=30, batch_size=64):
    """Addestra il modello su train/val e lo valuta sul test set."""
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    X_test, y_test, _ = splits["test"]

    tf.keras.utils.set_random_seed(42)
    model = costruisci_cnn_lstm(input_shape=X_train.shape[1:])
    model.summary()

    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_model_path.parent / "logs" / datetime.now().strftime("%Y%m%d-%H%M%S")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(out_model_path),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    print("-" * 70)
    print("Valutazione sul TEST set (soggetti mai visti):")
    test_loss, test_mae, test_rmse = model.evaluate(X_test, y_test, batch_size=batch_size, verbose=0)
    print(f"Test MAE : {test_mae:.2f} BPM")
    print(f"Test RMSE: {test_rmse:.2f} BPM")
    print(f"Modello salvato in: {out_model_path}")

    return model, history

if __name__ == "__main__":
    elaborati_dir = Path("DATA/Elaborati")
    soggetti = carica_dataset_per_soggetto(elaborati_dir)
    print(f"Caricati {len(soggetti)} soggetti da {elaborati_dir}")

    splits = split_per_soggetto(soggetti, train_ratio=0.70, val_ratio=0.15, seed=42)
    print("-" * 70)
    stampa_riepilogo_split(splits)
    
    print("-" * 70)
    allena_e_valuta(splits, epochs=30, batch_size=64)