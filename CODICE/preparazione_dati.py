from pathlib import Path  # Gestione portabile dei percorsi file/cartelle
import numpy as np  # Calcolo numerico, array e maschere booleane
import scipy.io  # Lettura dei file .mat salvati da MATLAB
from scipy.ndimage import maximum_filter1d, uniform_filter1d  # Filtri locali 1D (massimo e media mobile)
from scipy.signal import butter, find_peaks, resample, sosfiltfilt  # Filtraggio, picchi e ricampionamento
from scipy.stats import zscore  # Normalizzazione a media 0 e deviazione standard 1


def pan_peak_detect(detection, fs):
    """Rileva i picchi sul segnale ECG elaborato (`detection`, es. media mobile) tramite soglie adattive Pan-Tompkins."""
    min_distance = int(0.25 * fs)  # Distanza minima iniziale tra picchi candidati (0.25 s -> max ~240 BPM)
    signal_peaks = [0]  # Indici dei picchi classificati come battito (inizializzato con 0 come sentinella)
    noise_peaks = []  # Indici dei picchi classificati come rumore

    SPKI = 0.0  # Stima corrente dell'ampiezza dei picchi di segnale utile (QRS)
    NPKI = 0.0  # Stima corrente dell'ampiezza dei picchi di rumore

    threshold_I1 = 0.0  # Soglia principale di rilevamento
    threshold_I2 = 0.0  # Soglia secondaria (più bassa) per recuperare battiti mancati

    RR_missed = 0  # Intervallo soglia oltre il quale si sospetta un battito saltato
    indexes = []  # Posizione dentro `peaks` di ciascun picco aggiunto a `signal_peaks`

    missed_peaks = []  # Lista di supporto per i picchi recuperati
    peaks, _ = find_peaks(detection, distance=min_distance)  # Tutti i massimi locali candidati

    thres_weight = 0.125  # Peso di aggiornamento esponenziale (standard Pan-Tompkins)

    for index, peak in enumerate(peaks):
        # Se da oltre 4 secondi nessun picco supera threshold_I1, ricalibra le soglie sulla finestra recente
        if peak > 4 * fs and threshold_I1 > np.max(detection[max(0, int(peak - 4 * fs)) : peak]):
            finestra_recente = detection[max(0, int(peak - 4 * fs)) : peak]
            SPKI_n = np.max(finestra_recente)
            perc_80 = np.percentile(finestra_recente, 80)
            NPKI = min(NPKI * SPKI_n / SPKI if SPKI > 0 else perc_80, perc_80)
            SPKI = SPKI_n
            threshold_I1 = NPKI + 0.25 * (SPKI - NPKI)
            threshold_I2 = 0.5 * threshold_I1

        # Controlla se il picco supera la soglia principale e rispetta il periodo refrattario (~0.30 s)
        if detection[peak] > threshold_I1 and (peak - signal_peaks[-1]) > 0.3 * fs:
            signal_peaks.append(peak)
            indexes.append(index)
            # Aggiorna la stima del picco di segnale (SPKI)
            SPKI = thres_weight * detection[signal_peaks[-1]] + (1 - thres_weight) * SPKI

            # Ricerca retroattiva di un eventuale battito mancato se l'intervallo RR è troppo lungo
            if RR_missed != 0 and len(signal_peaks) >= 3 and len(indexes) >= 2:
                if signal_peaks[-1] - signal_peaks[-2] > RR_missed:
                    missed_section_peaks = peaks[indexes[-2] + 1 : indexes[-1]]
                    missed_section_peaks2 = []
                    for missed_peak in missed_section_peaks:
                        if (
                            missed_peak - signal_peaks[-2] > min_distance
                            and signal_peaks[-1] - missed_peak > min_distance
                            and detection[missed_peak] > threshold_I2
                        ):
                            missed_section_peaks2.append(missed_peak)

                    if len(missed_section_peaks2) > 0:
                        signal_missed = [detection[i] for i in missed_section_peaks2]
                        index_max = np.argmax(signal_missed)
                        missed_peak = missed_section_peaks2[index_max]
                        missed_peaks.append(missed_peak)
                        # Inserisce il picco recuperato subito prima dell'ultimo picco rilevato
                        signal_peaks.append(signal_peaks[-1])
                        signal_peaks[-2] = missed_peak
                        # Dopo i primi 100 battiti riduce il peso per rendere più stabile la soglia
                        if len(signal_peaks) > 100 and thres_weight > 0.1:
                            thres_weight = 0.0125
        else:
            # Picco sotto soglia: lo tratta come rumore e aggiorna NPKI
            noise_peaks.append(peak)
            NPKI = thres_weight * detection[noise_peaks[-1]] + (1 - thres_weight) * NPKI

        # Ricalcola le soglie adattive dopo ogni picco esaminato
        threshold_I1 = NPKI + 0.25 * (SPKI - NPKI)
        threshold_I2 = 0.5 * threshold_I1

        # Aggiorna la media degli ultimi 8 intervalli RR per stimare la soglia di battito mancante
        if len(signal_peaks) > 8:
            RR = np.diff(signal_peaks[-9:])
            RR_ave = int(np.mean(RR))
            RR_missed = int(1.66 * RR_ave)

    # Rimuove lo 0 iniziale usato solo come riferimento per il primo intervallo
    if len(signal_peaks) > 1 and signal_peaks[0] == 0:
        signal_peaks.pop(0)

    return np.asarray(signal_peaks)


def butter_bandpass(lowcut, highcut, fs, order=5):
    """Costruisce i coefficienti SOS (Second-Order Sections) di un filtro passa-banda Butterworth."""
    nyq = 0.5 * fs  # Frequenza di Nyquist
    low = lowcut / nyq  # Frequenza di taglio inferiore normalizzata (0..1)
    high = highcut / nyq  # Frequenza di taglio superiore normalizzata (0..1)
    sos = butter(order, [low, high], analog=False, btype="band", output="sos")
    return sos


def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    """Applica un filtro passa-banda a fase zero (nessun ritardo/sfasamento) con `sosfiltfilt`."""
    sos = butter_bandpass(lowcut, highcut, fs, order=order)
    y = sosfiltfilt(sos, data)
    return y


def pan_tompkins_picchi_r(ecg_grezzo: np.ndarray, fs: float) -> np.ndarray:
    """Rileva i picchi R su ECG grezzo combinando filtraggio, derivata/energia, soglie e raffinamento."""
    maxQRSduration = 0.150  # Durata massima indicativa del complesso QRS (150 ms)

    # 1. Filtro passa-banda 5-15 Hz per isolare la banda energetica principale del complesso QRS
    filtered_ecg = butter_bandpass_filter(ecg_grezzo, 5, 15, fs, order=1)

    # 2. Derivata discreta (evidenzia le pendenze ripide del QRS) ed elevamento al quadrato (rende tutto positivo e amplifica i picchi)
    diff = np.diff(filtered_ecg)
    squared = diff * diff

    # 3. Media mobile (integrazione su finestra ~150 ms) con tetto massimo (`maxvals`) per limitare artefatti enormi
    mwa = uniform_filter1d(squared, size=max(1, int(maxQRSduration * fs)))
    maxvals = maximum_filter1d(filtered_ecg, size=max(1, int(maxQRSduration * fs)))[1:-1] / 400
    mwa = np.asarray([v if v < maxval else maxval for maxval, v in zip(maxvals, mwa)])

    # Azzera il transitorio iniziale per evitare falsi picchi dovuti al filtro/finestra
    mwa[: int(maxQRSduration * fs * 2)] = 0

    # 4. Ricerca picchi sull'inviluppo `mwa` e allineamento sul picco in banda 7.5-20 Hz
    searchr = int(maxQRSduration * fs)
    peakfind = butter_bandpass_filter(ecg_grezzo, 7.5, 20, fs, order=1)

    mwa_peaks = pan_peak_detect(mwa, fs)
    r_peaks2 = []
    for rp in mwa_peaks:
        start_s = max(0, int(rp - searchr))
        end_s = min(len(peakfind), int(rp + searchr + 1))
        if end_s > start_s:
            r_peaks2.append(start_s + int(np.argmax(peakfind[start_s:end_s])))

    # 5. Rifinitura finale in una piccola finestra (+/- 2 campioni) sul segnale ECG grezzo
    r_peaks3 = []
    for rp in r_peaks2:
        start_r = max(0, int(rp - 2))
        end_r = min(len(ecg_grezzo), int(rp + 3))
        if end_r > start_r:
            r_peaks3.append(start_r + int(np.argmax(ecg_grezzo[start_r:end_r])))

    return np.asarray(r_peaks3)


def quotient_filter(hbpeaks, outlier_over=5, sampling_rate=128, tol=0.8):
    """Filtra gli intervalli RR locali incoerenti o fuori dal range fisiologico 35-185 BPM."""
    good_hbeats = []  # Picchi accettati
    good_rrs = []  # Intervalli RR validi (in campioni dell'ECG)
    good_rrs_x = []  # Coordinata temporale centrale (in campioni dell'ECG) di ciascun intervallo RR valido

    for i, peak in enumerate(hbpeaks[: -(outlier_over - 1)]):
        # Calcola gli intervalli consecutivi dentro una micro-sequenza di `outlier_over` battiti
        hb_intervals = [hbpeaks[j] - hbpeaks[j - 1] for j in range(i + 1, i + outlier_over)]
        # Frequenza cardiaca media locale in BPM
        hr = 60 / ((sum(hb_intervals)) / ((outlier_over - 1) * sampling_rate))

        # Accetta la sequenza solo se gli intervalli sono abbastanza uniformi e la FC è tra 35 e 185 BPM
        if min(hb_intervals) > max(hb_intervals) * tol and hr > 35 and hr < 185:
            for p in hbpeaks[i : i + outlier_over]:
                if len(good_hbeats) == 0 or p > good_hbeats[-1]:
                    good_hbeats.append(p)
                    if len(good_hbeats) > 1:
                        rr = good_hbeats[-1] - good_hbeats[-2]
                        if rr < min(hb_intervals) / tol and rr > max(hb_intervals) * tol:
                            good_rrs.append(rr)
                            good_rrs_x.append((good_hbeats[-1] + good_hbeats[-2]) / 2)

    return np.array(good_hbeats), np.array(good_rrs), np.array(good_rrs_x)


if __name__ == "__main__":
    winsize = 8  # Lunghezza di ogni finestra in secondi
    target_sr = 25  # Frequenza di campionamento finale desiderata per il PPG (25 Hz -> 200 campioni/finestra)

    out_dir = Path("DATA/Elaborati")
    out_dir.mkdir(parents=True, exist_ok=True)

    file_paths = sorted(Path("DATA/Grezzi").glob("*.mat"))
    print(f"Trovati {len(file_paths)} file .mat in DATA/Grezzi")

    for file_path in file_paths:
        soggetto_id = file_path.stem.replace("WildPPG_Part_", "")
        print(f"\n{'=' * 50}")
        print(f"Elaborazione soggetto: {soggetto_id} ({file_path.name})")

        try:
            mat = scipy.io.loadmat(file_path, simplify_cells=True)

            # Estrae segnale ECG (riferimento sullo sterno) e relativa frequenza di campionamento
            ecg_data = mat["sternum"]["ecg"]
            ecg_fs = float(ecg_data["fs"])
            ecg_segnale = np.asarray(ecg_data["v"], dtype=np.float64)

            # Rileva i picchi R e filtra gli intervalli RR affidabili
            r_peaks = pan_tompkins_picchi_r(ecg_segnale, ecg_fs)
            _, rrs, rrxs = quotient_filter(r_peaks, outlier_over=5, sampling_rate=ecg_fs, tol=0.75)

            # Estrae segnale PPG verde (al polso) e lo filtra nella banda 0.5 - 4.0 Hz
            ppg_data = mat["wrist"]["ppg_g"]
            ppg_fs = float(ppg_data["fs"])
            ppgraw = np.asarray(ppg_data["v"], dtype=np.float64)
            ppg_filt = butter_bandpass_filter(ppgraw, 0.5, 4.0, ppg_fs, order=4)

            # Calcola quanti campioni PPG nativi corrispondono a 8 s e quante finestre complete si possono formare
            campioni_finestra_ppg = int(round(winsize * ppg_fs))
            n_finestre = len(ppg_filt) // campioni_finestra_ppg

            X_list = []  # Conterrà le finestre PPG pronte per Keras: forma finale (n_finestre, 200)
            y_list = []  # Conterrà i target BPM per ciascuna finestra: forma finale (n_finestre,)

            for win_idx in range(n_finestre):
                # Indici di inizio e fine della finestra sul segnale PPG filtrato
                win_s_ppg = win_idx * winsize
                idx_start = int(round(win_s_ppg * ppg_fs))
                idx_end = idx_start + campioni_finestra_ppg

                # Ritaglia la finestra, la ricampiona a 25 Hz (200 campioni) e la normalizza con z-score
                finestra_raw = ppg_filt[idx_start:idx_end]
                finestra_res = resample(finestra_raw, int(round(winsize * target_sr)))
                finestra_norm = zscore(finestra_res)
                finestra_norm = np.nan_to_num(finestra_norm, nan=0.0)
                X_list.append(finestra_norm.astype(np.float32))

                # Converte l'intervallo temporale della finestra [win_s_ppg, win_s_ppg + winsize] in campioni ECG
                t_start_ecg = win_s_ppg * ecg_fs
                t_end_ecg = (win_s_ppg + winsize) * ecg_fs

                # Seleziona gli intervalli RR il cui punto centrale cade dentro la finestra corrente
                mask_rr = np.logical_and(rrxs > t_start_ecg, rrxs < t_end_ecg)
                rr_in_win = rrs[mask_rr]

                # Calcola il BPM medio nella finestra a partire dalla somma degli intervalli RR (in secondi)
                if len(rr_in_win) > 1 and np.sum(rr_in_win) > 0:
                    bpm = 60.0 * len(rr_in_win) / (np.sum(rr_in_win) / ecg_fs)
                else:
                    bpm = np.nan
                y_list.append(bpm)

            # Converte in array NumPy float32 (formato leggero e diretto per modelli Keras)
            X = np.asarray(X_list, dtype=np.float32)  # forma attesa: (n_finestre, 200)
            y = np.asarray(y_list, dtype=np.float32)  # forma attesa: (n_finestre,)

            print("-" * 50)

            # Stampa statistiche di controllo sul dataset generato
            bpm_validi = y[~np.isnan(y)]
            durata_ore = len(ppgraw) / ppg_fs / 3600.0

            print(f"File analizzato: {file_path.name}")
            print(f"Durata registrazione PPG: {durata_ore:.2f} ore")
            print(f"Picchi R rilevati (Pan-Tompkins): {len(r_peaks)}")
            print("Shape X:", X.shape)
            print("Shape y:", y.shape)
            print(f"BPM validi finestre: {len(bpm_validi)} su {len(y)}")
            if len(bpm_validi) > 0:
                print(
                    f"BPM validi -> media: {np.mean(bpm_validi):.1f}, "
                    f"mediana: {np.median(bpm_validi):.1f}, "
                    f"min: {np.min(bpm_validi):.1f}, max: {np.max(bpm_validi):.1f}"
                )

            print("-" * 50)

            print(f"Prima della pulizia -> X: {X.shape}, y: {y.shape}")
            print(f"NaN/Inf trovati -> X: {(~np.isfinite(X)).sum()}, y: {(~np.isfinite(y)).sum()}")

            # Filtra via le finestre con NaN/Inf in X o y e BPM fuori range fisiologico
            x_ok = np.all(np.isfinite(X), axis=1)
            y_ok = np.isfinite(y) & (y > 20) & (y < 250)  # range BPM fisiologico di sicurezza
            mask = x_ok & y_ok

            X_clean = X[mask]
            y_clean = y[mask]
            print(f"Dopo la pulizia -> X: {X_clean.shape}, y: {y_clean.shape} (scartate: {(~mask).sum()})")

            # Salva in DATA/Elaborati in formato compresso .npz per il singolo soggetto
            out_file = out_dir / f"soggetto_{soggetto_id}.npz"

            np.savez_compressed(out_file, X=X_clean, y=y_clean)
            print(f"Dataset salvato in: {out_file}")

        except Exception as e:
            print(f"[ERRORE] Soggetto {soggetto_id} ({file_path.name}) non elaborato: {e}")