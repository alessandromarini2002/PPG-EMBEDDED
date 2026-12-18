from pathlib import Path
import scipy.io # Per caricare i file .mat creati con MATLAB

# Percorso della cartella contenente i file .mat grezzi
cartella_grezzi = Path("DATA/Grezzi")
# Cerca tutti i file con estensione .mat e li ordina alfabeticamente
files = sorted(cartella_grezzi.glob("*.mat"))

# Controlla se la cartella contiene almeno un file .mat
if not files:
    print("Nessun file .mat trovato in DATA/Grezzi")
else:
    # Seleziona il primo file della lista
    percorso = files[0]
    print(f"Caricamento di: {percorso.name}...")

    # Carica il file .mat in memoria; simplify_cells=True converte le strutture
    # MATLAB in dizionari e array più semplici da leggere in Python
    mat = scipy.io.loadmat(percorso, simplify_cells=True)

    # Ricava le chiavi principali del file
    chiavi = [k for k in mat.keys() if not k.startswith("__")]
    print("Chiavi principali:", chiavi)

    # Controlla la sezione relativa al polso ('wrist')
    if "wrist" in mat:
        print("Sensori su wrist:", list(mat["wrist"].keys()))
        if "ppg_g" in mat["wrist"]:
            ppg_g = mat["wrist"]["ppg_g"]
            print(f"PPG green (wrist) -> fs: {ppg_g['fs']} Hz, campioni: {len(ppg_g['v'])}")
            
    # Controlla la sezione relativa allo sterno ('sternum') e al segnale ECG di riferimento
    if "sternum" in mat and "ecg" in mat["sternum"]:
        ecg = mat["sternum"]["ecg"]
        print(f"ECG (sternum) -> fs: {ecg['fs']} Hz, campioni: {len(ecg['v'])}")