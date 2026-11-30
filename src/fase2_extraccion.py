import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy
from scipy.fft import rfft, rfftfreq

# 1. PARÁMETROS DEL PROTOCOLO

DATA_DIR = "data"
WINDOW_SEC = 2.0        # Tamaño de ventana: 2 segundos
OVERLAP = 0.5           # Solape del 50%

CLASES = {
    "quieto": "Quieto",
    "izqder": "Izquierda-Derecha",
    "arrab":  "Arriba-Abajo"
}

# 2. FUNCIÓN PARA CALCULAR LAS 12 CARACTERÍSTICAS
def extraer_features_ventana(df_win, fs):
    # Convertir aceleración de g a m/s^2
    ax = df_win["AccX(g)"].values * 9.81
    ay = df_win["AccY(g)"].values * 9.81
    az = df_win["AccZ(g)"].values * 9.81
    
    # Velocidad angular en °/s
    gx = df_win["AsX(°/s)"].values
    gy = df_win["AsY(°/s)"].values
    gz = df_win["AsZ(°/s)"].values
    
    # Magnitud del giróscopo
    g_mag = np.sqrt(gx**2 + gy**2 + gz**2)
    
    # --- Dominio del Tiempo (10 características) ---
    rms_ax = np.sqrt(np.mean(ax**2))
    rms_ay = np.sqrt(np.mean(ay**2))
    rms_az = np.sqrt(np.mean(az**2))
    sma_acc = np.mean(np.abs(ax) + np.abs(ay) + np.abs(az))
    
    var_gx = np.var(gx)
    var_gy = np.var(gy)
    var_gz = np.var(gz)
    rms_gmag = np.sqrt(np.mean(g_mag**2))
    
    if np.std(ax) > 1e-8 and np.std(az) > 1e-8:
        corr_ax_az = np.corrcoef(ax, az)[0, 1]
    else:
        corr_ax_az = 0.0
        
    jerk_az = np.diff(az) * fs
    jerk_rms_az = np.sqrt(np.mean(jerk_az**2)) if len(jerk_az) > 0 else 0.0
    
    # --- Dominio de la Frecuencia (2 características) ---
    g_centered = g_mag - np.mean(g_mag)
    fft_vals = np.abs(rfft(g_centered))
    freqs = rfftfreq(len(g_centered), d=1.0/fs)
    
    if len(fft_vals) > 1:
        idx_max = np.argmax(fft_vals[1:]) + 1
        f_dom = freqs[idx_max]
    else:
        f_dom = 0.0
        
    psd = fft_vals**2
    psd_norm = psd / (np.sum(psd) + 1e-12)
    spec_entropy = entropy(psd_norm)
    
    return {
        "RMS_Ax": rms_ax,
        "RMS_Ay": rms_ay,
        "RMS_Az": rms_az,
        "SMA_Acc": sma_acc,
        "Var_Gx": var_gx,
        "Var_Gy": var_gy,
        "Var_Gz": var_gz,
        "RMS_Gmag": rms_gmag,
        "Corr_Ax_Az": corr_ax_az,
        "Jerk_RMS_Az": jerk_rms_az,
        "F_dom_Gmag": f_dom,
        "Entropia_Gmag": spec_entropy
    }, freqs, fft_vals

# 3. LECTURA DE ARCHIVOS Y VENTANEO
filas_matriz = []
espectros_clase = {clase: [] for clase in CLASES.values()}
fs_detectada = None

for prefijo, nombre_clase in CLASES.items():
    patron = os.path.join(DATA_DIR, f"{prefijo}*.txt")
    archivos = sorted(glob.glob(patron))
    print(f"Procesando '{nombre_clase}': {len(archivos)} archivos encontrados.")
    
    for ruta in archivos:
        # Leer archivo separado por tabulaciones
        df = pd.read_csv(ruta, sep="\t")
        
        # Calcular frecuencia de muestreo real desde la columna 'time'
        tiempos = pd.to_datetime(df["time"])
        dt = tiempos.diff().dt.total_seconds().dropna()
        dt_valido = dt[dt > 0]
        fs = round(1.0 / dt_valido.median()) if len(dt_valido) > 0 else 100.0
        if fs_detectada is None:
            fs_detectada = fs
            print(f"--> Frecuencia de muestreo detectada del sensor: {fs_detectada} Hz")
            
        win_size = int(fs * WINDOW_SEC)
        step_size = int(win_size * (1 - OVERLAP))
        
        # Segmentar en ventanas
        for inicio in range(0, len(df) - win_size + 1, step_size):
            ventana = df.iloc[inicio : inicio + win_size]
            feats, freqs, fft_vals = extraer_features_ventana(ventana, fs)
            feats["Archivo"] = os.path.basename(ruta)
            feats["Clase"] = nombre_clase
            filas_matriz.append(feats)
            
            # Guardar espectro si tiene la misma longitud estándar
            if len(espectros_clase[nombre_clase]) == 0 or len(fft_vals) == len(espectros_clase[nombre_clase][0]):
                espectros_clase[nombre_clase].append(fft_vals)

df_matriz = pd.DataFrame(filas_matriz)
os.makedirs("results", exist_ok=True)
df_matriz.to_csv("results/matriz_caracteristicas.csv", index=False)
print(f"\n¡Listo! Matriz guardada en 'results/matriz_caracteristicas.csv' ({df_matriz.shape[0]} ventanas x 12 atributos).")


# 4. GRÁFICAS EXPLORATORIAS (FASE 2)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
atributos_plot = ["SMA_Acc", "Var_Gz", "Jerk_RMS_Az"]
titulos = ["SMA Aceleración (m/s²)", "Varianza Giróscopo Z ((°/s)²)", "Jerk RMS Eje Z (m/s³)"]

for ax_plot, attr, titulo in zip(axes, atributos_plot, titulos):
    sns.boxplot(data=df_matriz, x="Clase", y=attr, hue="Clase", palette="Set2", ax=ax_plot, legend=False)
    ax_plot.set_title(titulo)
    ax_plot.set_xlabel("")
    ax_plot.tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig("results/fase2_boxplots.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 4.5))
for nombre_clase, lista_ffts in espectros_clase.items():
    if len(lista_ffts) > 0:
        espectro_medio = np.mean(lista_ffts, axis=0)
        freqs_plot = rfftfreq((len(espectro_medio) - 1) * 2, d=1.0/fs_detectada)
        plt.plot(freqs_plot, espectro_medio, label=nombre_clase, linewidth=2)

plt.title("Espectro de Frecuencia Promedio (Magnitud del Giróscopo)")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Amplitud promedio")
plt.xlim(0, 10)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/fase2_espectro_promedio.png", dpi=300)
plt.close()
print("Gráficas de Fase 2 guardadas en la carpeta 'results/'.")
