# src/config.py

from pathlib import Path

# El base dir apunta a la raiz del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

#Configuración de entorno
ENV_NAME = "SuperMarioBros-1-1-v0"
MOVEMENT_TYPE = "SIMPLE"

# Procesamiento de imagenes
FRAME_SKIP = 4              # Repetir cada acción cada 4 frames
FRAME_STACK = 4             # Apilar los últimos 4 frames para dar noción de movimiento
IMG_SIZE = 84               # Redimensionar de 240 * 256 (Reslución nativa) a 84 * 84

# Hiperparametros de PPO
LEARNING_RATE = 1E-4
N_STEPS = 512               # Pasos por actualización
BATCH_SIZE = 64
N_EPOCHS = 10
GAMMA = 0.99                # Factor de descuento
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01             # Fomenta un poco la exploración

# Control del entrenamiento y checkpoints
TOTAL_TIMESTEPS = 500_000
CHECKPOINT_FREQ = 50_000    # Guarda un .zip en models/ cada 50K pasos
DEVICE = "mps"              # En Mac M1 usa "mps" si da algún fallo cambialo a "cpu"

# Creaaciópn de carpetas si no llegaran a existir
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)