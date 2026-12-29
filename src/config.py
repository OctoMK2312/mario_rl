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

# Entornos en paralelo (cada uno corre en su propio proceso)
N_ENVS = 4

# Hiperparametros de PPO
LEARNING_RATE = 1E-4        # Valor inicial; baja linealmente hasta 0 durante el entrenamiento
N_STEPS = 512               # Pasos por actualización y por entorno
BATCH_SIZE = 256
N_EPOCHS = 4
GAMMA = 0.99                # Factor de descuento
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01             # Fomenta un poco la exploración

# Control del entrenamiento y checkpoints
TOTAL_TIMESTEPS = 2_000_000
CHECKPOINT_FREQ = 100_000   # Guarda un .zip en models/ cada 100K pasos
BEST_MIN_EPISODES = 100     # Episodios necesarios antes de empezar a guardar el mejor modelo
DEVICE = "mps"              # En Mac M1 usa "mps" si da algún fallo cambialo a "cpu"