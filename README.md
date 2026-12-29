# mario_rl

Agente de aprendizaje por refuerzo que aprende a jugar el nivel 1-1 de Super Mario Bros a partir de los píxeles de la pantalla. Usa PPO con una red convolucional, mediante [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) y [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros).

**¿Quieres aprender cómo se hace?** La [guía paso a paso](docs/guia.md) explica el proyecto desde cero, sin experiencia previa en aprendizaje por refuerzo.

## Cómo funciona

1. **Preprocesado:** cada acción se repite 4 frames, y la imagen se pasa a grises y se reduce a 84×84.
2. **Movimiento:** se apilan los últimos 4 frames para que la red perciba velocidad y dirección.
3. **Entrenamiento:** 4 partidas en paralelo alimentan a PPO, con la recompensa normalizada y una tasa de aprendizaje que baja linealmente.

| Archivo | Contenido |
|---|---|
| `src/config.py` | Rutas, entorno e hiperparámetros |
| `src/env_wrappers.py` | Preprocesado del juego |
| `src/train.py` | Entrenamiento, checkpoints y mejor modelo |
| `src/evaluate.py` | Muestra al agente jugando |
| `src/measure.py` | Mide cómo juega un modelo en varias partidas |

## Instalación

Probado con Python 3.11 en un Mac con Apple Silicon.

```bash
python3.11 -m venv mario-env
source mario-env/bin/activate
pip install -r requirements.txt
```

Si no tienes un Mac con Apple Silicon, cambia `DEVICE` en `src/config.py` a `"cuda"` o `"cpu"`.

## Uso

Los comandos se ejecutan desde la raíz del proyecto. El repositorio no incluye modelos entrenados, así que primero hay que entrenar.

```bash
# Entrenar (2 millones de pasos por defecto)
python -m src.train

# Ver las métricas
tensorboard --logdir logs

# Ver jugar al último modelo
python -m src.evaluate

# Ver jugar al mejor modelo
python -c "from src.evaluate import evaluate; evaluate('mario_ppo_best')"

# Medir un modelo en varias partidas, sin ventana
python -m src.measure mario_ppo_best --episodes 40
```

Los modelos se guardan en `models/`: un checkpoint cada 100.000 pasos, `mario_ppo_best.zip` (mejor recompensa media) y `mario_ppo_final.zip`.

## Resultados

Entrenamiento de 500.000 pasos (unos 50 minutos), evaluado en 40 partidas con acciones muestreadas de la política:

| Métrica | Valor |
|---|---|
| Niveles completados | 1 de 40 |
| Avance medio (`x_pos`) | 1.687 de unos 3.160 |
| Mejor recompensa media durante el entrenamiento | 1.968 |

Estos resultados se obtuvieron con `BATCH_SIZE = 64`, `N_EPOCHS = 10` y tasa de aprendizaje constante. La configuración actual es más conservadora y todavía no se ha evaluado en un entrenamiento largo.

## Licencia

El código se distribuye bajo la licencia [MIT](LICENSE). Super Mario Bros es propiedad de Nintendo; este proyecto es educativo y no está afiliado a Nintendo.
