# Guía: enseñar a una IA a jugar a Super Mario Bros

Esta guía explica cómo funciona el proyecto y las ideas que hay detrás, para que puedas ejecutarlo, entenderlo y modificarlo. Necesitas saber algo de Python. No hace falta experiencia en aprendizaje por refuerzo.

**Contenido**

1. [La idea en dos minutos](#1-la-idea-en-dos-minutos)
2. [Primer entrenamiento](#2-primer-entrenamiento)
3. [Mario como problema de aprendizaje](#3-mario-como-problema-de-aprendizaje)
4. [Preparar lo que ve la IA](#4-preparar-lo-que-ve-la-ia)
5. [La red neuronal](#5-la-red-neuronal)
6. [Cómo aprende: PPO](#6-cómo-aprende-ppo)
7. [El entrenamiento paso a paso](#7-el-entrenamiento-paso-a-paso)
8. [Leer las métricas](#8-leer-las-métricas)
9. [Medir si juega bien](#9-medir-si-juega-bien)
10. [Caso real: qué falló y qué cambiamos](#10-caso-real-qué-falló-y-qué-cambiamos)
11. [Experimentos para practicar](#11-experimentos-para-practicar)
12. [Problemas frecuentes](#12-problemas-frecuentes)
13. [Glosario](#13-glosario)
14. [Para seguir aprendiendo](#14-para-seguir-aprendiendo)

## 1. La idea en dos minutos

Nadie le dice a la IA qué botón pulsar. Solo recibe la imagen del juego y una puntuación que sube cuando avanza y baja cuando muere. Al principio pulsa botones casi al azar. Con miles de partidas, repite más lo que le dio buena puntuación.

Eso es el **aprendizaje por refuerzo**, un ciclo que se repite sin parar:

```mermaid
flowchart LR
    A[Agente<br>red neuronal] -- acción: qué botones pulsar --> B[Entorno<br>Super Mario Bros]
    B -- observación: imagen<br>recompensa: puntuación --> A
```

- **Agente:** quien decide. Aquí, una red neuronal.
- **Entorno:** el juego.
- **Observación:** lo que ve el agente.
- **Acción:** lo que hace.
- **Recompensa:** un número que indica lo bien que fue ese paso.
- **Episodio:** una partida, desde el inicio hasta morir, llegar a la bandera o agotar el tiempo.
- **Política:** la estrategia del agente, es decir, qué acción elige ante cada observación. Es lo que se entrena.

## 2. Primer entrenamiento

Instala el proyecto con los pasos del [README](../README.md#instalación). Antes de un entrenamiento de horas, haz una prueba corta. En `src/config.py`, cambia temporalmente:

```python
TOTAL_TIMESTEPS = 10_000
CHECKPOINT_FREQ = 5_000
```

Y ejecuta desde la raíz del proyecto:

```bash
python -m src.train       # menos de un minuto en un Mac con Apple Silicon
python -m src.evaluate    # abre una ventana con Mario jugando; Ctrl+C para salir
```

Mario jugará mal, y es lo esperado: 10.000 pasos solo sirven para comprobar que todo funciona. Después restaura los valores originales y lanza el entrenamiento largo.

> **Cuidado:** cada entrenamiento empieza de cero y sobrescribe los modelos de `models/` que tengan el mismo nombre. Copia a otra carpeta los que quieras conservar.

## 3. Mario como problema de aprendizaje

### Acciones

El mando de la NES permite 256 combinaciones de botones, pero casi todas son inútiles. El proyecto usa `SIMPLE_MOVEMENT`, con solo 7:

| Número | Botones | Efecto |
|---|---|---|
| 0 | ninguno | Quieto |
| 1 | derecha | Caminar |
| 2 | derecha + A | Saltar hacia delante |
| 3 | derecha + B | Correr |
| 4 | derecha + A + B | Saltar corriendo |
| 5 | A | Saltar en el sitio |
| 6 | izquierda | Retroceder |

Con menos opciones hay menos que explorar, y se aprende antes.

### Recompensa

La define la librería `gym-super-mario-bros`. En cada frame suma tres partes:

| Parte | Valor |
|---|---|
| Avance | Píxeles avanzados hacia la derecha; negativo si retrocede |
| Tiempo | −1 cada vez que baja el reloj del juego |
| Muerte | −25 |

El total de cada frame se limita al rango de −15 a 15, así que morir resta como mucho 15.

La recompensa **define lo que el agente aprende**. Esta premia avanzar rápido sin morir. No premia monedas ni enemigos, así que no esperes que los busque.

## 4. Preparar lo que ve la IA

Una imagen del juego tiene 240 × 256 píxeles en color: 184.320 números, la mayoría irrelevantes. `src/env_wrappers.py` la simplifica con *wrappers*, capas que envuelven el juego y modifican lo que entra o sale:

| Paso | Qué hace | Por qué |
|---|---|---|
| `JoypadSpace` | Reduce el mando a 7 acciones | Menos que explorar |
| `SkipFrame` | Repite cada acción 4 frames y suma sus recompensas | Decidir 60 veces por segundo no aporta; con 15 basta |
| `GrayScaleObservation` | Pasa la imagen a grises | El color apenas ayuda en este nivel |
| `ResizeObservation` | La reduce a 84 × 84 | Quedan 7.056 números por imagen |
| `VecFrameStack` (en `train.py`) | Junta las 4 últimas imágenes | Permite percibir el movimiento |

El último paso es clave. En una sola foto no se sabe si Mario sube o cae. Con cuatro seguidas, sí.

## 5. La red neuronal

`CnnPolicy` crea una red convolucional, un tipo de red pensada para imágenes. Tiene unos 1,7 millones de parámetros:

```mermaid
flowchart LR
    I[4 imágenes<br>84 × 84] --> C[3 capas<br>convolucionales] --> D[Capa densa<br>512 neuronas]
    D --> P[Actor<br>probabilidad de<br>cada acción]
    D --> V[Crítico<br>recompensa futura<br>esperada]
```

Tiene dos salidas:

- **Actor:** da una probabilidad a cada una de las 7 acciones. Es quien juega.
- **Crítico:** estima cuánta recompensa queda por ganar desde esa situación. No juega; sirve para juzgar si una acción fue mejor o peor de lo esperado.

## 6. Cómo aprende: PPO

**PPO** (*Proximal Policy Optimization*) repite dos fases:

1. **Jugar.** El agente juega un rato con su política actual y guarda todo lo que pasa.
2. **Aprender.** Para cada acción se calcula su **ventaja**: si el resultado fue mejor o peor de lo que esperaba el crítico. Las acciones con ventaja positiva se vuelven más probables, y las de ventaja negativa, menos.

El riesgo es cambiar demasiado de golpe: una mala actualización puede estropear lo aprendido, y entonces los siguientes datos también serán malos. PPO lo evita limitando cuánto puede alejarse la política nueva de la anterior. De ahí viene *proximal*.

### Los hiperparámetros

Están en `src/config.py`:

| Parámetro | Valor | Qué controla |
|---|---|---|
| `N_ENVS` | 4 | Partidas simultáneas |
| `N_STEPS` | 512 | Pasos que juega cada partida antes de aprender |
| `BATCH_SIZE` | 256 | Ejemplos usados en cada ajuste de la red |
| `N_EPOCHS` | 4 | Veces que se repasan los mismos datos |
| `LEARNING_RATE` | 1e-4 → 0 | Tamaño de cada ajuste; baja durante el entrenamiento |
| `CLIP_RANGE` | 0.2 | Límite de cambio de la política |
| `GAMMA` | 0.99 | Cuánto importa el futuro |
| `GAE_LAMBDA` | 0.95 | Equilibrio entre ruido y sesgo al calcular la ventaja |
| `ENT_COEF` | 0.01 | Premio por seguir explorando |

Con estos valores:

- Cada ronda recoge 4 × 512 = **2.048 pasos** y hace 4 × (2.048 / 256) = **32 ajustes** de la red.
- 2 millones de pasos son unas **977 rondas**.
- Un `GAMMA` de 0,99 equivale a mirar unos 100 pasos por delante, unos 7 segundos de juego.

## 7. El entrenamiento paso a paso

`src/train.py` monta estas piezas, en este orden:

1. **`SubprocVecEnv`** abre 4 juegos, cada uno en su proceso. Da datos más variados y aprovecha mejor el procesador.
2. **`VecMonitor`** registra la recompensa y la duración de cada partida.
3. **`VecNormalize`** escala la recompensa, porque valores muy grandes desestabilizan al crítico. Va después de `VecMonitor` para que las métricas muestren la recompensa real.
4. **`VecFrameStack`** junta las 4 últimas imágenes.
5. **`PPO`** crea la red y entrena.
6. **Los callbacks** guardan modelos mientras tanto: `CheckpointCallback`, cada 100.000 pasos, y `SaveBestModelCallback`, cuando la recompensa media de los últimos 100 episodios marca un récord.

Guardar el mejor modelo importa porque **el último no siempre es el mejor**, como verás en el caso real.

## 8. Leer las métricas

```bash
tensorboard --logdir logs
```

Abre la dirección que aparece en la terminal, normalmente `http://localhost:6006`. Empieza por la primera fila. Las demás ayudan a entender qué falla:

| Métrica | Qué indica | Qué buscar |
|---|---|---|
| `rollout/ep_rew_mean` | Recompensa media por partida | Que suba. Tiene altibajos: mira la tendencia |
| `rollout/ep_len_mean` | Duración media, en pasos | Si es muy alta y la recompensa no sube, Mario puede estar atascado |
| `train/approx_kl` | Cuánto cambió la política | Valores pequeños. Por encima de 0,03 aproximadamente, sospecha |
| `train/clip_fraction` | Proporción de cambios que PPO tuvo que frenar | Si pasa de 0,3 de forma sostenida, aprende de forma agresiva |
| `train/explained_variance` | Lo bien que predice el crítico | Cerca de 1 es bueno; 0 o menos, no predice nada |
| `train/entropy_loss` | Exploración, con signo negativo | Empieza cerca de −1,95 (azar entre 7 acciones) y se acerca a 0. Si lo hace muy pronto, dejó de explorar |

Los umbrales son orientativos, no reglas exactas.

## 9. Medir si juega bien

Ver una partida es divertido, pero no basta para comparar modelos. Hay dos formas de jugar:

- **Determinista:** elige siempre la acción más probable. Como el juego no tiene azar, **repite exactamente la misma partida**. Jugar 20 veces no aporta nada. Es lo que hace `src/evaluate.py`.
- **Muestreada:** elige según las probabilidades. Cada partida es distinta y se puede calcular una media.

Este código juega 20 partidas muestreadas sin abrir ventana. Guárdalo como `medir.py` en la raíz y ejecútalo con `python medir.py`:

```python
from shimmy import GymV21CompatibilityV0
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from src import config
from src.env_wrappers import make_env

MODELO = "mario_ppo_final"
PARTIDAS = 20

env = DummyVecEnv([lambda: GymV21CompatibilityV0(env=make_env())])
env = VecFrameStack(env, n_stack=config.FRAME_STACK, channels_order="last")
model = PPO.load(config.MODELS_DIR / MODELO, env=env, device="cpu")

avances, victorias, maximo = [], 0, 0
obs = env.reset()
while len(avances) < PARTIDAS:
    action, _ = model.predict(obs, deterministic=False)
    obs, _, dones, infos = env.step(action)
    maximo = max(maximo, int(infos[0]["x_pos"]))
    if dones[0]:
        avances.append(maximo)
        victorias += bool(infos[0]["flag_get"])
        maximo = 0

print(f"Niveles completados: {victorias} de {PARTIDAS}")
print(f"Avance medio: {sum(avances) / PARTIDAS:.0f} (la bandera está hacia la 3160)")
print(f"Avances: {sorted(avances)}")
env.close()
```

Fíjate en la lista de avances: si muchas partidas acaban en la misma posición, ahí hay un obstáculo que el agente no sabe superar.

## 10. Caso real: qué falló y qué cambiamos

Así evolucionó este proyecto, con los datos medidos en un Mac con Apple Silicon.

### Primer intento: 10.000 pasos y un solo juego

Todo funcionaba, pero iba a **90 pasos por segundo** y no se registraba la recompensa por partida, así que no se podía saber si aprendía.

**Cambio:** 4 juegos en paralelo y `VecMonitor`. En una prueba igual de larga subió a **221 pasos por segundo**.

### El crítico no predecía bien

El error del crítico (`value_loss`) llegaba a 2.630, porque las recompensas eran muy grandes.

**Cambio:** `VecNormalize`. En otra prueba de 10.000 pasos, `explained_variance` pasó de 0,57 a 0,82. El `value_loss` también bajó mucho, pero eso se debe sobre todo a la nueva escala y no demuestra una mejora por sí solo.

### Entrenamiento de 500.000 pasos

Tardó unos 50 minutos, y la recompensa media evolucionó así:

| Pasos | Recompensa media |
|---|---|
| 43.000 | 884 |
| 207.000 | 1.170 |
| 289.000 | 1.729 |
| 395.000 | **1.968** |
| 502.000 | 1.544 |

Medimos el modelo final dos veces, con 20 partidas cada una. En la primera completó **1 nivel**; en la segunda, **ninguno**. El avance medio fue casi idéntico: 1.681 y 1.692. Es decir, 20 partidas bastan para estimar el avance, pero no para saber con qué frecuencia gana un modelo que gana muy poco.

Muchas partidas acababan cerca de las posiciones 1.120, 1.780, 2.000 y 2.470: ahí están los obstáculos que peor se le dan.

La recompensa **empeoró al final**. Además, `approx_kl` terminó en 0,063 y `clip_fraction` en 0,32, dos señales de actualizaciones demasiado agresivas.

**Cambio:** `BATCH_SIZE` de 64 a 256, `N_EPOCHS` de 10 a 4, tasa de aprendizaje decreciente y guardado del mejor modelo. Es una hipótesis razonable, pero **aún no está confirmada** con un entrenamiento largo.

### Lo que nos llevamos

- Haz una prueba corta antes de una larga.
- Registra métricas desde el primer día.
- Desconfía de una sola partida o de una mejora pequeña.
- Guarda el mejor modelo, no solo el último.

## 11. Experimentos para practicar

Cambia **una sola cosa cada vez**, copia antes tus modelos y compara con `medir.py`. Un mismo experimento puede dar resultados distintos al repetirlo, así que no te fíes de diferencias pequeñas.

**Fáciles: solo `src/config.py`**

1. Usa `MOVEMENT_TYPE = "RIGHT_ONLY"`, con 5 acciones. ¿Aprende antes?
2. Pon `FRAME_STACK = 1`. ¿Cuánto empeora sin percibir el movimiento?
3. Prueba `ENT_COEF` con 0 y con 0.05. ¿Cómo cambia la exploración?
4. Entrena en otro nivel, por ejemplo `ENV_NAME = "SuperMarioBros-1-2-v0"`.

**Intermedios: tocando código**

5. Crea un wrapper que dé una recompensa extra al llegar a la bandera (`info["flag_get"]`).
6. Termina la partida si Mario pasa mucho tiempo sin avanzar.
7. Haz que `train.py` pueda continuar desde un modelo guardado con `PPO.load`.

**Avanzados**

8. Entrena en varios niveles a la vez y mide en uno que no haya visto. ¿Aprendió a jugar o memorizó el nivel?
9. Compara PPO con DQN, también incluido en Stable-Baselines3.

## 12. Problemas frecuentes

| Síntoma | Qué hacer |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Ejecuta `python -m src.train` desde la raíz, no `python src/train.py` |
| Errores al instalar o importar `gym` o `numpy` | Usa Python 3.11 y las versiones de `requirements.txt`. `gym` ya no se mantiene y no es compatible con NumPy 2 |
| Avisos de que `gym` está obsoleto | Son esperables; puedes ignorarlos |
| Error relacionado con `mps` | Pon `DEVICE = "cpu"` en `src/config.py`, o `"cuda"` si tienes una GPU de NVIDIA |
| `evaluate.py` no encuentra el modelo | El repositorio no incluye modelos: entrena primero |
| Mario repite siempre la misma partida | Es normal en modo determinista. Consulta la [sección 9](#9-medir-si-juega-bien) |
| El entrenamiento se detiene al dejar el Mac solo | Se ha dormido. Usa `caffeinate -i python -m src.train`, con el Mac enchufado y la tapa abierta |
| El ordenador va muy lento | Baja `N_ENVS` a 2 |

## 13. Glosario

- **Checkpoint:** copia del modelo guardada durante el entrenamiento.
- **Convolucional (CNN):** red que detecta patrones en imágenes, como bordes o formas.
- **Entropía:** medida de lo variadas que son las decisiones. Alta significa que explora mucho.
- **Época:** una pasada completa por los datos recogidos en una ronda.
- **Frame:** cada una de las imágenes del juego, unas 60 por segundo.
- **Hiperparámetro:** valor que eliges tú antes de entrenar y que la red no aprende.
- **Paso (*timestep*):** una decisión del agente. Aquí equivale a 4 frames.
- **Rollout:** los datos que se recogen jugando antes de cada fase de aprendizaje.
- **Ventaja:** cuánto mejor o peor salió una acción respecto a lo esperado.
- **Wrapper:** capa que envuelve el entorno para modificarlo sin tocar su código.

## 14. Para seguir aprendiendo

Los recursos están en inglés.

**Para empezar**

- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course): curso gratuito y práctico.
- [Consejos de Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html): buenas prácticas para entrenar y evaluar.

**Para profundizar**

- [Spinning Up in Deep RL](https://spinningup.openai.com/en/latest/): teoría y algoritmos, de OpenAI.
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), de Sutton y Barto: el libro de referencia, gratuito en la web.
- [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/): los detalles que hacen que PPO funcione.

**Artículos originales**

- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (PPO).
- [High-Dimensional Continuous Control Using GAE](https://arxiv.org/abs/1506.02438) (cálculo de la ventaja).

**El entorno**

- [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros): niveles, acciones y recompensa.
