# src/measure.py
import argparse

from shimmy import GymV21CompatibilityV0
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from src import config
from src.env_wrappers import make_env


def measure(model_name: str = "mario_ppo_final", episodes: int = 20):
    """Juega varias partidas sin ventana y resume hasta dónde llega el modelo."""
    env = DummyVecEnv([lambda: GymV21CompatibilityV0(env=make_env())])
    env = VecFrameStack(env, n_stack=config.FRAME_STACK, channels_order="last")
    model = PPO.load(config.MODELS_DIR / model_name, env=env, device="cpu")

    distances, wins, max_x = [], 0, 0
    obs = env.reset()
    while len(distances) < episodes:
        # deterministic=False: con True, todas las partidas serían idénticas
        action, _states = model.predict(obs, deterministic=False)
        obs, _rewards, dones, infos = env.step(action)
        max_x = max(max_x, int(infos[0]["x_pos"]))
        if dones[0]:
            distances.append(max_x)
            wins += bool(infos[0]["flag_get"])
            max_x = 0
    env.close()

    print(f"Modelo: {model_name}")
    print(f"Niveles completados: {wins} de {episodes}")
    print(f"Avance medio: {sum(distances) / episodes:.0f} (la bandera está hacia la 3160)")
    print(f"Avances: {sorted(distances)}")


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("debe ser 1 o más")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mide cómo juega un modelo entrenado.")
    parser.add_argument("model", nargs="?", default="mario_ppo_final", help="nombre del modelo en models/, sin .zip")
    parser.add_argument("--episodes", type=_positive_int, default=20, help="número de partidas")
    args = parser.parse_args()
    measure(args.model, args.episodes)
