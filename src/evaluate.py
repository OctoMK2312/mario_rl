# src/evaluate.py
import time
from shimmy import GymV21CompatibilityV0
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from src import config
from src.env_wrappers import make_env


def evaluate(model_name: str = "mario_ppo_final"):
    model_path = config.MODELS_DIR / model_name

    # 1. Recrear el mismo entorno que en train.py
    env = DummyVecEnv([
        lambda: GymV21CompatibilityV0(env=make_env(), render_mode="human")
    ])
    env = VecFrameStack(env, n_stack=config.FRAME_STACK, channels_order="last")

    # 2. Cargar el modelo entrenado
    model = PPO.load(model_path, env=env, device=config.DEVICE)

    obs = env.reset()
    try:
        while True:
            # deterministic=True usa su mejor acción aprendida
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, info = env.step(action)
            env.render(mode="human")
            time.sleep(0.02)  # Velocidad jugable (~50 fps)
    except KeyboardInterrupt:
        print("\nEvaluación detenida.")
    finally:
        env.close()


if __name__ == "__main__":
    evaluate()