from shimmy import GymV21CompatibilityV0
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from src import config
from src.env_wrappers import make_env


def train():
    #Creamos los directorios para los modelos y logs

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    env = DummyVecEnv([lambda: GymV21CompatibilityV0(env=make_env())])
    env = VecFrameStack(env, n_stack= config.FRAME_STACK , channels_order="last")
    print(env.observation_space.shape)

    # 1. Callback para guardar checkpoints periódicos
    checkpoint_callback = CheckpointCallback(
        save_freq=config.CHECKPOINT_FREQ,
        save_path=str(config.MODELS_DIR),
        name_prefix="mario_ppo",
    )

    # 2. Crear el modelo PPO leyendo tus hiperparámetros de config.py
    model = PPO(
        policy="CnnPolicy",
        env=env,
        verbose=1,
        tensorboard_log=str(config.LOGS_DIR),
        device=config.DEVICE,
        learning_rate=config.LEARNING_RATE,
        n_steps=config.N_STEPS,
        batch_size=config.BATCH_SIZE,
        n_epochs=config.N_EPOCHS,
        gamma=config.GAMMA,
        gae_lambda=config.GAE_LAMBDA,
        clip_range=config.CLIP_RANGE,
        ent_coef=config.ENT_COEF,
    )

    # 3. Arrancar entrenamiento y guardar el modelo final
    model.learn(
        total_timesteps=config.TOTAL_TIMESTEPS,
        callback=checkpoint_callback,
    )
    model.save(config.MODELS_DIR / "mario_ppo_final")


if __name__ == "__main__":
    train()