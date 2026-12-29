from shimmy import GymV21CompatibilityV0
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor, VecNormalize

from src import config
from src.env_wrappers import make_env


class SaveBestModelCallback(BaseCallback):
    """Guarda el modelo cuando la recompensa media de los últimos episodios marca un récord."""

    def __init__(self, save_path, min_episodes: int = config.BEST_MIN_EPISODES):
        super().__init__()
        self.save_path = save_path
        self.min_episodes = min_episodes
        self.best_mean_reward = float("-inf")

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        # Se ejecuta antes de actualizar la red: guarda la política que logró estas recompensas
        episodes = self.model.ep_info_buffer
        if len(episodes) < self.min_episodes:
            return
        mean_reward = sum(ep["r"] for ep in episodes) / len(episodes)
        if mean_reward > self.best_mean_reward:
            self.best_mean_reward = mean_reward
            self.model.save(self.save_path)
            print(f"Nuevo mejor modelo: recompensa media {mean_reward:.0f} ({self.num_timesteps} pasos)")


def _linear_schedule(initial_value: float):
    """progress_remaining va de 1 (inicio) a 0 (final)."""
    return lambda progress_remaining: progress_remaining * initial_value


def _make_train_env():
    return GymV21CompatibilityV0(env=make_env())


def train():
    #Creamos los directorios para los modelos y logs

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    env = SubprocVecEnv([_make_train_env for _ in range(config.N_ENVS)])
    env = VecMonitor(env)  # Registra recompensa y duración por episodio (rollout/ en TensorBoard)
    # Escala solo la recompensa; va después de VecMonitor para que las métricas muestren la real
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=config.GAMMA)
    env = VecFrameStack(env, n_stack= config.FRAME_STACK , channels_order="last")
    print(env.observation_space.shape)

    # 1. Callback para guardar checkpoints periódicos
    checkpoint_callback = CheckpointCallback(
        # save_freq cuenta pasos por entorno, no pasos totales
        save_freq=max(config.CHECKPOINT_FREQ // config.N_ENVS, 1),
        save_path=str(config.MODELS_DIR),
        name_prefix="mario_ppo",
    )

    best_model_callback = SaveBestModelCallback(config.MODELS_DIR / "mario_ppo_best")

    # 2. Crear el modelo PPO leyendo tus hiperparámetros de config.py
    model = PPO(
        policy="CnnPolicy",
        env=env,
        verbose=1,
        tensorboard_log=str(config.LOGS_DIR),
        device=config.DEVICE,
        learning_rate=_linear_schedule(config.LEARNING_RATE),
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
        callback=[checkpoint_callback, best_model_callback],
    )
    model.save(config.MODELS_DIR / "mario_ppo_final")


if __name__ == "__main__":
    train()