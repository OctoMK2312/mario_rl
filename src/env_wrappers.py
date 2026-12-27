# src/env_wrappers.py

import cv2
import gym
import numpy as np
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, RIGHT_ONLY, COMPLEX_MOVEMENT

from src import  config

class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip: int = config.FRAME_SKIP):
        super().__init__(env)
        self.skip = skip
    def step(self, action):
        total_reward = 0.0
        done = False

        for i in range(self.skip):
            obs, reward, done, info = self.env.step(action)
            total_reward += reward
            if done:
                break
        return obs, total_reward, done, info

class GrayScaleObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        alto, ancho = self.observation_space.shape[:2]
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(alto, ancho), dtype=np.uint8
        )

    def observation(self, obs):
        return cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)

class ResizeObservation(gym.ObservationWrapper):
    def __init__(self, env, shape: int = config.IMG_SIZE):
        super().__init__(env)
        self.shape = (shape, shape)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(shape, shape, 1), dtype=np.uint8
        )

    def observation(self, obs):
        resized = cv2.resize(obs, self.shape, interpolation=cv2.INTER_AREA)
        return np.expand_dims(resized, axis=-1)  # (84, 84, 1)

def make_env(render_mode: str | None = None):
    env = gym_super_mario_bros.make(config.ENV_NAME)

    movements = {
        "RIGHT_ONLY": RIGHT_ONLY,
        "SIMPLE": SIMPLE_MOVEMENT,
        "COMPLEX": COMPLEX_MOVEMENT,
    }
    env = JoypadSpace(env, movements[config.MOVEMENT_TYPE])
    env = SkipFrame(env, config.FRAME_SKIP)
    env = GrayScaleObservation(env)
    env = ResizeObservation(env, config.IMG_SIZE)
    return env