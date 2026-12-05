"""Minimal offline ARC Prize SDK boundary for nominal checkpoint replay.

This module uses only the public SDK. It never downloads a game during
evaluation and gives the policy only the settled frame and legal actions.
"""
from dataclasses import dataclass
from enum import Enum

import numpy as np


@dataclass(frozen=True)
class Observation:
    frame: np.ndarray
    available_actions: tuple[int, ...]
    levels_completed: int
    state: str

    @property
    def complete(self) -> bool:
        return self.state == "WIN"


def observe(raw) -> Observation:
    if raw is None or not raw.frame:
        raise RuntimeError("ARC SDK returned no frame")
    frame = np.array(raw.frame[-1], copy=True)
    if frame.shape != (64, 64) or not np.issubdtype(frame.dtype, np.integer):
        raise RuntimeError(f"Expected an integer 64 x 64 ARC frame; got {frame.shape} {frame.dtype}")
    frame.setflags(write=False)
    state = raw.state.value if isinstance(raw.state, Enum) else str(raw.state)
    return Observation(frame, tuple(int(action) for action in raw.available_actions),
                       int(raw.levels_completed), state)


@dataclass(frozen=True)
class Transition:
    after: Observation


class Game:
    def __init__(self, environment, action_type):
        self._environment = environment
        self._action_type = action_type
        # SDK v0.9.9 resets when it constructs a local wrapper.
        self.current = observe(environment.observation_space)

    def step(self, action, data):
        raw = self._environment.step(self._action_type.from_id(int(action)), data=dict(data))
        self.current = observe(raw)
        return Transition(self.current)


class OfflineArcade:
    def __init__(self, environments_dir, recordings_dir):
        from arc_agi import Arcade, OperationMode
        from arcengine import GameAction

        self._arcade = Arcade(operation_mode=OperationMode.OFFLINE,
                              environments_dir=str(environments_dir),
                              recordings_dir=str(recordings_dir))
        self._action_type = GameAction

    def open(self, game_id, *, seed):
        environment = self._arcade.make(game_id, seed=seed, save_recording=True)
        if environment is None:
            raise RuntimeError(f"Exact ARC game {game_id!r} is unavailable in the local SDK cache")
        return Game(environment, self._action_type)
