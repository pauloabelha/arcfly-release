import sys
import unittest
from enum import Enum
from types import SimpleNamespace

import numpy as np

from research import official_arc_sdk as adapter


class State(str, Enum):
    NOT_PLAYED = "NOT_PLAYED"
    NOT_FINISHED = "NOT_FINISHED"
    WIN = "WIN"


def raw(last, *, levels=0, state=State.NOT_FINISHED):
    return SimpleNamespace(
        frame=[np.zeros((64, 64), dtype=np.int8), last],
        available_actions=[1, 6],
        levels_completed=levels,
        state=state,
    )


class OfflineSdkTest(unittest.TestCase):
    def test_settled_snapshot_is_independent_and_ordered(self):
        pixel = np.full((64, 64), 3, dtype=np.int8)
        response = raw(pixel)
        observation = adapter.observe(response)
        pixel.fill(9)
        self.assertEqual(int(observation.frame[0, 0]), 3)
        self.assertEqual(observation.available_actions, (1, 6))
        self.assertEqual(observation.state, "NOT_FINISHED")
        self.assertFalse(observation.frame.flags.writeable)

    def test_win_and_missing_frame(self):
        self.assertTrue(adapter.observe(raw(np.zeros((64, 64), dtype=int), levels=2,
                                            state=State.WIN)).complete)
        with self.assertRaisesRegex(RuntimeError, "no frame"):
            adapter.observe(None)
        with self.assertRaisesRegex(RuntimeError, "64 x 64"):
            adapter.observe(raw(np.zeros((4, 4), dtype=int)))

    def test_offline_constructor_opens_exact_version_without_second_reset(self):
        from unittest.mock import Mock, patch
        start = raw(np.ones((64, 64), dtype=int), state=State.NOT_PLAYED)
        finish = raw(np.full((64, 64), 2, dtype=int), levels=1, state=State.WIN)
        env = Mock(observation_space=start)
        env.step.return_value = finish
        sdk = Mock()
        sdk.make.return_value = env
        ctor = Mock(return_value=sdk)
        fake_engine = SimpleNamespace(GameAction=SimpleNamespace(from_id=lambda a: f"a{a}"))
        mode = SimpleNamespace(OFFLINE=object())
        with patch.dict(sys.modules, {"arc_agi": SimpleNamespace(Arcade=ctor, OperationMode=mode),
                                      "arcengine": fake_engine}):
            arcade = adapter.OfflineArcade("/games", "/recordings")
            game = arcade.open("ft09-0d8bbf25", seed=7)
            self.assertFalse(game.current.complete)
            moved = game.step(6, {"x": 21, "y": 8})
            self.assertTrue(moved.after.complete)
            self.assertEqual(moved.after.levels_completed, 1)
            env.step.assert_called_once_with("a6", data={"x": 21, "y": 8})
            env.reset.assert_not_called()
        ctor.assert_called_once_with(operation_mode=mode.OFFLINE,
                                     environments_dir="/games", recordings_dir="/recordings")
        sdk.make.assert_called_once_with("ft09-0d8bbf25", seed=7, save_recording=True)
