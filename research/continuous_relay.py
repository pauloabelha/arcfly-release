"""Continuous native inference: initialize once, retain state for a whole game.

Uses the existing engineered sensory currents and anatomical synapse overlay.
All relay banks stay active. A fixed observation period and output readout are
interface assumptions, not validated fly physiology. No per-move state reset.
"""
from __future__ import annotations

import numpy as np

from research.private_relay_runtime import PrivateRelayNative
from research.neural_action_interface import decode


def decode_coincident_clicks(scores, legal, events, outputs, cutoff, window_ticks=0):
    """Bind x/y motor spikes within a fixed timing window.

    Zero ticks preserves exact same-tick binding. The decoder uses no relay
    identities, image content, or game geometry; earliest binding breaks ties.
    """
    action, data = decode(scores, legal, require_activity=True)
    if action != 6:
        return action, data
    lookup = {int(node): index for index,node in enumerate(outputs)}
    by_tick = {}
    for tick,node in events:
        if tick < cutoff:
            continue
        index = lookup[int(node)]
        if index < 7:
            continue
        xs,ys = by_tick.setdefault(int(tick),([],[]))
        if index < 71:
            xs.append(index-7)
        else:
            ys.append(index-71)
    counts, first = {}, {}
    if window_ticks == 0:
        for tick,(xs,ys) in by_tick.items():
            for x in xs:
                for y in ys:
                    pair=(x,y)
                    counts[pair]=counts.get(pair,0)+1
                    first[pair]=min(first.get(pair,tick),tick)
    else:
        xevents=[(tick,x) for tick,(xs,_) in by_tick.items() for x in xs]
        yevents=[(tick,y) for tick,(_,ys) in by_tick.items() for y in ys]
        for tx,x in xevents:
            for ty,y in yevents:
                if abs(tx-ty)>window_ticks:
                    continue
                pair=(x,y)
                counts[pair]=counts.get(pair,0)+1
                first[pair]=min(first.get(pair,max(tx,ty)),max(tx,ty))
    if not counts:
        raise RuntimeError('Neural click coincidence head is silent')
    x,y=min(counts,key=lambda pair:(-counts[pair],first[pair],pair))
    return 6,dict(x=x,y=y)


class ContinuousRelayNative(PrivateRelayNative):
    def __init__(self, checkpoint, *, brain=None, graph_sha256=None,
                 period_ms=100, readout_start_ms=0, readout="first", mask_bottom_rows=None,
                 coincidence_window_ms=0):
        super().__init__(checkpoint, brain=brain, graph_sha256=graph_sha256)
        if (not isinstance(period_ms, int) or period_ms < 1
                or not isinstance(readout_start_ms, int)
                or not 0 <= readout_start_ms < period_ms
                or readout not in ("first", "count", "event", "coincidence")):
            raise ValueError("Invalid fixed readout configuration")
        if mask_bottom_rows is None:
            mask_bottom_rows = self.metadata.get('continuous_sensory_mask_bottom_rows', 0)
        if type(mask_bottom_rows) is not int or not 0 <= mask_bottom_rows < 64:
            raise ValueError("Invalid fixed sensory mask")
        self.mask_bottom_rows = mask_bottom_rows
        self.period_ms = period_ms
        self.readout_start_ms = readout_start_ms
        self.readout = readout
        if (not isinstance(coincidence_window_ms, (int, float))
                or not np.isfinite(coincidence_window_ms)
                or coincidence_window_ms < 0):
            raise ValueError("Invalid coincidence window")
        ticks=round(coincidence_window_ms/self.brain.dt)
        if abs(ticks*self.brain.dt-coincidence_window_ms)>1e-6:
            raise ValueError("Coincidence window must be a whole native tick")
        self.coincidence_window_ticks=ticks
        self.started = False
        self.expected_cursor = None
        self.decisions = 0

    def _stimulation(self, frame, active):
        if self.mask_bottom_rows:
            frame = np.asarray(frame).copy()
            if frame.shape != (64, 64):
                raise ValueError("Fixed sensory mask requires a 64x64 image")
            frame[-self.mask_bottom_rows:, :] = 0
        return super()._stimulation(frame, active)

    def start_episode(self):
        self.brain.reset()
        self._install()
        self.started = True
        self.expected_cursor = self.brain.cursor
        self.decisions = 0

    def choose_action(self, frame, legal):
        if not self.started:
            raise RuntimeError("Call start_episode once before inference")
        if self.brain.cursor != self.expected_cursor:
            raise RuntimeError("Neural time changed outside continuous inference")
        self._assert_immutable()
        start = self.brain.cursor
        dt = self.brain.dt
        stimulation = self._stimulation(frame, tuple(self.experts))
        darkness = np.zeros(len(self.brain.retina))
        selected = np.zeros(self.brain.n, bool)
        selected[self.outputs] = True
        events = set()
        counts = np.zeros(self.brain.n, np.int64)
        delay = round(1.8 / dt)
        slots = len(self.brain.queue_count)
        event_scores = np.zeros(135)
        output_lookup = {int(node): index for index, node in enumerate(self.outputs)}
        for millisecond in range(self.period_ms):
            chunk, _ = self.brain.step(darkness, 1, learning=False,
                                       lamina_bias=0, stimulation=stimulation)
            counts += chunk
            for slot, size in enumerate(self.brain.queue_count):
                pending = self.brain.queue[slot, :size]
                tick = self.brain.cursor + (slot - self.brain.cursor) % slots - delay
                # Pending spikes from the previous decision remain in the
                # dynamics, but must not be counted twice by the readout.
                if tick >= start:
                    events.update((int(tick), int(node))
                                  for node in pending[selected[pending]])
            if self.readout == "event":
                for tick, node in events:
                    if tick >= start + round(self.readout_start_ms / dt):
                        index = output_lookup[node]
                        event_scores[index] = max(event_scores[index],
                            start + round(self.period_ms / dt) + 1 - tick)
                try:
                    decode(event_scores, legal, require_activity=True)
                except RuntimeError:
                    pass  # Continue neural integration until the heads fire.
                else:
                    break
        self.timed_events = np.asarray(sorted(events), np.int64).reshape(-1, 2)
        captured = np.bincount(self.timed_events[:, 1], minlength=self.brain.n)
        if not np.array_equal(captured[self.outputs], counts[self.outputs]):
            raise RuntimeError("Continuous capture missed or duplicated output spikes")
        self.expected_cursor = start + (millisecond + 1) * round(1 / dt)
        if self.brain.cursor != self.expected_cursor:
            raise RuntimeError("Continuous neural clock did not advance as expected")
        self._assert_immutable()
        if not np.isfinite(self.brain.v).all() or not np.isfinite(self.brain.g).all():
            raise RuntimeError("Nonfinite continuous native state")
        scores = np.zeros(135)
        lookup = {int(node): index for index, node in enumerate(self.outputs)}
        cutoff = start + round(self.readout_start_ms / dt)
        for tick, node in self.timed_events:
            if tick >= cutoff:
                index = lookup[int(node)]
                if self.readout == "first":
                    scores[index] = max(scores[index], self.expected_cursor + 1 - tick)
                else:
                    scores[index] += 1
        if self.readout == "event":
            scores = event_scores
        self.last_scores = scores
        self.decisions += 1
        if self.readout == "coincidence":
            return decode_coincident_clicks(scores, legal, self.timed_events, self.outputs,
                                            cutoff, self.coincidence_window_ticks)
        return decode(scores, legal, require_activity=True)
