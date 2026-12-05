"""Fixed seven-button interface with six dual-rail neural bits per coordinate.

31 identified neural outputs preserve every 64-by-64 coordinate. Each adjacent
pair selects bit 0 or 1, least-significant bit first; ties select 0. This fixed
engineering interface is neither an external policy nor a biological motor claim.
"""
import numpy as np
from research.neural_action_interface import targets

UNIVERSAL = 'arc-seven-buttons-xy6bits-v1'
OUTPUTS = 31
AXES = (('x', 7), ('y', 19))


def coordinate_values(logits):
    """Decode both coordinates for a batch; no activity requirement for logits."""
    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape[1] != OUTPUTS or not np.isfinite(logits).all():
        raise ValueError('Finite image-by-31 logits required')
    return np.stack([(logits[:, start:start + 12].reshape(-1, 6, 2).argmax(2)
                      * (1 << np.arange(6))).sum(1) for _, start in AXES], axis=1)


def decode(scores, legal, *, require_activity=False):
    scores = np.asarray(scores)
    if scores.shape != (OUTPUTS,) or not np.isfinite(scores).all():
        raise ValueError('31 finite neural output scores required')
    allowed = sorted({int(a) for a in legal if 1 <= int(a) <= 7})
    if not allowed:
        raise RuntimeError('No supported legal ARC action')
    action = max(allowed, key=lambda a: float(scores[a - 1]))
    if require_activity and scores[action - 1] <= 0:
        raise RuntimeError('Neural action head is silent')
    coordinates = {}
    if action == 6:
        for axis, start in AXES:
            pairs = scores[start:start + 12].reshape(6, 2)
            for bit, pair in enumerate(pairs):
                if require_activity and pair.max() <= 0:
                    raise RuntimeError(f'Neural {axis} bit {bit} head is silent')
            coordinates[axis] = int(np.sum(pairs.argmax(1) * (1 << np.arange(6))))
    return action, coordinates


def loss_gradient(logits, rows, sample_weight):
    """7-way button CE plus six binary CEs per axis, averaged within each axis."""
    logits = np.asarray(logits)
    weights = np.asarray(sample_weight)
    if logits.shape != (len(rows), OUTPUTS) or not np.isfinite(logits).all():
        raise ValueError('Invalid bit-interface logits')
    if weights.shape != (len(rows),) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('Finite nonnegative per-image weights required')
    labels = [targets(row) for row in rows]
    delta = np.zeros_like(logits)
    correct = np.ones(len(rows), dtype=bool)
    confidence = np.ones(len(rows))
    heads = [(0, 0, 7, None, 1.)]
    heads.extend((axis, start + 2 * bit, 2, bit, 1 / 6)
                 for axis, (_, start) in enumerate(AXES, 1) for bit in range(6))
    for axis, start, size, bit, factor in heads:
        selected = np.array([i for i, label in enumerate(labels) if label[axis] is not None], dtype=int)
        if not len(selected):
            continue
        target = np.array([labels[i][axis] for i in selected])
        if bit is not None:
            target = (target >> bit) & 1
        z = logits[selected, start:start + size]
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        correct[selected] &= p.argmax(1) == target
        confidence[selected] = np.minimum(confidence[selected], p[np.arange(len(target)), target])
        p[np.arange(len(target)), target] -= 1
        delta[selected, start:start + size] = p * weights[selected, None] * factor
    return delta, correct, confidence
