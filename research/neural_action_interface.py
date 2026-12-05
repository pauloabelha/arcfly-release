"""Fixed neural output heads for ARC actions and 64-by-64 click coordinates.

This is an engineered interface, not an anatomical motor-function claim.
The 135 outputs are seven buttons, 64 x bins, and 64 y bins.
"""
import numpy as np

UNIVERSAL = 'arc-seven-buttons-xy64-v1'
OUTPUTS = 135


def decode(scores, legal, *, require_activity=False):
    scores = np.asarray(scores)
    if scores.shape != (OUTPUTS,) or not np.isfinite(scores).all():
        raise ValueError('135 finite neural output scores required')
    allowed = sorted({int(a) for a in legal if 1 <= int(a) <= 7})
    if not allowed:
        raise RuntimeError('No supported legal ARC action')
    action = max(allowed, key=lambda a: float(scores[a - 1]))
    if require_activity and scores[action - 1] <= 0:
        raise RuntimeError('Neural action head is silent')
    coordinates = {}
    if action == 6:
        for name, start in [('x', 7), ('y', 71)]:
            head = scores[start:start + 64]
            value = int(head.argmax())
            if require_activity and head[value] <= 0:
                raise RuntimeError(f'Neural {name} coordinate head is silent')
            coordinates[name] = value
    return action, coordinates


def targets(row):
    action = row['action']
    if type(action) is not int or not 1 <= action <= 7:
        raise ValueError('ARC action must be an integer from 1 to 7')
    coordinates = row.get('coordinates', {})
    if action == 6:
        if set(coordinates) != {'x', 'y'} or any(
                type(v) is not int or not 0 <= v < 64 for v in coordinates.values()):
            raise ValueError('Click requires integer x/y coordinates in [0, 63]')
        return action - 1, coordinates['x'], coordinates['y']
    if coordinates:
        raise ValueError('Coordinates are only supported for ACTION6')
    return action - 1, None, None


def loss_gradient(logits, rows, sample_weight):
    """Cross-entropy heads; coordinate losses apply only to click examples."""
    logits = np.asarray(logits)
    if logits.shape != (len(rows), OUTPUTS) or not np.isfinite(logits).all():
        raise ValueError('Invalid universal output logits')
    labels = [targets(row) for row in rows]
    delta = np.zeros_like(logits)
    correct = np.ones(len(rows), dtype=bool)
    confidence = np.ones(len(rows))
    for head, start, size in [(0, 0, 7), (1, 7, 64), (2, 71, 64)]:
        selected = np.array([i for i, label in enumerate(labels) if label[head] is not None])
        if not len(selected):
            continue
        target = np.array([labels[i][head] for i in selected])
        z = logits[selected, start:start + size]
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        correct[selected] &= p.argmax(1) == target
        confidence[selected] = np.minimum(confidence[selected], p[np.arange(len(target)), target])
        p[np.arange(len(target)), target] -= 1
        delta[selected, start:start + size] = p * np.asarray(sample_weight)[selected, None]
    return delta, correct, confidence
