"""Anatomical edge identity, ownership and explicit expert manifests.

This is engineered policy infrastructure, not a claim of gameplay competence.
No function in this module writes the accepted research or live-room registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import tempfile
from pathlib import Path
import re

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_hash(values):
    return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()


def write_new_json(path, value):
    """Exclusive creation: evidence must never be overwritten by a new attempt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, indent=2, sort_keys=True) + '\n'
    # Publish a complete inode without replacing existing evidence. A crash
    # before the link can leave only an ignored temporary file, never partial JSON.
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as target:
            target.write(serialized)
            target.flush()
            os.fsync(target.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


@dataclass
class EdgeOwnership:
    graph_sha256: str
    edge_count: int
    entries: dict[int, dict] = field(default_factory=dict)

    def __post_init__(self):
        if (type(self.edge_count) is not int or self.edge_count < 1
                or not isinstance(self.graph_sha256, str)
                or not re.fullmatch('[0-9a-f]{64}', self.graph_sha256)):
            raise ValueError('Pinned graph hash and positive edge count required')
        for edge, entry in self.entries.items():
            self._edges([edge])
            if (not isinstance(entry, dict) or not isinstance(entry.get('owners'), list)
                    or not entry['owners']
                    or any(not isinstance(owner, str) or not re.fullmatch('[A-Za-z0-9_.-]+', owner)
                           for owner in entry['owners'])
                    or len(set(entry['owners'])) != len(entry['owners'])
                    or type(entry.get('shared')) is not bool or type(entry.get('frozen')) is not bool
                    or (len(entry['owners']) > 1 and not entry['shared'])):
                raise ValueError('Invalid edge ownership entry')

    def _edges(self, edges):
        values = np.asarray(edges)
        if values.ndim != 1 or (values.size and values.dtype.kind not in 'iu'):
            raise ValueError('One-dimensional integer edge IDs required')
        if np.any(values < 0) or np.any(values >= self.edge_count):
            raise ValueError('Edge ID outside pinned graph')
        if len(np.unique(values)) != len(values):
            raise ValueError('Duplicate edge IDs')
        return values.astype(np.int64)

    def claim(self, expert_id, edges, *, shared=False, frozen=False, allow_overlap=False):
        if not isinstance(expert_id, str) or not re.fullmatch('[A-Za-z0-9_.-]+', expert_id):
            raise ValueError('Invalid expert ID')
        if any(type(flag) is not bool for flag in (shared, frozen, allow_overlap)):
            raise ValueError('Ownership flags must be booleans')
        edges = self._edges(edges)
        # Validate the complete transaction before making any mutation.
        for edge in edges:
            previous = self.entries.get(int(edge))
            if previous and (previous['frozen'] or not (allow_overlap and shared and previous['shared'])):
                raise ValueError(f'Edge {edge} is frozen or already owned')
        for edge in edges:
            entry = self.entries.setdefault(int(edge), {'owners': [], 'shared': shared, 'frozen': False})
            entry['owners'] = sorted(set(entry['owners']) | {expert_id})
            entry['frozen'] = entry['frozen'] or frozen

    def freeze(self, expert_id):
        selected = [e for e in self.entries.values() if expert_id in e['owners']]
        if not selected:
            raise ValueError('Unknown expert')
        for entry in selected:
            entry['frozen'] = True

    def adopt_frozen_shared(self, interface_id, source_owner, edges):
        """Reclassify a frozen expert edge as an immutable shared interface.

        This preserves the original owner and weight identity. It cannot turn an
        unused, mutable, or differently owned edge into shared capacity.
        """
        if (not isinstance(interface_id, str) or
                not re.fullmatch('[A-Za-z0-9_.-]+', interface_id)):
            raise ValueError('Invalid shared interface ID')
        if (not isinstance(source_owner, str) or
                not re.fullmatch('[A-Za-z0-9_.-]+', source_owner)):
            raise ValueError('Invalid shared interface source owner')
        owner = 'shared_interface.' + interface_id
        edges = self._edges(edges)
        for edge in edges:
            entry = self.entries.get(int(edge))
            if (entry is None or not entry['frozen'] or source_owner not in entry['owners']
                    or any(name not in (source_owner, owner) for name in entry['owners'])):
                raise ValueError(f'Edge {edge} is not frozen to the declared source expert')
        for edge in edges:
            entry = self.entries[int(edge)]
            entry['owners'] = sorted(set(entry['owners']) | {owner})
            entry['shared'] = True

    def classification(self, edge):
        self._edges([edge])
        entry = self.entries.get(edge)
        if entry is None:
            return 'UNUSED'
        return 'FROZEN' if entry['frozen'] else 'SHARED' if entry['shared'] else entry['owners'][0]

    def overlap(self, edges):
        counts = {}
        shared = frozen = 0
        for edge in self._edges(edges):
            entry = self.entries.get(int(edge))
            if entry:
                shared += int(entry['shared']); frozen += int(entry['frozen'])
                for owner in entry['owners']:
                    counts[owner] = counts.get(owner, 0) + 1
        return {'by_expert': counts, 'shared_edges': shared, 'frozen_edges': frozen}

    def to_dict(self):
        return {'schema': 'arcfly-edge-ownership-v1', 'graph_sha256': self.graph_sha256,
                'edge_count': self.edge_count, 'unused_is_implicit': True,
                'entries': {str(k): v for k, v in sorted(self.entries.items())}}

    @classmethod
    def load(cls, path, graph_sha256):
        data = json.loads(Path(path).read_text())
        if data['schema'] != 'arcfly-edge-ownership-v1' or data['graph_sha256'] != graph_sha256:
            raise ValueError('Ownership graph identity mismatch')
        return cls(graph_sha256, data['edge_count'], {int(k): v for k, v in data['entries'].items()})


def checkpoint_edges(checkpoint, ptr, post):
    """All effective checkpoint assignments, including native output overlays."""
    from research.connectome_graph_policy import ConnectomeGraphPolicy
    model = ConnectomeGraphPolicy.load(checkpoint)
    ptr, post = np.asarray(ptr), np.asarray(post)
    if (ptr.ndim != 1 or post.ndim != 1 or len(ptr) < 2
            or ptr.dtype.kind not in 'iu' or post.dtype.kind not in 'iu'
            or ptr[0] != 0 or ptr[-1] != len(post) or np.any(np.diff(ptr) < 0)
            or np.any(post < 0) or np.any(post >= len(ptr) - 1)):
        raise ValueError('Invalid CSR graph')
    for layer in model.layers:
        if (layer.ndim != 1 or layer.dtype.kind not in 'iu'
                or np.any(layer < 0) or np.any(layer >= len(ptr) - 1)
                or len(np.unique(layer)) != len(layer)):
            raise ValueError('Invalid checkpoint neuron IDs')
    edges = []
    for sources, targets, mask in zip(model.layers, model.layers[1:], model.masks):
        if mask.shape != (len(sources), len(targets)):
            raise ValueError('Checkpoint mask/layer shape mismatch')
        for row, col in zip(*np.nonzero(mask)):
            source, target = int(sources[row]), int(targets[col])
            matches = np.flatnonzero(post[ptr[source]:ptr[source + 1]] == target)
            if len(matches) != 1:
                raise ValueError('Missing or ambiguous anatomical checkpoint edge')
            edges.append(int(ptr[source] + matches[0]))
    with np.load(checkpoint, allow_pickle=False) as data:
        for key in ('native_output_edges', 'native_hidden_edges'):
            if key in data:
                overlay = data[key]
                if (overlay.ndim != 1 or overlay.dtype.kind not in 'iu'
                        or np.any(overlay < 0) or np.any(overlay >= len(post))):
                    raise ValueError('Invalid native overlay edge IDs')
                edges.extend(overlay.tolist())
    feedback_gain = float(model.metadata.get('native_feedback_gain', 1.))
    if not np.isfinite(feedback_gain) or not 0 <= feedback_gain <= 1:
        raise ValueError('Invalid native feedback gain')
    if feedback_gain != 1:
        outputs = model.layers[-1]
        outgoing = np.concatenate([np.arange(ptr[node], ptr[node + 1], dtype=np.int64)
                                   for node in outputs])
        edges.extend(outgoing[~np.isin(post[outgoing], outputs)].tolist())
    return np.unique(np.asarray(edges, dtype=np.int64))


def expert_manifest(expert_id, game_id, graph_hash, ids, layers, edge_layers,
                    model_path, allocation_report, provenance=None):
    if not re.fullmatch('[a-z0-9]+-[a-f0-9]+', game_id):
        raise ValueError('Exact game version required')
    edges = np.unique(np.concatenate(edge_layers)).astype(np.int64)
    neurons = np.unique(np.concatenate(layers))
    manifest = {'schema': 'arcfly-anatomical-expert-v1', 'expert_id': expert_id,
            'game_id': game_id, 'exact_game_version': game_id.split('-', 1)[1],
            'trace_dataset_provenance': provenance or [],
            'graph_sha256': graph_hash, 'neuron_ids': ids[neurons].tolist(),
            'layer_neuron_ids': [ids[layer].tolist() for layer in layers],
            'trainable_edge_ids': edges.tolist(), 'shared_edge_ids': [],
            'sensory_entry_neurons': ids[layers[0]].tolist(),
            'action_output_neurons': ids[layers[-1]].tolist(),
            'relu_checkpoint': {'path': str(model_path), 'sha256': sha256(model_path)},
            'native_checkpoint': None, 'ownership_freeze_state': 'allocated_unfrozen',
            'training_status': 'not_started', 'evaluation_status': 'not_evaluated',
            'routing_mode': 'oracle_game_id', 'latch_implementation': 'none',
            'hashes': {'neuron_ids': array_hash(ids[neurons]), 'trainable_edge_ids': array_hash(edges)},
            'allocation': allocation_report, 'evidence': [], 'accepted': False}
    return validate_expert_manifest(manifest, graph_hash=graph_hash)


def validate_expert_manifest(manifest, *, graph_hash=None, edge_count=None,
                             verify_checkpoints=False):
    """Validate identity and recorded evidence without implying acceptance.

    Checkpoint files are optional at inspection time, but their digests and paths
    are always required. ReLU evidence cannot satisfy a native gameplay claim.
    """
    required = {'schema', 'expert_id', 'game_id', 'exact_game_version',
                'trace_dataset_provenance', 'graph_sha256', 'neuron_ids',
                'layer_neuron_ids', 'trainable_edge_ids', 'shared_edge_ids',
                'sensory_entry_neurons', 'action_output_neurons', 'relu_checkpoint',
                'native_checkpoint', 'ownership_freeze_state', 'training_status',
                'evaluation_status', 'routing_mode', 'latch_implementation',
                'hashes', 'allocation', 'evidence', 'accepted'}
    if not isinstance(manifest, dict) or required - manifest.keys():
        raise ValueError('Incomplete expert manifest')
    if manifest['schema'] != 'arcfly-anatomical-expert-v1':
        raise ValueError('Unsupported expert schema')
    if not isinstance(manifest['expert_id'], str) or not re.fullmatch(
            '[A-Za-z0-9_.-]+', manifest['expert_id']):
        raise ValueError('Invalid expert ID')
    game = manifest['game_id']
    if (not isinstance(game, str) or not re.fullmatch('[a-z0-9]+-[a-f0-9]+', game)
            or manifest['exact_game_version'] != game.split('-', 1)[1]):
        raise ValueError('Exact game identity/version mismatch')
    digest = manifest['graph_sha256']
    if (not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest)
            or (graph_hash is not None and digest != graph_hash)):
        raise ValueError('Expert graph identity mismatch')

    def ids(value, name, *, nonempty=False):
        if (not isinstance(value, list) or (nonempty and not value)
                or any(type(v) is not int or v < 0 or v > np.iinfo(np.int64).max for v in value)
                or len(set(value)) != len(value)):
            raise ValueError(f'Invalid {name}: unique integer IDs required')
        return set(value)

    neurons = ids(manifest['neuron_ids'], 'neurons', nonempty=True)
    trainable = ids(manifest['trainable_edge_ids'], 'trainable edges', nonempty=True)
    shared = ids(manifest['shared_edge_ids'], 'shared edges')
    if trainable & shared:
        raise ValueError('Private trainable and shared edge lists must be disjoint')
    if edge_count is not None and any(e >= edge_count for e in trainable | shared):
        raise ValueError('Edge ID outside pinned graph')
    layers = manifest['layer_neuron_ids']
    if not isinstance(layers, list) or len(layers) < 2:
        raise ValueError('At least two neuron layers required')
    layer_sets = [ids(layer, 'layer neurons', nonempty=True) for layer in layers]
    if set.union(*layer_sets) != neurons:
        raise ValueError('Neuron IDs do not match layers')
    for field, layer in [('sensory_entry_neurons', layers[0]), ('action_output_neurons', layers[-1])]:
        ids(manifest[field], field, nonempty=True)
        if manifest[field] != layer:
            raise ValueError(f'{field} does not match its layer')
    hashes = manifest['hashes']
    if not isinstance(hashes, dict) or any(hashes.get(key) != array_hash(manifest[key])
            for key in ('neuron_ids', 'trainable_edge_ids')):
        raise ValueError('Expert ID hash mismatch')
    if shared:
        if (hashes.get('shared_edge_ids') != array_hash(manifest['shared_edge_ids'])
                or not isinstance(manifest.get('shared_interface_id'), str)
                or not re.fullmatch('[A-Za-z0-9_.-]+', manifest['shared_interface_id'])
                or not isinstance(manifest.get('shared_interface_source_expert_id'), str)
                or not re.fullmatch('[A-Za-z0-9_.-]+',
                                    manifest['shared_interface_source_expert_id'])):
            raise ValueError('Shared interface identity and edge hash required')
    for key in ('relu_checkpoint', 'native_checkpoint'):
        checkpoint = manifest[key]
        if checkpoint is None and key == 'native_checkpoint':
            continue
        if (not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('path'), str)
                or not checkpoint['path'] or not isinstance(checkpoint.get('sha256'), str)
                or not re.fullmatch('[0-9a-f]{64}', checkpoint['sha256'])):
            raise ValueError(f'Invalid {key} reference')
        if verify_checkpoints and sha256(checkpoint['path']) != checkpoint['sha256']:
            raise ValueError(f'{key} hash mismatch')
    for key in ('ownership_freeze_state', 'training_status', 'evaluation_status', 'latch_implementation'):
        if not isinstance(manifest[key], str) or not manifest[key]:
            raise ValueError(f'Explicit {key} required')
    if manifest['routing_mode'] not in ('oracle_game_id', 'visual_router', 'first_frame_latched_router'):
        raise ValueError('Explicit supported routing mode required')
    if (not isinstance(manifest['trace_dataset_provenance'], list)
            or not isinstance(manifest['evidence'], list) or type(manifest['accepted']) is not bool):
        raise ValueError('Explicit provenance/evidence/acceptance fields required')
    status = manifest['evaluation_status']
    if status in ('relu_win', 'native_win'):
        mode = status.split('_', 1)[0]
        if not any(isinstance(e, dict) and e.get('runtime') == mode
                   and e.get('autonomous_full_game_win') is True for e in manifest['evidence']):
            raise ValueError(f'{mode} autonomous full-game evidence required')
        if mode == 'native' and manifest['native_checkpoint'] is None:
            raise ValueError('Native win requires native checkpoint')
    if manifest['accepted'] and status != 'native_win':
        raise ValueError('Accepted native expert requires native win evidence')
    return manifest
