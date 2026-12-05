"""Structural runtime for co-resident anatomical ReLU expert diagnostics.

This module does not train a router or claim native competence.  It validates
hash-pinned ReLU experts, installs their complete compatible edge union in one
``MemoryBrain``, and compares externally selected stimulation with all-active
stimulation.  Every decision resets neural state and then reinstalls the whole
union; it never swaps only the selected expert's weights.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from flywirehead.neural.brain import MemoryBrain
from flywirehead.neural.common import GRAPH
from research.anatomical_experts import validate_expert_manifest
from research.connectome_graph_policy import ConnectomeGraphPolicy
from research.neural_action_interface import UNIVERSAL, decode


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def _edge_mapping(brain, model):
    """Return checkpoint structural edge IDs and their dense-matrix positions."""
    result = []
    for layer_index, (sources, targets, mask) in enumerate(
            zip(model.layers, model.layers[1:], model.masks)):
        rows, cols = np.nonzero(mask)
        for row, col in zip(rows, cols):
            source, target = int(sources[row]), int(targets[col])
            start, end = brain.ptr[source:source + 2]
            matches = np.flatnonzero(brain.post[start:end] == target)
            if len(matches) != 1:
                raise ValueError('Missing or ambiguous anatomical edge')
            result.append((int(start + matches[0]), layer_index, int(row), int(col)))
    return result


@dataclass(frozen=True)
class Expert:
    expert_id: str
    game_id: str
    manifest_path: Path
    checkpoint_path: Path
    manifest: dict
    model: ConnectomeGraphPolicy
    edge_mapping: tuple


class SemidisjointNative:
    """One full native graph with a fixed union of expert edge assignments.

    ``active_experts`` controls only externally supplied currents.  All expert
    edge weights remain installed in every condition, so shared neurons and the
    recurrent background can expose dynamical cross-talk.
    """

    routing_mode = 'external_diagnostic_stimulation'
    learned_router = False
    native_router = False

    def __init__(self, manifests, *, root=ROOT, brain=None, graph_sha256=None,
                 weight_scale=2.0, input_bias=20.0, input_gain=10.0,
                 hidden_bias=12.0, output_bias=5.0):
        paths = [Path(path) for path in manifests]
        if len(paths) < 2:
            raise ValueError('At least two expert manifests are required')
        parameters = np.asarray(
            [weight_scale, input_bias, input_gain, hidden_bias, output_bias], dtype=float)
        if not np.isfinite(parameters).all() or weight_scale <= 0:
            raise ValueError('Finite transfer parameters and positive weight scale required')
        self.weight_scale = float(weight_scale)
        self.input_bias = float(input_bias)
        self.input_gain = float(input_gain)
        self.hidden_bias = float(hidden_bias)
        self.output_bias = float(output_bias)
        using_default_graph = brain is None
        self.brain = MemoryBrain() if using_default_graph else brain
        self.brain.weights_frozen = True

        loaded = []
        common_graph = None
        common_outputs = None
        common_output_indices = None
        common_interface = None
        private_sets = []
        structural_values = []
        structural_sets = []
        shared_sets = []
        shared_union = set()
        for supplied in paths:
            manifest_path = _resolve(root, supplied).resolve()
            manifest = json.loads(manifest_path.read_text())
            validate_expert_manifest(manifest)
            checkpoint_path = _resolve(root, manifest['relu_checkpoint']['path']).resolve()
            if sha256(checkpoint_path) != manifest['relu_checkpoint']['sha256']:
                raise ValueError('ReLU checkpoint hash mismatch')
            model = ConnectomeGraphPolicy.load(checkpoint_path)
            if model.metadata.get('kind') != 'connectome-subgraph-v1':
                raise ValueError('A fitted anatomical ReLU checkpoint is required')
            if model.metadata.get('game') != manifest['game_id']:
                raise ValueError('Manifest and checkpoint game identity differ')
            if model.metadata.get('action_interface') != UNIVERSAL or len(model.layers[-1]) != 135:
                raise ValueError('The common ordered 135-head action interface is required')
            biological_layers = model.metadata.get('neuron_ids')
            if (len(model.layers) != len(manifest['layer_neuron_ids'])
                    or not isinstance(biological_layers, list)
                    or len(biological_layers) != len(model.layers)):
                raise ValueError('Manifest and checkpoint layer depth differ')
            for nodes, biological_ids, declared_ids in zip(
                    model.layers, biological_layers, manifest['layer_neuron_ids']):
                biological_ids = np.asarray(biological_ids)
                if (biological_ids.ndim != 1 or biological_ids.dtype.kind not in 'iu'
                        or len(biological_ids) != len(nodes)):
                    raise ValueError('Invalid checkpoint anatomical neuron identities')
                if not np.array_equal(self.brain.ids[nodes], biological_ids):
                    raise ValueError('Anatomical neuron identity mismatch')
                if list(biological_ids) != declared_ids:
                    raise ValueError('Manifest and checkpoint neuron identities differ')
            mapping = tuple(_edge_mapping(self.brain, model))
            structural = {edge for edge, _, _, _ in mapping}
            if len(structural) != len(mapping):
                raise ValueError('Checkpoint assigns one anatomical edge more than once')
            private = set(map(int, manifest['trainable_edge_ids']))
            shared = set(map(int, manifest.get('shared_edge_ids', [])))
            if structural != private | shared:
                raise ValueError('Manifest edge declarations do not equal checkpoint structure')
            if any(private & earlier for earlier in private_sets):
                raise ValueError('Private expert edge assignments overlap')
            private_sets.append(private)
            structural_sets.append(structural)
            shared_sets.append(shared)
            shared_union.update(shared)
            values = {edge: float(model.weights[layer][row, col])
                      for edge, layer, row, col in mapping}
            structural_values.append(values)
            output_ids = tuple(manifest['action_output_neurons'])
            output_indices = tuple(map(int, model.layers[-1]))
            interface = model.metadata['action_interface']
            if common_graph is None:
                common_graph = manifest['graph_sha256']
                common_outputs = output_ids
                common_output_indices = output_indices
                common_interface = interface
            elif (manifest['graph_sha256'] != common_graph or output_ids != common_outputs
                  or output_indices != common_output_indices or interface != common_interface):
                raise ValueError('Experts do not share one graph and ordered physical output interface')
            loaded.append(Expert(manifest['expert_id'], manifest['game_id'], manifest_path,
                                 checkpoint_path, manifest, model, mapping))
        expert_ids = [expert.expert_id for expert in loaded]
        if len(set(expert_ids)) != len(expert_ids):
            raise ValueError('Expert IDs must be unique')
        expert_index = {expert.expert_id: index for index, expert in enumerate(loaded)}
        # A shared edge is an immutable adoption from a loaded source expert.
        # The source manifest may still call that edge private: adoption retains
        # its original ownership and adds a shared-interface owner.
        for index, (expert, shared) in enumerate(zip(loaded, shared_sets)):
            if not shared:
                continue
            source_id = expert.manifest['shared_interface_source_expert_id']
            if source_id == expert.expert_id or source_id not in expert_index:
                raise ValueError('Shared interface source expert must be co-resident')
            source_index = expert_index[source_id]
            if not shared <= structural_sets[source_index]:
                raise ValueError('Shared edges are absent from their declared source expert')
            for edge in shared:
                source_value = structural_values[source_index][edge]
                if (np.float32(source_value).tobytes()
                        != np.float32(structural_values[index][edge]).tobytes()):
                    raise ValueError('Shared anatomical edge has incompatible ReLU values')
        if graph_sha256 is not None and common_graph != graph_sha256:
            raise ValueError('Composite graph identity mismatch')
        if using_default_graph and sha256(GRAPH) != common_graph:
            raise ValueError('Loaded native graph does not match expert manifests')

        union = {}
        owners = {}
        for expert, values in zip(loaded, structural_values):
            for edge, value in values.items():
                if edge in union and np.float32(union[edge]).tobytes() != np.float32(value).tobytes():
                    raise ValueError('Shared anatomical edge has incompatible ReLU values')
                if edge in union and edge not in shared_union:
                    raise ValueError('Structural edge overlap is not declared shared')
                union[edge] = value
                owners.setdefault(edge, []).append(expert.expert_id)
        self.experts = {expert.expert_id: expert for expert in loaded}
        self.graph_sha256 = common_graph
        self.output_ids = common_outputs
        self.outputs = np.asarray(common_output_indices, dtype=np.int64)
        self.interface = common_interface
        self.union_edges = np.asarray(sorted(union), dtype=np.int64)
        self.union_weights = np.asarray([
            union[int(edge)] if int(edge) in shared_union else union[int(edge)] * self.weight_scale
            for edge in self.union_edges], dtype=np.float32)
        self.union_edges.flags.writeable = False
        self.union_weights.flags.writeable = False
        self.edge_owners = {int(edge): tuple(owners[int(edge)]) for edge in self.union_edges}
        self.shared_edges = tuple(sorted(shared_union))
        self.overlap_report = self._overlap_report(loaded)
        self.metadata = {
            'kind': 'semidisjoint-native-diagnostic-v1',
            'action_interface': self.interface,
            'graph_sha256': self.graph_sha256,
            'expert_ids': list(self.experts),
            'routing_mode': self.routing_mode,
            'learned_router': False,
            'native_router': False,
        }
        self.timed_events = np.empty((0, 2), dtype=np.int64)

    def _install_union(self):
        """Restore the complete composite and freeze it before simulation."""
        self.brain.weight[self.union_edges] = self.union_weights
        # Treat reset implementations as untrusted: routing must never depend
        # on plastic updates or on which expert was externally selected.
        self.brain.weights_frozen = True

    def _assert_union_unchanged(self):
        if not np.array_equal(self.brain.weight[self.union_edges], self.union_weights):
            raise RuntimeError('Fixed expert union changed during native simulation')

    @staticmethod
    def _overlap_report(experts):
        pairs = []
        for left_index, left in enumerate(experts):
            left_layers = [set(map(int, layer)) for layer in left.model.layers]
            for right in experts[left_index + 1:]:
                right_layers = [set(map(int, layer)) for layer in right.model.layers]
                matrix = [[len(a & b) for b in right_layers] for a in left_layers]
                nonoutput_left = set().union(*left_layers[:-1])
                nonoutput_right = set().union(*right_layers[:-1])
                pairs.append({
                    'experts': [left.expert_id, right.expert_id],
                    'layer_overlap_matrix': matrix,
                    'same_layer_nonoutput_overlap': sum(matrix[i][i]
                                                        for i in range(len(matrix) - 1)),
                    'cross_layer_nonoutput_overlap': sum(
                        matrix[i][j] for i in range(len(matrix) - 1)
                        for j in range(len(matrix[i]) - 1) if i != j),
                    'unique_nonoutput_neuron_overlap': len(nonoutput_left & nonoutput_right),
                    'output_neuron_overlap': matrix[-1][-1],
                })
        return {'pairs': pairs}

    def _selected(self, active_experts):
        if active_experts == 'all':
            return list(self.experts.values())
        if isinstance(active_experts, str):
            active_experts = [active_experts]
        if not active_experts:
            raise ValueError('At least one externally selected expert is required')
        if len(set(active_experts)) != len(active_experts):
            raise ValueError('Selected expert IDs must be unique')
        try:
            return [self.experts[name] for name in active_experts]
        except KeyError as error:
            raise ValueError(f'Unknown expert ID {error.args[0]!r}') from None

    def _stimulation(self, frame, selected):
        stimulation = []
        for expert in selected:
            model = expert.model
            encoded = ((model.encode(frame) - model.mean) / model.scale)[0]
            stimulation.append((model.layers[0], self.input_bias + self.input_gain * encoded))
            for layer in model.layers[1:-1]:
                stimulation.append((layer, self.hidden_bias))
        # The physical motor interface is shared, so its tonic bias is applied once.
        stimulation.append((self.outputs, self.output_bias))
        return stimulation

    def observe(self, frame, *, active_experts, timing_nodes=None):
        selected = self._selected(active_experts)
        self.brain.reset()
        # Reinstall every expert after reset because MemoryBrain restores its
        # plastic-circuit baseline.  Selection changes currents, never weights.
        self._install_union()
        stimulation = self._stimulation(frame, selected)
        if timing_nodes is None:
            counts, _ = self.brain.step(np.zeros(len(self.brain.retina)), 100,
                                        learning=False, lamina_bias=0,
                                        stimulation=stimulation)
            self._assert_union_unchanged()
            return counts
        timing_nodes = np.asarray(timing_nodes, dtype=np.int64)
        if (timing_nodes.ndim != 1 or np.any(timing_nodes < 0)
                or np.any(timing_nodes >= self.brain.n)
                or len(np.unique(timing_nodes)) != len(timing_nodes)):
            raise ValueError('Unique in-range timing nodes required')
        selected_nodes = np.zeros(self.brain.n, dtype=bool)
        selected_nodes[timing_nodes] = True
        counts = np.zeros(self.brain.n, dtype=np.int32)
        seen = set(); events = []
        delay = round(1.8 / self.brain.dt); slots = len(self.brain.queue_count)
        for _ in range(100):
            chunk, _ = self.brain.step(np.zeros(len(self.brain.retina)), 1,
                                       learning=False, lamina_bias=0,
                                       stimulation=stimulation)
            counts += chunk
            for slot, size in enumerate(self.brain.queue_count):
                pending = self.brain.queue[slot, :size]
                tick = self.brain.cursor + (slot - self.brain.cursor) % slots - delay
                for neuron in pending[selected_nodes[pending]]:
                    event = (int(tick), int(neuron))
                    if event not in seen:
                        seen.add(event); events.append(event)
        self.timed_events = np.asarray(sorted(events), dtype=np.int64).reshape(-1, 2)
        self._assert_union_unchanged()
        captured = np.bincount(self.timed_events[:, 1], minlength=self.brain.n)
        if not np.array_equal(captured[timing_nodes], counts[timing_nodes]):
            raise RuntimeError('Timing capture missed or duplicated spikes')
        self.brain.counts[:] = counts
        return counts

    def choose_action(self, frame, legal, *, active_experts):
        self.observe(frame, active_experts=active_experts, timing_nodes=self.outputs)
        scores = np.zeros(len(self.outputs))
        lookup = {int(node): index for index, node in enumerate(self.outputs)}
        for tick, node in self.timed_events:
            index = lookup.get(int(node))
            if index is not None:
                scores[index] = max(scores[index], 1001 - int(tick))
        return decode(scores, legal, require_activity=True)

    def structural_report(self):
        return {
            'schema': 'arcfly-semidisjoint-native-structure-v1',
            'scope': ('Structural composite and external stimulation diagnostics; '
                      'no learned or native router claim and no native win claim.'),
            'graph_sha256': self.graph_sha256,
            'action_interface': self.interface,
            'output_neurons': list(self.output_ids),
            'experts': [{
                'expert_id': expert.expert_id,
                'game_id': expert.game_id,
                'manifest': str(expert.manifest_path),
                'manifest_sha256': sha256(expert.manifest_path),
                'checkpoint': str(expert.checkpoint_path),
                'checkpoint_sha256': sha256(expert.checkpoint_path),
                'private_edges': len(expert.manifest['trainable_edge_ids']),
                'declared_shared_edges': len(expert.manifest.get('shared_edge_ids', [])),
            } for expert in self.experts.values()],
            'union_edges': len(self.union_edges),
            'shared_edges': len(self.shared_edges),
            'weight_installation': 'full_union_after_every_neural_reset',
            'routing_mode': self.routing_mode,
            'routing_intervention': 'external_current_selection_or_all_active',
            'learned_router': False,
            'native_router': False,
            'overlaps': self.overlap_report,
            'transfer': {
                'private_relu_weight_scale': self.weight_scale,
                'shared_weights_byte_exact': True,
                'input_bias': self.input_bias,
                'input_gain': self.input_gain,
                'hidden_bias': self.hidden_bias,
                'output_bias': self.output_bias,
            },
        }
