"""Build and run a hash-pinned semidisjoint native expert composite.

The composite stores each expert's image encoder and anatomical layer identity
under a separate namespace, but installs one resolved physical synapse overlay
after every native reset.  The accepted expert is immutable.  Later experts
may contribute private structural edges and private motor inputs that are zero
in the accepted motor overlay.

Expert selection is an external diagnostic intervention on stimulation only.
This module contains no learned router, native router, game classifier, action
sequence, trace position, or move counter, and makes no autonomous-win claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from flywirehead.neural.brain import MemoryBrain
from flywirehead.neural.common import GRAPH
from research.anatomical_experts import validate_expert_manifest
from research.connectome_graph_policy import ConnectomeGraphPolicy
from research.constrain_semidisjoint_head import head_ownership_plan
from research.neural_action_interface import UNIVERSAL, decode
from research.semidisjoint_native import _edge_mapping


SCHEMA = "arcfly-semidisjoint-native-composite-v1"
PHYSICAL_KEYS = (
    "physical_edges", "physical_weights", "physical_source_ids",
    "physical_target_ids", "physical_output_current",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha256(value):
    """Hash array type, shape, and bytes without pickle-dependent encoding."""
    value = np.ascontiguousarray(np.asarray(value))
    header = json.dumps({"dtype": value.dtype.str, "shape": value.shape},
                        separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(header + b"\0" + value.tobytes()).hexdigest()


def _checkpoint_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def _native_output(arrays, brain, outputs):
    required = (
        "native_output_edges", "native_output_weights", "native_output_current",
        "native_output_source_ids", "native_output_target_ids",
    )
    if not all(key in arrays for key in required):
        raise ValueError("Complete native output overlay required")
    edges = np.asarray(arrays["native_output_edges"])
    weights = np.asarray(arrays["native_output_weights"])
    current = np.asarray(arrays["native_output_current"])
    if (edges.ndim != 1 or edges.dtype.kind not in "iu"
            or len(np.unique(edges)) != len(edges)
            or np.any(edges < 0) or np.any(edges >= len(brain.post))
            or weights.shape != edges.shape or weights.dtype.kind != "f"
            or not np.isfinite(weights).all()
            or current.shape != (len(outputs),) or current.dtype.kind != "f"
            or not np.isfinite(current).all()):
        raise ValueError("Invalid native output overlay")
    sources = np.searchsorted(brain.ptr, edges, side="right") - 1
    targets = brain.post[edges]
    if (not np.array_equal(brain.ids[sources], arrays["native_output_source_ids"])
            or not np.array_equal(brain.ids[targets], arrays["native_output_target_ids"])
            or not np.isin(targets, outputs).all()):
        raise ValueError("Native output anatomical identity mismatch")
    return edges.astype(np.int64, copy=False), weights, current


def _native_hidden(arrays, brain, hidden):
    required = (
        "native_hidden_edges", "native_hidden_weights", "native_hidden_source_ids",
        "native_hidden_target_ids",
    )
    present = [key in arrays for key in required]
    if not any(present):
        return np.empty(0, np.int64), np.empty(0, np.float32)
    if not all(present):
        raise ValueError("Incomplete native hidden overlay")
    edges = np.asarray(arrays[required[0]])
    weights = np.asarray(arrays[required[1]])
    if (edges.ndim != 1 or edges.dtype.kind not in "iu"
            or len(np.unique(edges)) != len(edges)
            or np.any(edges < 0) or np.any(edges >= len(brain.post))
            or weights.shape != edges.shape or weights.dtype.kind != "f"
            or not np.isfinite(weights).all()):
        raise ValueError("Invalid native hidden overlay")
    sources = np.searchsorted(brain.ptr, edges, side="right") - 1
    targets = brain.post[edges]
    if (not np.array_equal(brain.ids[sources], arrays[required[2]])
            or not np.array_equal(brain.ids[targets], arrays[required[3]])
            or not np.isin(targets, hidden).all()):
        raise ValueError("Native hidden anatomical identity mismatch")
    return edges.astype(np.int64, copy=False), weights


def _namespace(checkpoint_arrays, prefix):
    return {f"expert__{prefix}__{key}": value
            for key, value in checkpoint_arrays.items()}


def _model_from_namespace(arrays, prefix, keys):
    marker = f"expert__{prefix}__"
    local = {key[len(marker):]: arrays[key] for key in keys}
    depth = int(local["depth"])
    model = ConnectomeGraphPolicy(
        [local[f"layer{i}"].copy() for i in range(depth + 1)],
        [local[f"mask{i}"].copy() for i in range(depth)], local["uv"].copy())
    model.weights = [local[f"weight{i}"].copy() for i in range(depth)]
    model.mean = local["mean"].copy()
    model.scale = local["scale"].copy()
    model.metadata = json.loads(str(local["metadata"]))
    if "projection" in local:
        model.projection = local["projection"].copy()
    if "memory_projection" in local:
        model.memory_projection = local["memory_projection"].copy()
    for weights, mask in zip(model.weights, model.masks):
        if (weights.shape != mask.shape or not np.isfinite(weights).all()
                or np.any(weights[~mask] != 0)):
            raise ValueError("Invalid namespaced anatomical model")
    return model


def build_composite(accepted_checkpoint, accepted_manifest, additions, out,
                    *, brain=None, graph_sha256=None):
    """Materialize one resolved overlay while retaining source namespaces."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    sources = [(Path(accepted_checkpoint), Path(accepted_manifest), True)] + [
        (Path(checkpoint), Path(manifest), False) for checkpoint, manifest in additions]
    if len(sources) < 2:
        raise ValueError("At least one accepted and one added expert required")
    native = MemoryBrain() if brain is None else brain
    records = []
    namespace_arrays = {}
    private_sets = []
    common_graph = common_outputs = common_interface = None
    physical = {}

    for index, (checkpoint, manifest_path, accepted) in enumerate(sources):
        manifest = json.loads(manifest_path.read_text())
        validate_expert_manifest(manifest)
        arrays = _checkpoint_arrays(checkpoint)
        model = ConnectomeGraphPolicy.load(checkpoint)
        if (model.metadata.get("kind") != "native-spiking-transfer-candidate-v1"
                or model.metadata.get("game") != manifest["game_id"]
                or model.metadata.get("graph_sha256") != manifest["graph_sha256"]
                or model.metadata.get("action_interface") != UNIVERSAL
                or model.metadata.get("native_readout") != "first_spike"
                or len(model.layers[-1]) != 135):
            raise ValueError("Compatible universal first-spike native expert required")
        initialization = model.metadata.get("native_initialization", {})
        if (initialization.get("source_checkpoint_sha256")
                != manifest["relu_checkpoint"]["sha256"]
                or initialization.get("expert_manifest_sha256") != sha256(manifest_path)):
            raise ValueError("Native expert lineage does not match manifest")
        if model.metadata.get("neuron_ids") != manifest["layer_neuron_ids"]:
            raise ValueError("Manifest and native layer identities differ")
        for layer, ids in zip(model.layers, manifest["layer_neuron_ids"]):
            if not np.array_equal(native.ids[layer], ids):
                raise ValueError("Native graph neuron identity mismatch")
        structural_mapping = _edge_mapping(native, model)
        structural_edges = np.asarray([item[0] for item in structural_mapping], np.int64)
        private = set(map(int, manifest["trainable_edge_ids"]))
        if set(map(int, structural_edges)) != private | set(map(int, manifest.get("shared_edge_ids", []))):
            raise ValueError("Manifest edges do not equal native expert structure")
        if any(private & earlier for earlier in private_sets):
            raise ValueError("Private expert edge assignments overlap")
        private_sets.append(private)
        outputs = np.asarray(model.layers[-1], np.int64)
        output_edges, output_weights, output_current = _native_output(arrays, native, outputs)
        hidden_edges, hidden_weights = _native_hidden(
            arrays, native, np.concatenate(model.layers[1:-1]))
        output_ids = tuple(map(int, native.ids[outputs]))
        if common_graph is None:
            common_graph = manifest["graph_sha256"]
            common_outputs = output_ids
            common_interface = model.metadata["action_interface"]
        elif (manifest["graph_sha256"] != common_graph
              or output_ids != common_outputs
              or model.metadata["action_interface"] != common_interface
              or not np.array_equal(output_edges, records[0]["output_edges"])):
            raise ValueError("Experts lack one graph and ordered physical motor overlay")
        prefix = f"e{index}"
        namespaced = _namespace(arrays, prefix)
        namespace_arrays.update(namespaced)
        structural_values = np.asarray([
            model.weights[layer][row, col]
            for _, layer, row, col in structural_mapping
        ], np.float32)
        records.append({
            "accepted": accepted, "checkpoint": checkpoint,
            "manifest_path": manifest_path, "manifest": manifest,
            "model": model, "prefix": prefix,
            "namespace_keys": sorted(namespaced),
            "structural_edges": structural_edges,
            "structural_weights": structural_values,
            "hidden_edges": hidden_edges, "hidden_weights": hidden_weights,
            "output_edges": output_edges, "output_weights": output_weights,
            "output_current": output_current,
        })

    if graph_sha256 is not None and common_graph != graph_sha256:
        raise ValueError("Composite graph identity mismatch")
    if brain is None and sha256(GRAPH) != common_graph:
        raise ValueError("Installed graph does not match expert graph")

    # Private feedforward/hidden overlays coexist. Any physical collision must
    # agree byte-for-byte; private overlap was already rejected above.
    def assign(edges, weights, owner):
        for edge, weight in zip(edges, weights):
            edge = int(edge); value = np.float32(weight)
            if edge in physical and physical[edge][0].tobytes() != value.tobytes():
                raise ValueError(f"Conflicting physical edge {edge} from {owner}")
            physical[edge] = (value, owner)

    for record in records:
        assign(record["structural_edges"], record["structural_weights"],
               record["manifest"]["expert_id"])
        assign(record["hidden_edges"], record["hidden_weights"],
               record["manifest"]["expert_id"])

    accepted = records[0]
    # The accepted complete motor overlay supersedes its structural output
    # entries, including exact zeros. Later experts only fill explicitly safe
    # private zero slots. The accepted current remains byte-exact.
    for edge, weight in zip(accepted["output_edges"], accepted["output_weights"]):
        physical[int(edge)] = (np.float32(weight), accepted["manifest"]["expert_id"])
    additions_report = []
    for record in records[1:]:
        plan = head_ownership_plan(
            accepted["manifest"]["trainable_edge_ids"],
            record["manifest"]["trainable_edge_ids"],
            accepted["output_edges"], accepted["output_weights"])
        mask = plan["writable_mask"]
        for edge, weight in zip(record["output_edges"][mask], record["output_weights"][mask]):
            physical[int(edge)] = (np.float32(weight), record["manifest"]["expert_id"])
        additions_report.append({
            "expert_id": record["manifest"]["expert_id"],
            "writable_private_motor_edges": int(mask.sum()),
            "nonzero_contributed_motor_edges": int(np.count_nonzero(record["output_weights"][mask])),
            "active_accepted_motor_conflicts": int(plan["active_motor_conflicts"]),
            "policy": plan["policy"],
        })

    physical_edges = np.asarray(sorted(physical), np.int64)
    physical_weights = np.asarray([physical[int(edge)][0] for edge in physical_edges], np.float32)
    physical_sources = np.searchsorted(native.ptr, physical_edges, side="right") - 1
    physical_targets = native.post[physical_edges]
    result_arrays = {
        **namespace_arrays,
        "physical_edges": physical_edges,
        "physical_weights": physical_weights,
        "physical_source_ids": native.ids[physical_sources],
        "physical_target_ids": native.ids[physical_targets],
        "physical_output_current": accepted["output_current"].copy(),
    }
    experts = []
    for record in records:
        experts.append({
            "namespace": record["prefix"],
            "expert_id": record["manifest"]["expert_id"],
            "game_id": record["manifest"]["game_id"],
            "accepted_frozen": record["accepted"],
            "checkpoint_path": str(record["checkpoint"].resolve()),
            "checkpoint_sha256": sha256(record["checkpoint"]),
            "manifest_path": str(record["manifest_path"].resolve()),
            "manifest_sha256": sha256(record["manifest_path"]),
            "relu_checkpoint_sha256": record["manifest"]["relu_checkpoint"]["sha256"],
            "namespace_keys": record["namespace_keys"],
            "namespace_array_sha256": {
                key: array_sha256(result_arrays[key]) for key in record["namespace_keys"]
            },
            "layer_neuron_ids": record["manifest"]["layer_neuron_ids"],
        })
    metadata = {
        "schema": SCHEMA,
        "scope": ("One native physical overlay with externally selected diagnostic "
                  "stimulation; no learned/native router and no gameplay claim."),
        "graph_sha256": common_graph,
        "action_interface": common_interface,
        "output_neuron_ids": list(common_outputs),
        "routing_mode": "external_diagnostic_stimulation",
        "learned_router": False,
        "native_router": False,
        "selection_changes_weights": False,
        "full_union_reinstalled_after_reset": True,
        "accepted_expert_id": records[0]["manifest"]["expert_id"],
        "accepted_checkpoint_sha256": sha256(records[0]["checkpoint"]),
        "accepted_output_weights_sha256": array_sha256(records[0]["output_weights"]),
        "accepted_output_current_sha256": array_sha256(records[0]["output_current"]),
        "experts": experts,
        "additions": additions_report,
        "physical_array_sha256": {
            key: array_sha256(result_arrays[key]) for key in PHYSICAL_KEYS
        },
    }
    result_arrays["metadata"] = np.array(json.dumps(metadata, sort_keys=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **result_arrays)
    return {**metadata, "checkpoint": str(out.resolve()), "checkpoint_sha256": sha256(out)}


class SemidisjointCompositeNative:
    """Executable composite with external oracle/all-active stimulation."""

    routing_mode = "external_diagnostic_stimulation"
    learned_router = False
    native_router = False

    def __init__(self, checkpoint, *, brain=None, graph_sha256=None,
                 inactive_inhibition=0.):
        self.checkpoint = Path(checkpoint)
        self.checkpoint_sha256 = sha256(self.checkpoint)
        with np.load(self.checkpoint, allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in data.files}
        if "metadata" not in arrays:
            raise ValueError("Composite metadata missing")
        self.metadata = json.loads(str(arrays.pop("metadata")))
        if self.metadata.get("schema") != SCHEMA:
            raise ValueError("Unknown composite schema")
        if (self.metadata.get("routing_mode") != self.routing_mode
                or self.metadata.get("learned_router") is not False
                or self.metadata.get("native_router") is not False
                or self.metadata.get("selection_changes_weights") is not False
                or self.metadata.get("full_union_reinstalled_after_reset") is not True):
            raise ValueError("Invalid composite routing or installation claims")
        expected = set(PHYSICAL_KEYS)
        for expert in self.metadata.get("experts", []):
            expected.update(expert["namespace_keys"])
        if set(arrays) != expected:
            raise ValueError("Composite array schema differs from metadata")
        for key, digest in self.metadata["physical_array_sha256"].items():
            if array_sha256(arrays[key]) != digest:
                raise ValueError(f"Physical array hash mismatch: {key}")
        for expert in self.metadata["experts"]:
            for key, digest in expert["namespace_array_sha256"].items():
                if array_sha256(arrays[key]) != digest:
                    raise ValueError(f"Expert namespace hash mismatch: {key}")
        if len(self.metadata["experts"]) < 2:
            raise ValueError("Composite requires at least two experts")
        accepted = self.metadata["experts"][0]
        if ([expert["accepted_frozen"] for expert in self.metadata["experts"]]
                != [True] + [False] * (len(self.metadata["experts"]) - 1)
                or accepted["accepted_frozen"] is not True
                or accepted["expert_id"] != self.metadata["accepted_expert_id"]
                or accepted["checkpoint_sha256"] != self.metadata["accepted_checkpoint_sha256"]):
            raise ValueError("Accepted expert freeze identity mismatch")
        accepted_prefix = f"expert__{accepted['namespace']}__"
        if (array_sha256(arrays[accepted_prefix + "native_output_weights"])
                != self.metadata["accepted_output_weights_sha256"]
                or array_sha256(arrays[accepted_prefix + "native_output_current"])
                != self.metadata["accepted_output_current_sha256"]
                or array_sha256(arrays["physical_output_current"])
                != self.metadata["accepted_output_current_sha256"]):
            raise ValueError("Accepted motor freeze hash mismatch")
        self.brain = MemoryBrain() if brain is None else brain
        self.brain.weights_frozen = True
        self.inactive_inhibition = float(inactive_inhibition)
        if not np.isfinite(self.inactive_inhibition) or self.inactive_inhibition > 0:
            raise ValueError("Inactive-expert inhibition must be finite and nonpositive")
        if graph_sha256 is not None and self.metadata["graph_sha256"] != graph_sha256:
            raise ValueError("Composite graph identity mismatch")
        if brain is None and sha256(GRAPH) != self.metadata["graph_sha256"]:
            raise ValueError("Installed graph does not match composite")
        self.physical_edges = np.asarray(arrays["physical_edges"])
        self.physical_weights = np.asarray(arrays["physical_weights"])
        if (self.physical_edges.ndim != 1 or self.physical_edges.dtype.kind not in "iu"
                or len(np.unique(self.physical_edges)) != len(self.physical_edges)
                or np.any(self.physical_edges < 0)
                or np.any(self.physical_edges >= len(self.brain.post))
                or self.physical_weights.shape != self.physical_edges.shape
                or self.physical_weights.dtype.kind != "f"
                or not np.isfinite(self.physical_weights).all()):
            raise ValueError("Invalid resolved physical overlay")
        sources = np.searchsorted(self.brain.ptr, self.physical_edges, side="right") - 1
        targets = self.brain.post[self.physical_edges]
        if (not np.array_equal(self.brain.ids[sources], arrays["physical_source_ids"])
                or not np.array_equal(self.brain.ids[targets], arrays["physical_target_ids"])):
            raise ValueError("Resolved physical anatomical identity mismatch")
        self.output_current = np.asarray(arrays["physical_output_current"])
        self.experts = {}
        common_outputs = None
        for expert in self.metadata["experts"]:
            model = _model_from_namespace(arrays, expert["namespace"], expert["namespace_keys"])
            if (model.metadata.get("kind") != "native-spiking-transfer-candidate-v1"
                    or model.metadata.get("action_interface") != self.metadata["action_interface"]
                    or model.metadata.get("native_readout") != "first_spike"
                    or model.metadata.get("graph_sha256") != self.metadata["graph_sha256"]
                    or model.metadata.get("game") != expert["game_id"]
                    or model.metadata.get("neuron_ids") != expert["layer_neuron_ids"]):
                raise ValueError("Namespaced expert identity mismatch")
            for layer, ids in zip(model.layers, expert["layer_neuron_ids"]):
                if not np.array_equal(self.brain.ids[layer], ids):
                    raise ValueError("Namespaced expert anatomical identity mismatch")
            if common_outputs is None:
                common_outputs = model.layers[-1]
            elif not np.array_equal(model.layers[-1], common_outputs):
                raise ValueError("Namespaced experts have different ordered outputs")
            self.experts[expert["expert_id"]] = model
        if len(self.experts) != len(self.metadata["experts"]):
            raise ValueError("Expert IDs must be unique")
        first = next(iter(self.experts.values()))
        self.outputs = np.asarray(first.layers[-1], np.int64)
        if (tuple(map(int, self.brain.ids[self.outputs]))
                != tuple(self.metadata["output_neuron_ids"])
                or self.output_current.shape != self.outputs.shape):
            raise ValueError("Composite output identity mismatch")
        self.physical_edges.flags.writeable = False
        self.physical_weights.flags.writeable = False
        self.output_current.flags.writeable = False
        self.timed_events = np.empty((0, 2), np.int64)
        nonoutput = {
            name: set(map(int, np.concatenate(model.layers[:-1])))
            for name, model in self.experts.items()
        }
        self.exclusive_nonoutput_nodes = {}
        for name, nodes in nonoutput.items():
            others = set().union(*(value for other, value in nonoutput.items()
                                   if other != name))
            exclusive = np.asarray(sorted(nodes - others - set(map(int, self.outputs))),
                                   dtype=np.int64)
            exclusive.flags.writeable = False
            self.exclusive_nonoutput_nodes[name] = exclusive

    def _install(self):
        self.brain.weight[self.physical_edges] = self.physical_weights
        self.brain.weights_frozen = True

    def _assert_immutable(self):
        if not np.array_equal(self.brain.weight[self.physical_edges], self.physical_weights):
            raise RuntimeError("Resolved physical overlay changed during simulation")

    def _selected(self, active_experts):
        if active_experts == "all":
            return list(self.experts.values())
        names = [active_experts] if isinstance(active_experts, str) else list(active_experts)
        if not names or len(names) != len(set(names)):
            raise ValueError("Unique external expert selection required")
        try:
            return [self.experts[name] for name in names]
        except KeyError as error:
            raise ValueError(f"Unknown expert ID {error.args[0]!r}") from None

    @staticmethod
    def _layer_biases(model):
        biases = model.metadata.get("layer_biases")
        if biases is None:
            biases = [model.metadata["layer_bias"]] * (len(model.layers) - 1)
        biases = np.asarray(biases, dtype=float)
        if biases.shape != (len(model.layers) - 1,) or not np.isfinite(biases).all():
            raise ValueError("Invalid expert layer biases")
        return biases

    def _stimulation(self, frame, selected):
        stimulation = []
        for model in selected:
            encoded = ((model.encode(frame) - model.mean) / model.scale)[0]
            stimulation.append((model.layers[0],
                                model.metadata["input_bias"]
                                + model.metadata["input_gain"] * encoded))
            biases = self._layer_biases(model)
            stimulation.extend((layer, bias) for layer, bias in
                               zip(model.layers[1:-1], biases[:-1]))
        accepted = next(iter(self.experts.values()))
        output_bias = self._layer_biases(accepted)[-1]
        stimulation.append((self.outputs, output_bias + self.output_current))
        if self.inactive_inhibition < 0:
            selected_ids = {id(model) for model in selected}
            for name, model in self.experts.items():
                if id(model) not in selected_ids:
                    nodes = self.exclusive_nonoutput_nodes[name]
                    if len(nodes):
                        stimulation.append((nodes, self.inactive_inhibition))
        return stimulation

    def gating_report(self):
        return {
            "mode": ("inactive_expert_exclusive_node_inhibition"
                     if self.inactive_inhibition < 0 else "none"),
            "inhibition_current": self.inactive_inhibition,
            "sets": {name: {
                "nodes": int(len(nodes)),
                "node_ids_sha256": array_sha256(self.brain.ids[nodes]),
                "excludes_outputs": not np.isin(nodes, self.outputs).any(),
                "exclusive_across_experts": all(
                    not np.isin(nodes, other).any()
                    for other_name, other in self.exclusive_nonoutput_nodes.items()
                    if other_name != name),
            } for name, nodes in self.exclusive_nonoutput_nodes.items()},
            "selection_changes_weights": False,
        }

    def observe(self, frame, *, active_experts, timing_nodes=None):
        selected = self._selected(active_experts)
        self.brain.reset()
        self._install()
        stimulation = self._stimulation(frame, selected)
        if timing_nodes is None:
            counts, _ = self.brain.step(np.zeros(len(self.brain.retina)), 100,
                                        learning=False, lamina_bias=0,
                                        stimulation=stimulation)
            self._assert_immutable()
            return counts
        timing_nodes = np.asarray(timing_nodes, np.int64)
        if (timing_nodes.ndim != 1 or len(np.unique(timing_nodes)) != len(timing_nodes)
                or np.any(timing_nodes < 0) or np.any(timing_nodes >= self.brain.n)):
            raise ValueError("Unique in-range timing nodes required")
        selected_nodes = np.zeros(self.brain.n, bool); selected_nodes[timing_nodes] = True
        counts = np.zeros(self.brain.n, np.int32)
        events = set(); delay = round(1.8 / self.brain.dt); slots = len(self.brain.queue_count)
        for _ in range(100):
            chunk, _ = self.brain.step(np.zeros(len(self.brain.retina)), 1,
                                       learning=False, lamina_bias=0,
                                       stimulation=stimulation)
            counts += chunk
            for slot, size in enumerate(self.brain.queue_count):
                pending = self.brain.queue[slot, :size]
                tick = self.brain.cursor + (slot - self.brain.cursor) % slots - delay
                events.update((int(tick), int(node))
                              for node in pending[selected_nodes[pending]])
        self.timed_events = np.asarray(sorted(events), np.int64).reshape(-1, 2)
        captured = np.bincount(self.timed_events[:, 1], minlength=self.brain.n)
        if not np.array_equal(captured[timing_nodes], counts[timing_nodes]):
            raise RuntimeError("Timing capture missed or duplicated spikes")
        self.brain.counts[:] = counts
        self._assert_immutable()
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


def run(args):
    additions = list(zip(args.add_checkpoint, args.add_manifest))
    report = build_composite(args.accepted_checkpoint, args.accepted_manifest,
                             additions, args.out)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accepted-checkpoint", type=Path, required=True)
    parser.add_argument("--accepted-manifest", type=Path, required=True)
    parser.add_argument("--add-checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--add-manifest", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parsed = parser.parse_args()
    if len(parsed.add_checkpoint) != len(parsed.add_manifest):
        parser.error("Each --add-checkpoint requires one --add-manifest")
    run(parsed)
