"""Fixed-overlay native runtime for oracle-gated private relay banks.

Every expert encoder is active on the current image.  Routing changes only the
external currents applied to hash-pinned private relay neurons.  The complete
physical synapse overlay is reinstalled after every neural reset and is never
selected, swapped, or rewritten at inference time.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from flywirehead.neural.brain import MemoryBrain
from flywirehead.neural.common import GRAPH
from research.anatomical_experts import array_hash
from research.neural_action_interface import UNIVERSAL, decode
from research.connectome_graph_policy import ConnectomeGraphPolicy
from research.semidisjoint_native_composite import (
    PHYSICAL_KEYS,
    SCHEMA as DENSE_COMPOSITE_SCHEMA,
    _model_from_namespace,
    _namespace,
    array_sha256,
    sha256,
)
from research.semidisjoint_native import _edge_mapping


RELAY_MANIFEST_SCHEMA = "arcfly-private-relay-banks-v1"
RELAY_COMPOSITE_SCHEMA = "arcfly-private-relay-composite-v1"


def _integer_vector(value, name, *, unique=True):
    result = np.asarray(value)
    if (result.ndim != 1 or result.dtype.kind not in "iu"
            or np.any(result < 0)
            or (unique and len(np.unique(result)) != len(result))):
        raise ValueError(f"{name} must be a unique nonnegative integer vector")
    return result.astype(np.int64, copy=False)


def _manifest_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def validate_relay_manifest(manifest, brain, *, graph_sha256=None):
    """Validate and canonicalize the physical private-relay declaration."""
    if not isinstance(manifest, dict) or manifest.get("schema") != RELAY_MANIFEST_SCHEMA:
        raise ValueError("Private relay-bank manifest v1 required")
    if (manifest.get("action_interface") != UNIVERSAL
            or not isinstance(manifest.get("graph_sha256"), str)):
        raise ValueError("Relay manifest graph and universal action interface required")
    if graph_sha256 is not None and manifest["graph_sha256"] != graph_sha256:
        raise ValueError("Relay manifest graph identity mismatch")
    output_ids = _integer_vector(manifest.get("output_neuron_ids", []),
                                 "output_neuron_ids")
    if len(output_ids) != 135 or array_hash(output_ids) != manifest.get(
            "output_neuron_ids_sha256"):
        raise ValueError("Relay output identity hash mismatch")
    output_indices = np.searchsorted(brain.ids, output_ids)
    if (np.any(output_indices >= len(brain.ids))
            or not np.array_equal(brain.ids[output_indices], output_ids)):
        # Graph IDs are normally sorted, but keep a correct fallback for tests
        # and future graph encodings.
        lookup = {int(identity): index for index, identity in enumerate(brain.ids)}
        try:
            output_indices = np.asarray([lookup[int(x)] for x in output_ids], np.int64)
        except KeyError as error:
            raise ValueError("Relay output neuron is absent from graph") from error

    records = []
    expert_ids = set(); game_ids = set(); relay_union = set(); edge_union = set()
    private_edge_union = set()
    for raw in manifest.get("experts", []):
        if not isinstance(raw, dict):
            raise ValueError("Invalid relay expert record")
        expert_id, game_id = raw.get("expert_id"), raw.get("game_id")
        if (not isinstance(expert_id, str) or not expert_id or expert_id in expert_ids
                or not isinstance(game_id, str) or not game_id or game_id in game_ids):
            raise ValueError("Relay expert and game identities must be unique")
        nodes = _integer_vector(raw.get("relay_node_ids", []), "relay_node_ids")
        edge_key = ("relay_output_edge_ids" if "relay_output_edge_ids" in raw
                    else "relay_to_output_edge_ids")
        edges = _integer_vector(raw.get(edge_key, []), "relay_output_edge_ids")
        if not len(nodes) or not len(edges):
            raise ValueError("Every expert requires relay nodes and motor edges")
        if (array_hash(nodes) != raw.get("relay_node_ids_sha256")
                or array_hash(edges) != raw.get(
                    "relay_output_edge_ids_sha256",
                    raw.get("relay_to_output_edge_ids_sha256"))):
            raise ValueError("Relay node or edge identity hash mismatch")
        if np.any(edges >= len(brain.post)):
            raise ValueError("Relay motor edge is outside graph")
        sources = np.searchsorted(brain.ptr, edges, side="right") - 1
        targets = brain.post[edges]
        source_ids, target_ids = brain.ids[sources], brain.ids[targets]
        modulation_mask = getattr(brain, "modulation_mask",
                                  np.zeros(brain.n, dtype=bool))
        if modulation_mask[sources].any():
            raise ValueError("Relay motor sources must use the fast synapse pathway")
        declared_sources = raw.get("relay_output_source_ids")
        declared_targets = raw.get("relay_output_target_ids")
        if declared_sources is not None and not np.array_equal(
                source_ids, np.asarray(declared_sources)):
            raise ValueError("Relay motor source identity mismatch")
        if declared_targets is not None and not np.array_equal(
                target_ids, np.asarray(declared_targets)):
            raise ValueError("Relay motor target identity mismatch")
        if not np.isin(source_ids, nodes).all() or not np.isin(target_ids, output_ids).all():
            raise ValueError("Relay motor edges must connect declared relays to outputs")
        gate = raw.get("gate_currents")
        if (not isinstance(gate, dict) or set(gate) != {"active", "inactive"}
                or any(type(gate[key]) not in (int, float) or
                       not np.isfinite(gate[key]) for key in gate)
                or gate["active"] <= gate["inactive"]):
            raise ValueError("Finite ordered active/inactive relay gate currents required")
        if relay_union & set(map(int, nodes)) or private_edge_union & set(map(int, edges)):
            raise ValueError("Private relay banks and motor edges must be disjoint")
        relay_union.update(map(int, nodes)); edge_union.update(map(int, edges))
        private_edge_union.update(map(int, edges))
        expert_ids.add(expert_id); game_ids.add(game_id)
        record = dict(raw)
        record["relay_node_ids"] = nodes
        record["relay_output_edge_ids"] = edges
        record["relay_output_source_ids"] = source_ids
        record["relay_output_target_ids"] = target_ids
        input_keys = ("relay_input_edge_ids", "relay_input_source_ids",
                      "relay_input_target_ids", "relay_input_edge_ids_sha256")
        present = [key in raw for key in input_keys]
        if any(present):
            if not all(present):
                raise ValueError("Incomplete relay-input anatomy")
            input_edges = _integer_vector(raw[input_keys[0]], "relay_input_edge_ids")
            if (np.any(input_edges >= len(brain.post))
                    or array_hash(input_edges) != raw[input_keys[3]]):
                raise ValueError("Relay-input edge identity hash mismatch")
            input_sources = np.searchsorted(brain.ptr, input_edges, side="right") - 1
            input_targets = brain.post[input_edges]
            source_identity = brain.ids[input_sources]
            target_identity = brain.ids[input_targets]
            if (not np.array_equal(source_identity, np.asarray(raw[input_keys[1]]))
                    or not np.array_equal(target_identity, np.asarray(raw[input_keys[2]]))
                    or not np.isin(target_identity, nodes).all()
                    or private_edge_union & set(map(int, input_edges))):
                raise ValueError("Relay-input anatomy or private ownership mismatch")
            private_edge_union.update(map(int, input_edges))
            record.update(relay_input_edge_ids=input_edges,
                          relay_input_source_ids=source_identity,
                          relay_input_target_ids=target_identity)
        records.append(record)
    if len(records) < 2:
        raise ValueError("At least two private relay experts are required")
    learned = manifest.get("learned_motor_edge_ids")
    if learned is not None:
        learned = _integer_vector(learned, "learned_motor_edge_ids")
        if set(map(int, learned)) != edge_union:
            raise ValueError("Learned motor edges must equal the relay-edge union")
    return {
        "raw": manifest, "experts": records, "outputs": output_indices,
        "output_ids": output_ids, "relay_node_ids": np.asarray(sorted(relay_union), np.int64),
        "relay_edges": np.asarray(sorted(edge_union), np.int64),
    }


def _load_npz(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def build_relay_composite(base_composite, relay_manifest, candidates, out,
                          *, brain=None, graph_sha256=None):
    """Build one immutable overlay from namespaced encoders and relay candidates.

    ``candidates`` maps each expert ID to a current native checkpoint.  Only
    that expert's declared relay-to-output weights, plus optional declared
    relay-input overlays, are adopted.  Every other direct motor edge is reset
    to the graph baseline.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    base_path = Path(base_composite)
    arrays = _load_npz(base_path)
    if "metadata" not in arrays:
        raise ValueError("Base composite metadata missing")
    base_metadata = json.loads(str(arrays.pop("metadata")))
    if base_metadata.get("schema") != DENSE_COMPOSITE_SCHEMA:
        raise ValueError("Namespaced semidisjoint base composite required")
    native = MemoryBrain() if brain is None else brain
    manifest_value = (json.loads(Path(relay_manifest).read_text())
                      if isinstance(relay_manifest, (str, Path)) else relay_manifest)
    validated = validate_relay_manifest(
        manifest_value, native,
        graph_sha256=graph_sha256 or base_metadata.get("graph_sha256"))
    if (base_metadata.get("graph_sha256") != manifest_value["graph_sha256"]
            or base_metadata.get("action_interface") != manifest_value["action_interface"]
            or base_metadata.get("output_neuron_ids") != validated["output_ids"].tolist()):
        raise ValueError("Base composite and relay manifest identities differ")
    base_experts = {item["expert_id"]: item for item in base_metadata.get("experts", [])}
    relay_experts = {item["expert_id"]: item for item in validated["experts"]}
    if set(base_experts) != set(relay_experts) or set(candidates) != set(relay_experts):
        raise ValueError("Base, relay manifest, and candidates must name the same experts")
    for expert_id, record in relay_experts.items():
        if base_experts[expert_id]["game_id"] != record["game_id"]:
            raise ValueError("Relay and encoder game identities differ")

    required = set(PHYSICAL_KEYS)
    for expert in base_metadata["experts"]:
        required.update(expert["namespace_keys"])
    if set(arrays) != required:
        raise ValueError("Base composite array schema differs from its metadata")
    for key, digest in base_metadata["physical_array_sha256"].items():
        if array_sha256(arrays[key]) != digest:
            raise ValueError(f"Base physical array hash mismatch: {key}")
    for expert in base_metadata["experts"]:
        for key, digest in expert["namespace_array_sha256"].items():
            if array_sha256(arrays[key]) != digest:
                raise ValueError(f"Base expert namespace hash mismatch: {key}")

    physical = {int(edge): np.float32(weight) for edge, weight in zip(
        arrays["physical_edges"], arrays["physical_weights"])}
    output_nodes = validated["outputs"]
    all_output_edges = np.flatnonzero(np.isin(native.post, output_nodes)).astype(np.int64)
    # Eliminate dense learned motor overlays before installing private banks.
    all_output_sources = np.searchsorted(native.ptr, all_output_edges, side="right") - 1
    modulation_mask = np.asarray(getattr(
        native, "modulation_mask", np.zeros(native.n, dtype=bool)), dtype=bool)
    fast_output_edges = all_output_edges[~modulation_mask[all_output_sources]]
    for edge in fast_output_edges:
        physical[int(edge)] = np.float32(0)

    candidate_records = []
    relay_input_owner = {}
    optional_groups = [
        ("native_relay_input_edges", "native_relay_input_weights",
         "native_relay_input_source_ids", "native_relay_input_target_ids"),
        ("relay_input_edges", "relay_input_weights",
         "relay_input_source_ids", "relay_input_target_ids"),
    ]
    for expert_id in sorted(candidates):
        path = Path(candidates[expert_id]); candidate = _load_npz(path)
        if "metadata" not in candidate:
            raise ValueError("Relay candidate metadata missing")
        metadata = json.loads(str(candidate["metadata"]))
        record = relay_experts[expert_id]
        if (metadata.get("kind") != "native-spiking-transfer-candidate-v1"
                or metadata.get("game") != record["game_id"]
                or metadata.get("action_interface") != UNIVERSAL):
            raise ValueError("Relay candidate identity mismatch")
        edges = _integer_vector(candidate.get("native_output_edges", []),
                                "native_output_edges")
        weights = np.asarray(candidate.get("native_output_weights", []))
        if weights.shape != edges.shape or weights.dtype.kind != "f" or not np.isfinite(weights).all():
            raise ValueError("Invalid relay candidate motor weights")
        lookup = {int(edge): np.float32(weight) for edge, weight in zip(edges, weights)}
        try:
            owned_weights = np.asarray([lookup[int(edge)] for edge in
                                        record["relay_output_edge_ids"]], np.float32)
        except KeyError as error:
            raise ValueError("Candidate omits an owned relay motor edge") from error
        for edge, weight in zip(record["relay_output_edge_ids"], owned_weights):
            physical[int(edge)] = weight

        adopted_inputs = []
        for keys in optional_groups:
            present = [key in candidate for key in keys]
            if not any(present):
                continue
            if not all(present):
                raise ValueError("Incomplete relay-input overlay")
            input_edges = _integer_vector(candidate[keys[0]], keys[0])
            input_weights = np.asarray(candidate[keys[1]])
            if (input_weights.shape != input_edges.shape or input_weights.dtype.kind != "f"
                    or not np.isfinite(input_weights).all() or np.any(input_edges >= len(native.post))):
                raise ValueError("Invalid relay-input overlay")
            sources = np.searchsorted(native.ptr, input_edges, side="right") - 1
            targets = native.post[input_edges]
            if (not np.array_equal(native.ids[sources], candidate[keys[2]])
                    or not np.array_equal(native.ids[targets], candidate[keys[3]])
                    or not np.isin(native.ids[targets], record["relay_node_ids"]).all()):
                raise ValueError("Relay-input anatomical identity mismatch")
            for edge, weight in zip(input_edges, input_weights):
                owner = relay_input_owner.setdefault(int(edge), expert_id)
                if owner != expert_id:
                    raise ValueError("Private relay-input edge is shared")
                physical[int(edge)] = np.float32(weight)
            adopted_inputs.extend(map(int, input_edges))
            break
        candidate_records.append({
            "expert_id": expert_id, "checkpoint_path": str(path.resolve()),
            "checkpoint_sha256": sha256(path),
            "relay_output_weights_sha256": array_sha256(owned_weights),
            "relay_input_edges": adopted_inputs,
            "relay_input_edge_ids_sha256": array_hash(adopted_inputs),
        })

    physical_edges = np.asarray(sorted(physical), np.int64)
    physical_weights = np.asarray([physical[int(edge)] for edge in physical_edges], np.float32)
    sources = np.searchsorted(native.ptr, physical_edges, side="right") - 1
    targets = native.post[physical_edges]
    result = {key: value for key, value in arrays.items() if key not in PHYSICAL_KEYS}
    result.update(
        physical_edges=physical_edges, physical_weights=physical_weights,
        physical_source_ids=native.ids[sources], physical_target_ids=native.ids[targets],
        physical_output_current=np.zeros(135, np.float32),
    )
    metadata = {
        "schema": RELAY_COMPOSITE_SCHEMA,
        "scope": ("One fixed physical overlay; all current-image expert encoders remain "
                  "active and routing changes declared relay currents only."),
        "graph_sha256": manifest_value["graph_sha256"],
        "action_interface": UNIVERSAL,
        "output_neuron_ids": validated["output_ids"].tolist(),
        "selection_changes_weights": False,
        "full_overlay_reinstalled_after_reset": True,
        "learned_direct_motor_edges_are_relays_only": True,
        "relay_manifest": manifest_value,
        "relay_manifest_sha256": _manifest_hash(manifest_value),
        "source_composite_path": str(base_path.resolve()),
        "source_composite_sha256": sha256(base_path),
        "experts": base_metadata["experts"],
        "candidates": candidate_records,
        "physical_edge_count": int(len(physical_edges)),
        "physical_array_sha256": {key: array_sha256(result[key]) for key in PHYSICAL_KEYS},
    }
    result["metadata"] = np.array(json.dumps(metadata, sort_keys=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **result)
    return {**metadata, "checkpoint": str(out.resolve()), "checkpoint_sha256": sha256(out)}


def build_relay_composite_from_candidates(relay_manifest, candidates, out, *,
                                          brain=None, graph_sha256=None):
    """Materialize relay-native checkpoints into one namespaced fixed overlay.

    Unlike :func:`build_relay_composite`, this path does not inherit the
    rejected dense-motor composite.  Each input checkpoint must already use its
    allocated relay as the final hidden layer.  Its encoder, hidden overlays,
    and owned relay motor weights are installed together.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    native = MemoryBrain() if brain is None else brain
    manifest_value = (json.loads(Path(relay_manifest).read_text())
                      if isinstance(relay_manifest, (str, Path)) else relay_manifest)
    validated = validate_relay_manifest(manifest_value, native,
                                        graph_sha256=graph_sha256)
    records = {item["expert_id"]: item for item in validated["experts"]}
    if set(candidates) != set(records):
        raise ValueError("Exactly one native checkpoint per relay expert is required")
    physical = {}
    physical_owner = {}
    result = {}
    experts = []
    candidate_records = []
    pending_motor = {}

    def assign(edges, weights, owner):
        for edge, weight in zip(edges, weights):
            edge = int(edge); value = np.float32(weight)
            if edge in physical and physical[edge].tobytes() != value.tobytes():
                raise ValueError(f"Conflicting fixed overlay edge {edge}")
            physical[edge] = value
            owners = physical_owner.setdefault(edge, [])
            if owner not in owners:
                owners.append(owner)

    for index, expert_id in enumerate(item["expert_id"] for item in validated["experts"]):
        path = Path(candidates[expert_id]); arrays = _load_npz(path)
        model = ConnectomeGraphPolicy.load(path)
        record = records[expert_id]
        if (model.metadata.get("kind") != "native-spiking-transfer-candidate-v1"
                or model.metadata.get("game") != record["game_id"]
                or model.metadata.get("graph_sha256") != manifest_value["graph_sha256"]
                or model.metadata.get("action_interface") != UNIVERSAL
                or model.metadata.get("native_readout") != "first_spike"):
            raise ValueError("Compatible relay-native candidate required")
        bank = model.metadata.get("private_relay_bank", {})
        if bank.get("expert_id") != expert_id:
            raise ValueError("Native checkpoint is not the declared relay expert")
        if not np.array_equal(native.ids[model.layers[-1]], validated["output_ids"]):
            raise ValueError("Relay candidate output identities differ")
        relay_indices = model.layers[-2]
        if not np.array_equal(np.sort(native.ids[relay_indices]),
                              np.sort(record["relay_node_ids"])):
            raise ValueError("Candidate final hidden layer is not its relay bank")
        mapping = _edge_mapping(native, model)
        structural_edges = np.asarray([item[0] for item in mapping], np.int64)
        structural_weights = np.asarray([
            model.weights[layer][row, col] for _, layer, row, col in mapping
        ], np.float32)
        structural_targets = native.post[structural_edges]
        structural_motor = structural_edges[np.isin(structural_targets, validated["outputs"])]
        if set(map(int, structural_motor)) != set(map(int, record["relay_output_edge_ids"])):
            raise ValueError("Candidate direct motor structure is not exactly its relay bank")
        # Install all encoder and relay-input structure.  Motor weights below
        # are sourced from the exact-native overlay rather than ReLU matrices.
        nonmotor = ~np.isin(structural_targets, validated["outputs"])
        assign(structural_edges[nonmotor], structural_weights[nonmotor], expert_id)

        required = ("native_output_edges", "native_output_weights",
                    "native_output_current", "native_output_source_ids",
                    "native_output_target_ids")
        if not all(key in arrays for key in required):
            raise ValueError("Relay candidate lacks complete native motor overlay")
        output_edges = _integer_vector(arrays[required[0]], "native_output_edges")
        output_weights = np.asarray(arrays[required[1]])
        output_current = np.asarray(arrays[required[2]])
        if (output_weights.shape != output_edges.shape or output_weights.dtype.kind != "f"
                or not np.isfinite(output_weights).all()
                or output_current.shape != (135,) or np.any(output_current != 0)):
            raise ValueError("Relay candidates require finite weights and zero motor current")
        pre = np.searchsorted(native.ptr, output_edges, side="right") - 1
        post = native.post[output_edges]
        if (not np.array_equal(native.ids[pre], arrays[required[3]])
                or not np.array_equal(native.ids[post], arrays[required[4]])):
            raise ValueError("Relay candidate motor anatomy mismatch")
        lookup = {int(edge): np.float32(weight)
                  for edge, weight in zip(output_edges, output_weights)}
        try:
            owned_weights = np.asarray([lookup[int(edge)]
                                        for edge in record["relay_output_edge_ids"]], np.float32)
        except KeyError as error:
            raise ValueError("Relay candidate omits an owned motor edge") from error
        for edge, weight in zip(record["relay_output_edge_ids"], owned_weights):
            edge = int(edge)
            if edge in pending_motor:
                raise ValueError("Private relay motor edge has multiple owners")
            pending_motor[edge] = (np.float32(weight), expert_id)

        hidden_keys = ("native_hidden_edges", "native_hidden_weights",
                       "native_hidden_source_ids", "native_hidden_target_ids")
        present = [key in arrays for key in hidden_keys]
        if any(present):
            if not all(present):
                raise ValueError("Incomplete native hidden overlay")
            hidden_edges = _integer_vector(arrays[hidden_keys[0]], "native_hidden_edges")
            hidden_weights = np.asarray(arrays[hidden_keys[1]])
            hidden_pre = np.searchsorted(native.ptr, hidden_edges, side="right") - 1
            hidden_post = native.post[hidden_edges]
            if (hidden_weights.shape != hidden_edges.shape
                    or hidden_weights.dtype.kind != "f"
                    or not np.isfinite(hidden_weights).all()
                    or not np.array_equal(native.ids[hidden_pre], arrays[hidden_keys[2]])
                    or not np.array_equal(native.ids[hidden_post], arrays[hidden_keys[3]])
                    or np.isin(hidden_post, validated["outputs"]).any()):
                raise ValueError("Invalid native hidden relay overlay")
            assign(hidden_edges, hidden_weights, expert_id)

        prefix = f"e{index}"
        namespaced = _namespace(arrays, prefix)
        result.update(namespaced)
        expert_meta = {
            "namespace": prefix, "expert_id": expert_id,
            "game_id": record["game_id"], "accepted_frozen": index == 0,
            "checkpoint_path": str(path.resolve()),
            "checkpoint_sha256": sha256(path),
            "namespace_keys": sorted(namespaced),
            "namespace_array_sha256": {
                key: array_sha256(value) for key, value in namespaced.items()
            },
        }
        experts.append(expert_meta)
        candidate_records.append({
            "expert_id": expert_id, "checkpoint_path": str(path.resolve()),
            "checkpoint_sha256": sha256(path),
            "relay_output_weights_sha256": array_sha256(owned_weights),
        })

    # Silence every fast direct motor pathway in the fixed overlay, then enable
    # only the declared private relay inputs.  This includes recurrent output
    # feedback: the motor boundary is complete rather than a sparse patch over
    # an uncontrolled baseline.
    all_output_edges = np.flatnonzero(np.isin(native.post, validated["outputs"])).astype(np.int64)
    all_output_sources = np.searchsorted(native.ptr, all_output_edges, side="right") - 1
    modulation_mask = np.asarray(getattr(
        native, "modulation_mask", np.zeros(native.n, dtype=bool)), dtype=bool)
    for edge in all_output_edges[~modulation_mask[all_output_sources]]:
        physical[int(edge)] = np.float32(0)
        physical_owner[int(edge)] = ["frozen_nonrelay_motor_zero"]
    for edge, (weight, owner) in pending_motor.items():
        physical[edge] = weight
        physical_owner[edge] = [owner]

    # Cross-expert edge overlap is allowed only for byte-identical frozen
    # encoder infrastructure; private relay input/output edges cannot overlap.
    private_relay_edges = set()
    for record in records.values():
        declared = set(map(int, record["relay_output_edge_ids"]))
        declared.update(map(int, record.get("relay_input_edge_ids", [])))
        if private_relay_edges & declared:
            raise ValueError("Private relay input/output edges overlap")
        private_relay_edges.update(declared)
    if any(len(physical_owner.get(edge, [])) != 1 for edge in private_relay_edges):
        raise ValueError("Private relay edge has multiple checkpoint owners")

    physical_edges = np.asarray(sorted(physical), np.int64)
    physical_weights = np.asarray([physical[int(edge)] for edge in physical_edges], np.float32)
    pre = np.searchsorted(native.ptr, physical_edges, side="right") - 1
    post = native.post[physical_edges]
    result.update(
        physical_edges=physical_edges, physical_weights=physical_weights,
        physical_source_ids=native.ids[pre], physical_target_ids=native.ids[post],
        physical_output_current=np.zeros(135, np.float32),
    )
    metadata = {
        "schema": RELAY_COMPOSITE_SCHEMA,
        "scope": ("One fixed physical overlay built directly from private-relay "
                  "native expert checkpoints; routing changes relay currents only."),
        "graph_sha256": manifest_value["graph_sha256"],
        "action_interface": UNIVERSAL,
        "output_neuron_ids": validated["output_ids"].tolist(),
        "selection_changes_weights": False,
        "full_overlay_reinstalled_after_reset": True,
        "learned_direct_motor_edges_are_relays_only": True,
        "relay_manifest": manifest_value,
        "relay_manifest_sha256": _manifest_hash(manifest_value),
        "experts": experts, "candidates": candidate_records,
        "physical_edge_count": int(len(physical_edges)),
        "physical_array_sha256": {key: array_sha256(result[key]) for key in PHYSICAL_KEYS},
    }
    result["metadata"] = np.array(json.dumps(metadata, sort_keys=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **result)
    return {**metadata, "checkpoint": str(out.resolve()), "checkpoint_sha256": sha256(out)}


class PrivateRelayNative:
    """Execute one fixed physical overlay under relay-current interventions."""

    def __init__(self, checkpoint, *, brain=None, graph_sha256=None):
        self.checkpoint = Path(checkpoint)
        self.checkpoint_sha256 = sha256(self.checkpoint)
        arrays = _load_npz(self.checkpoint)
        if "metadata" not in arrays:
            raise ValueError("Relay composite metadata missing")
        self.metadata = json.loads(str(arrays.pop("metadata")))
        if (self.metadata.get("schema") != RELAY_COMPOSITE_SCHEMA
                or self.metadata.get("selection_changes_weights") is not False
                or self.metadata.get("full_overlay_reinstalled_after_reset") is not True
                or self.metadata.get("learned_direct_motor_edges_are_relays_only") is not True):
            raise ValueError("Invalid private-relay composite claims")
        self.brain = MemoryBrain() if brain is None else brain
        self.brain.weights_frozen = True
        if graph_sha256 is not None and self.metadata["graph_sha256"] != graph_sha256:
            raise ValueError("Relay composite graph identity mismatch")
        if brain is None and sha256(GRAPH) != self.metadata["graph_sha256"]:
            raise ValueError("Installed graph does not match relay composite")
        validated = validate_relay_manifest(
            self.metadata["relay_manifest"], self.brain,
            graph_sha256=self.metadata["graph_sha256"])
        if _manifest_hash(self.metadata["relay_manifest"]) != self.metadata["relay_manifest_sha256"]:
            raise ValueError("Embedded relay manifest hash mismatch")
        expected = set(PHYSICAL_KEYS)
        for expert in self.metadata.get("experts", []):
            expected.update(expert["namespace_keys"])
        if set(arrays) != expected:
            raise ValueError("Relay composite arrays differ from metadata")
        for key, digest in self.metadata["physical_array_sha256"].items():
            if array_sha256(arrays[key]) != digest:
                raise ValueError(f"Relay physical array hash mismatch: {key}")
        for expert in self.metadata["experts"]:
            for key, digest in expert["namespace_array_sha256"].items():
                if array_sha256(arrays[key]) != digest:
                    raise ValueError(f"Relay expert namespace hash mismatch: {key}")
        self.physical_edges = _integer_vector(arrays["physical_edges"], "physical_edges")
        self.physical_weights = np.asarray(arrays["physical_weights"])
        if (self.physical_weights.shape != self.physical_edges.shape
                or self.physical_weights.dtype.kind != "f"
                or not np.isfinite(self.physical_weights).all()
                or np.any(self.physical_edges >= len(self.brain.post))):
            raise ValueError("Invalid fixed physical overlay")
        sources = np.searchsorted(self.brain.ptr, self.physical_edges, side="right") - 1
        targets = self.brain.post[self.physical_edges]
        if (not np.array_equal(self.brain.ids[sources], arrays["physical_source_ids"])
                or not np.array_equal(self.brain.ids[targets], arrays["physical_target_ids"])):
            raise ValueError("Fixed overlay anatomical identity mismatch")
        output_current = np.asarray(arrays["physical_output_current"])
        if output_current.shape != (135,) or np.any(output_current != 0):
            raise ValueError("Private relay outputs cannot use learned external motor current")
        self.outputs = validated["outputs"]
        self.output_ids = validated["output_ids"]
        self.interface = UNIVERSAL
        self.relay_records = {item["expert_id"]: item for item in validated["experts"]}
        self.game_to_expert = {item["game_id"]: item["expert_id"]
                               for item in validated["experts"]}
        metadata_experts = {item["expert_id"]: item for item in self.metadata["experts"]}
        if set(metadata_experts) != set(self.relay_records):
            raise ValueError("Encoder and relay expert identities differ")
        self.experts = {}
        for expert_id, record in metadata_experts.items():
            model = _model_from_namespace(arrays, record["namespace"], record["namespace_keys"])
            if (model.metadata.get("game") != self.relay_records[expert_id]["game_id"]
                    or model.metadata.get("action_interface") != UNIVERSAL
                    or not np.array_equal(model.layers[-1], self.outputs)):
                raise ValueError("Namespaced relay encoder identity mismatch")
            self.experts[expert_id] = model

        nonoutput = {name: set(map(int, np.concatenate(model.layers[:-1])))
                     for name, model in self.experts.items()}
        shared = set.intersection(*nonoutput.values())
        self.diagnostic_populations = {
            f"{name}:exclusive_nonoutput": np.asarray(
                sorted(nodes - set().union(*(other_nodes for other, other_nodes
                                             in nonoutput.items() if other != name))),
                np.int64)
            for name, nodes in nonoutput.items()
        }
        self.diagnostic_populations["shared_nonoutput"] = np.asarray(
            sorted(shared), np.int64)
        # The complete fast motor boundary must be present. Normally only
        # declared relay edges may be nonzero; an explicitly audited variant
        # may restore original fast inputs to two terminal motor heads.
        direct_mask = np.isin(targets, self.outputs)
        direct_edges = self.physical_edges[direct_mask]
        direct_sources = sources[direct_mask]
        modulation_mask = np.asarray(getattr(
            self.brain, "modulation_mask", np.zeros(self.brain.n, dtype=bool)),
            dtype=bool)
        fast_direct = direct_edges[~modulation_mask[direct_sources]]
        all_fast_direct = np.flatnonzero(np.isin(self.brain.post, self.outputs))
        all_fast_sources = np.searchsorted(self.brain.ptr, all_fast_direct,
                                           side="right") - 1
        all_fast_direct = all_fast_direct[~modulation_mask[all_fast_sources]]
        if set(map(int, fast_direct)) != set(map(int, all_fast_direct)):
            raise ValueError("Fixed overlay does not cover the complete fast motor boundary")
        relay_set = set(map(int, validated["relay_edges"]))
        nonrelay_edge_set = set(map(int, all_fast_direct)) - relay_set
        nonrelay_positions = [index for index, edge in enumerate(self.physical_edges)
                              if int(edge) in nonrelay_edge_set]
        restored = self.metadata.get("continuous_terminal_pair_restoration")
        nonrelay_active = np.asarray(nonrelay_positions, np.int64)[
            self.physical_weights[nonrelay_positions] != 0]
        if restored is None:
            if len(nonrelay_active):
                raise ValueError("Nonrelay direct motor input is not silent")
        else:
            coordinate = restored.get("target_coordinate")
            counts = restored.get("restored_edges_per_head")
            declared = np.asarray(restored.get("restored_edge_ids", []), dtype=np.int64)
            if (not isinstance(coordinate, list) or len(coordinate) != 2
                    or any(type(value) is not int or not 0 <= value < 64
                           for value in coordinate)
                    or not isinstance(counts, list) or len(counts) != 2
                    or len(declared) != sum(counts)
                    or np.any(declared < 0)
                    or np.any(declared >= len(self.brain.post))
                    or np.any(np.diff(declared) <= 0)):
                raise ValueError("Invalid declared terminal-pair restoration")
            allowed = self.outputs[[7 + coordinate[0], 71 + coordinate[1]]]
            locations = np.searchsorted(self.physical_edges, declared)
            declared_sources = np.searchsorted(self.brain.ptr, declared, side="right") - 1
            if (np.any(locations >= len(self.physical_edges))
                    or not np.array_equal(self.physical_edges[locations], declared)
                    or np.any(modulation_mask[declared_sources])
                    or np.any(self.physical_weights[locations] == 0)
                    or not np.isin(self.physical_edges[nonrelay_active], declared).all()
                    or [int(np.count_nonzero(self.brain.post[declared] == node))
                        for node in allowed] != counts
                    or not np.isin(self.brain.post[declared], allowed).all()
                    or not np.array_equal(self.physical_weights[locations],
                                          self.brain.weight[declared])):
                raise ValueError("Terminal restoration differs from signed native anatomy")
        self.relay_node_indices = {}
        identity_lookup = {int(identity): index for index, identity in enumerate(self.brain.ids)}
        for expert_id, record in self.relay_records.items():
            try:
                nodes = np.asarray([identity_lookup[int(identity)]
                                    for identity in record["relay_node_ids"]], np.int64)
            except KeyError as error:
                raise ValueError("Relay neuron is absent from graph") from error
            nodes.flags.writeable = False
            self.relay_node_indices[expert_id] = nodes
        for name, nodes in self.relay_node_indices.items():
            self.diagnostic_populations[f"{name}:relay"] = nodes
        for nodes in self.diagnostic_populations.values():
            nodes.flags.writeable = False
        self.physical_edges.flags.writeable = False
        self.physical_weights.flags.writeable = False
        self.outputs.flags.writeable = False
        self.timed_events = np.empty((0, 2), np.int64)
        self.population_bins = []
        self.last_route = None

    def _install(self):
        self.brain.weight[self.physical_edges] = self.physical_weights
        self.brain.weights_frozen = True

    def _assert_immutable(self):
        if not np.array_equal(self.brain.weight[self.physical_edges], self.physical_weights):
            raise RuntimeError("Fixed private-relay overlay changed during inference")

    def resolve_route(self, mode, *, game_id=None, selected_expert=None):
        names = list(self.experts)
        if mode == "both_off":
            active = []
        elif mode == "all_active":
            active = names
        elif mode == "selected":
            if selected_expert not in self.experts:
                raise ValueError("Selected routing requires a known expert")
            active = [selected_expert]
        elif mode in ("oracle_game_id", "swapped_oracle"):
            if game_id not in self.game_to_expert:
                raise ValueError("Oracle routing requires a known exact game ID")
            intended = self.game_to_expert[game_id]
            if mode == "oracle_game_id":
                active = [intended]
            else:
                index = names.index(intended)
                active = [names[(index + 1) % len(names)]]
        else:
            raise ValueError("Unknown private-relay routing mode")
        return tuple(active)

    @staticmethod
    def _layer_biases(model):
        biases = model.metadata.get("layer_biases")
        if biases is None:
            biases = [model.metadata["layer_bias"]] * (len(model.layers) - 1)
        biases = np.asarray(biases, float)
        if biases.shape != (len(model.layers) - 1,) or not np.isfinite(biases).all():
            raise ValueError("Invalid encoder layer biases")
        return biases

    def _stimulation(self, frame, active):
        stimulation = []
        relay_union = np.concatenate(list(self.relay_node_indices.values()))
        for model in self.experts.values():
            encoded = ((model.encode(frame) - model.mean) / model.scale)[0]
            stimulation.append((model.layers[0],
                                model.metadata["input_bias"]
                                + model.metadata["input_gain"] * encoded))
            biases = self._layer_biases(model)
            for layer, bias in zip(model.layers[1:-1], biases[:-1]):
                nodes = layer[~np.isin(layer, relay_union)]
                if len(nodes):
                    stimulation.append((nodes, bias))
        # Output bias is shared and fixed; all routing-dependent currents touch
        # only declared private relay neurons.
        first = next(iter(self.experts.values()))
        stimulation.append((self.outputs, self._layer_biases(first)[-1]))
        active = set(active)
        for expert_id, nodes in self.relay_node_indices.items():
            key = "active" if expert_id in active else "inactive"
            stimulation.append((nodes, self.relay_records[expert_id]["gate_currents"][key]))
        return stimulation

    def observe(self, frame, *, mode=None, game_id=None, selected_expert=None,
                active_experts=None, timing_nodes=None):
        # Compatibility boundary for exact-native recapture tools.  It still
        # resolves to relay currents and never selects weights.
        if active_experts is not None:
            if mode is not None or selected_expert is not None or game_id is not None:
                raise ValueError("Use either route mode or active_experts, not both")
            if active_experts == "all":
                mode = "all_active"
            elif isinstance(active_experts, str):
                mode, selected_expert = "selected", active_experts
            else:
                names = tuple(active_experts)
                if set(names) == set(self.experts) and len(names) == len(self.experts):
                    mode = "all_active"
                elif len(names) == 1:
                    mode, selected_expert = "selected", names[0]
                else:
                    raise ValueError("Recapture selects one expert or all experts")
        if mode is None:
            raise ValueError("A private-relay routing mode is required")
        active = self.resolve_route(mode, game_id=game_id,
                                    selected_expert=selected_expert)
        self.last_route = {"mode": mode, "active_experts": list(active),
                           "game_id_used_by_gate": game_id if "oracle" in mode else None}
        self.brain.reset()
        self._install()
        stimulation = self._stimulation(frame, active)
        darkness = np.zeros(len(self.brain.retina))
        if timing_nodes is None:
            counts, _ = self.brain.step(darkness, 100, learning=False,
                                        lamina_bias=0, stimulation=stimulation)
            self._assert_immutable()
            return counts
        timing_nodes = _integer_vector(timing_nodes, "timing_nodes")
        if np.any(timing_nodes >= self.brain.n):
            raise ValueError("Timing node outside graph")
        selected = np.zeros(self.brain.n, bool); selected[timing_nodes] = True
        counts = np.zeros(self.brain.n, np.int32)
        population_counts = np.zeros(self.brain.n, np.int32)
        population_bins = []
        events = set(); delay = round(1.8 / self.brain.dt); slots = len(self.brain.queue_count)
        for millisecond in range(100):
            chunk, _ = self.brain.step(darkness, 1, learning=False,
                                       lamina_bias=0, stimulation=stimulation)
            counts += chunk
            population_counts += chunk
            for slot, size in enumerate(self.brain.queue_count):
                pending = self.brain.queue[slot, :size]
                tick = self.brain.cursor + (slot - self.brain.cursor) % slots - delay
                events.update((int(tick), int(node))
                              for node in pending[selected[pending]])
            if (millisecond + 1) % 10 == 0:
                active = np.flatnonzero(population_counts)
                population_bins.append({'duration_ms': 10, 'indices': active.tolist(),
                                        'counts': population_counts[active].tolist()})
                population_counts.fill(0)
        self.population_bins = population_bins
        self.timed_events = np.asarray(sorted(events), np.int64).reshape(-1, 2)
        captured = np.bincount(self.timed_events[:, 1], minlength=self.brain.n)
        if not np.array_equal(captured[timing_nodes], counts[timing_nodes]):
            raise RuntimeError("Timing capture missed or duplicated spikes")
        self.brain.counts[:] = counts
        self._assert_immutable()
        return counts

    def _scores(self):
        scores = np.zeros(135)
        lookup = {int(node): index for index, node in enumerate(self.outputs)}
        for tick, node in self.timed_events:
            if int(node) in lookup:
                index = lookup[int(node)]
                scores[index] = max(scores[index], 1001 - int(tick))
        return scores

    def choose_action(self, frame, legal, *, mode="oracle_game_id", game_id=None,
                      selected_expert=None):
        self.observe(frame, mode=mode, game_id=game_id,
                     selected_expert=selected_expert, timing_nodes=self.outputs)
        return decode(self._scores(), legal, require_activity=True)

    def checkpoint_invariants(self):
        return {
            "checkpoint_sha256": self.checkpoint_sha256,
            "physical_edges_sha256": array_sha256(self.physical_edges),
            "physical_weights_sha256": array_sha256(self.physical_weights),
            "relay_manifest_sha256": self.metadata["relay_manifest_sha256"],
            "selection_changes_weights": False,
            "full_overlay_reinstalled_after_reset": True,
            "learned_direct_motor_edges_are_relays_only": True,
            "experts": list(self.experts),
        }

    def diagnose(self, frame, legal, *, game_id, target_action=None,
                 modes=("oracle_game_id", "all_active", "swapped_oracle")):
        timing = np.unique(np.concatenate(
            [self.outputs, *self.diagnostic_populations.values()]))
        trials = []
        for mode in modes:
            counts = self.observe(frame, mode=mode, game_id=game_id,
                                  timing_nodes=timing)
            scores = self._scores()
            try:
                action, coordinates = decode(scores, legal, require_activity=True)
                failure = None
            except RuntimeError as error:
                action, coordinates, failure = None, {}, str(error)
            first_ticks = []
            for node in self.outputs:
                ticks = self.timed_events[self.timed_events[:, 1] == node, 0]
                first_ticks.append(int(ticks.min()) if len(ticks) else 1000)
            allowed = sorted({int(value) for value in legal if 1 <= int(value) <= 7})
            allowed_ticks = [first_ticks[value - 1] for value in allowed]
            ordered = sorted(allowed_ticks)
            decision_tick = ordered[0] if ordered and ordered[0] < 1000 else None
            margin = (ordered[1] - ordered[0] if len(ordered) > 1
                      and ordered[0] < 1000 else None)
            target_tick = competitor_tick = signed_target_margin = None
            if target_action in allowed:
                target_tick = first_ticks[target_action - 1]
                competitor_tick = min(first_ticks[value - 1] for value in allowed
                                      if value != target_action) if len(allowed) > 1 else 1000
                signed_target_margin = competitor_tick - target_tick
            populations = {}
            for population, nodes in self.diagnostic_populations.items():
                mask = np.isin(self.timed_events[:, 1], nodes)
                events = self.timed_events[mask]
                populations[population] = {
                    "nodes": int(len(nodes)),
                    "full_window_spikes": int(counts[nodes].sum()),
                    "pre_decision_spikes": int(np.count_nonzero(
                        events[:, 0] <= decision_tick)) if decision_tick is not None else 0,
                }
            trials.append({
                "mode": mode, "route": self.last_route, "action": action,
                "coordinates": coordinates, "failure": failure,
                "output_first_spike_ticks": first_ticks,
                "decision_tick": decision_tick, "legal_first_spike_margin_ticks": margin,
                "target_action": target_action, "target_tick": target_tick,
                "competitor_tick": competitor_tick,
                "signed_target_margin_ticks": signed_target_margin,
                "populations": populations,
            })
        oracle = next((item for item in trials if item["mode"] == "oracle_game_id"), None)
        if oracle is not None:
            for item in trials:
                item["action_differs_from_oracle"] = item["action"] != oracle["action"]
                item["decision_tick_delta_vs_oracle"] = (
                    item["decision_tick"] - oracle["decision_tick"]
                    if item["decision_tick"] is not None
                    and oracle["decision_tick"] is not None else None)
                item["population_spike_delta_vs_oracle"] = {
                    name: values["full_window_spikes"]
                    - oracle["populations"][name]["full_window_spikes"]
                    for name, values in item["populations"].items()
                }
        return {"checkpoint": self.checkpoint_invariants(), "trials": trials}
