"""Apply a native motor-head proposal through a strict expert ownership mask.

The accepted expert remains the source checkpoint.  A proposal may change only
new-expert-private physical edges that are currently zero in the accepted motor
overlay.  Accepted-expert-private edges, active accepted motor edges, shared
output currents, anatomical identities, and every upstream array are immutable.

This is a head-overlay utility, not a complete composite runtime or evidence of
native gameplay.  It deliberately rejects a naive replacement of one expert's
checkpoint by another.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from research.anatomical_experts import validate_expert_manifest
from research.first_spike_race_fit import fit_deadlines


OUTPUT_KEYS = (
    "native_output_edges",
    "native_output_weights",
    "native_output_current",
    "native_output_source_ids",
    "native_output_target_ids",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _integer_vector(value, name, *, unique=True):
    value = np.asarray(value)
    if value.ndim != 1 or value.dtype.kind not in "iu" or np.any(value < 0):
        raise ValueError(f"{name} must be a nonnegative integer vector")
    if unique and len(np.unique(value)) != len(value):
        raise ValueError(f"{name} must contain unique values")
    return value.astype(np.int64, copy=False)


def head_ownership_plan(accepted_private_ids, new_private_ids,
                        output_edges, accepted_output_weights):
    """Return the only safe physical output-edge write mask for a new expert.

    A zero accepted overlay entry is unclaimed capacity.  A nonzero entry is an
    active accepted motor parameter and stays frozen even when the physical edge
    was allocated to the new expert's feedforward circuit.
    """
    accepted = _integer_vector(accepted_private_ids, "accepted private edges")
    new = _integer_vector(new_private_ids, "new private edges")
    edges = _integer_vector(output_edges, "native output edges")
    weights = np.asarray(accepted_output_weights)
    if weights.shape != edges.shape or weights.dtype.hasobject \
            or not np.issubdtype(weights.dtype, np.number) \
            or not np.isfinite(weights).all():
        raise ValueError("Accepted native output weights must be finite and edge-aligned")
    private_overlap = np.intersect1d(accepted, new, assume_unique=True)
    if len(private_overlap):
        raise ValueError("Expert private edge allocations overlap")

    new_output = np.isin(edges, new)
    active_accepted = weights != 0
    active_conflict = new_output & active_accepted
    accepted_private_output = np.isin(edges, accepted)
    writable = new_output & ~active_accepted & ~accepted_private_output
    return {
        "output_edges": int(len(edges)),
        "accepted_private_edges": int(len(accepted)),
        "new_private_edges": int(len(new)),
        "new_private_output_edges": int(new_output.sum()),
        "active_accepted_output_edges": int(active_accepted.sum()),
        "active_motor_conflicts": int(active_conflict.sum()),
        "writable_output_edges": int(writable.sum()),
        "active_motor_conflict_edge_ids": edges[active_conflict],
        "writable_edge_ids": edges[writable],
        "writable_mask": writable,
        "policy": (
            "Only new-expert-private output edges with exactly zero accepted "
            "weight are writable; output currents remain frozen"
        ),
    }


def fit_constrained_output(features, positive, accepted_parameters, writable_mask,
                           *, deadline, margin=.5, limit=1000., positive_cost=1.,
                           hard=False, minimum_tick=0):
    """Fit one head while fixing every coefficient outside its ownership mask.

    The last feature/parameter may represent output current.  Keeping the last
    writable-mask entry false therefore freezes the shared motor current.
    """
    features = np.asarray(features)
    accepted_parameters = np.asarray(accepted_parameters, dtype=float)
    writable_mask = np.asarray(writable_mask)
    if features.ndim != 3 or not all(features.shape) \
            or accepted_parameters.shape != (features.shape[2],) \
            or writable_mask.shape != accepted_parameters.shape \
            or writable_mask.dtype.kind != "b" \
            or not np.isfinite(features).all() \
            or not np.isfinite(accepted_parameters).all():
        raise ValueError("Finite features, accepted parameters, and matching mask required")
    if np.any(np.abs(accepted_parameters[~writable_mask]) > limit):
        raise ValueError("Frozen parameter exceeds fit limit")
    # Eliminate frozen coefficients algebraically.  The old formulation sent
    # every fixed motor input to HiGHS as a zero-width decision variable,
    # which made real 135-head connectome fits needlessly enormous.  One fixed
    # unit coefficient carries their exact summed voltage contribution.
    frozen_voltage = features[:, :, ~writable_mask] @ accepted_parameters[~writable_mask]
    reduced_features = np.concatenate(
        (features[:, :, writable_mask], frozen_voltage[:, :, None]), axis=2)
    reduced_reference = np.r_[accepted_parameters[writable_mask], 1.]
    reduced_writable = np.r_[np.ones(int(writable_mask.sum()), dtype=bool), False]
    bounds = np.column_stack((np.full(len(reduced_reference), -limit, dtype=float),
                              np.full(len(reduced_reference), limit, dtype=float)))
    bounds[~reduced_writable] = reduced_reference[~reduced_writable, None]
    result = fit_deadlines(
        reduced_features, positive, np.full(len(features), deadline, dtype=int),
        margin=margin, limit=limit, positive_cost=positive_cost,
        protected=np.full(len(features), hard), minimum_tick=minimum_tick,
        reference=reduced_reference, reference_cost=1e-4,
        parameter_bounds=bounds,
    )
    reduced_fitted, _, history = result
    if not np.allclose(reduced_fitted[~reduced_writable],
                       reduced_reference[~reduced_writable], rtol=0, atol=1e-10):
        raise RuntimeError("Solver changed an immutable head parameter")
    fitted = accepted_parameters.copy()
    fitted[writable_mask] = reduced_fitted[:-1]
    return fitted, features @ fitted, history


def constrain_head_arrays(accepted: Mapping[str, np.ndarray],
                          proposal: Mapping[str, np.ndarray], plan):
    """Merge permitted proposal weights while proving all other arrays fixed."""
    if set(accepted) != set(proposal):
        raise ValueError("Checkpoint array identity changed")
    for key in OUTPUT_KEYS:
        if key not in accepted:
            raise ValueError(f"Missing required native head array: {key}")
    for key in ("native_output_edges", "native_output_source_ids",
                "native_output_target_ids"):
        if not np.array_equal(accepted[key], proposal[key]):
            raise ValueError(f"Native motor anatomical identity changed: {key}")
    if not np.array_equal(accepted["native_output_current"],
                          proposal["native_output_current"]):
        raise ValueError("Shared native output currents are immutable")

    base = np.asarray(accepted["native_output_weights"])
    offered = np.asarray(proposal["native_output_weights"])
    mask = np.asarray(plan["writable_mask"])
    if offered.shape != base.shape or offered.dtype.str != base.dtype.str \
            or mask.shape != base.shape or mask.dtype.kind != "b" \
            or not np.isfinite(offered).all():
        raise ValueError("Invalid proposed native output weights")
    changed = offered.view(np.uint8).reshape(len(offered), -1)
    original = base.view(np.uint8).reshape(len(base), -1)
    changed = np.any(changed != original, axis=1)
    forbidden = changed & ~mask
    if np.any(forbidden):
        bad = np.asarray(accepted["native_output_edges"])[forbidden]
        raise ValueError(
            f"Proposal mutates {len(bad)} immutable native output edges; "
            f"first physical edge {int(bad[0])}"
        )

    result = {key: np.asarray(value).copy() for key, value in accepted.items()}
    result["native_output_weights"][mask] = offered[mask]
    for key in accepted:
        if key not in ("metadata", "native_output_weights") \
                and not np.array_equal(result[key], accepted[key]):
            raise AssertionError(f"Immutable checkpoint array changed: {key}")
    if not np.array_equal(result["native_output_weights"][~mask], base[~mask]):
        raise AssertionError("Immutable native output weight changed")
    return result, {
        "proposal_changed_edges": int(changed.sum()),
        "accepted_changes": int((changed & mask).sum()),
        "immutable_changes": int(forbidden.sum()),
    }


def _load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def _manifest(path):
    value = json.loads(Path(path).read_text())
    validate_expert_manifest(value)
    return value


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    accepted_manifest = _manifest(args.accepted_manifest)
    new_manifest = _manifest(args.new_manifest)
    if accepted_manifest["graph_sha256"] != new_manifest["graph_sha256"]:
        raise ValueError("Expert graph identities differ")
    accepted = _load(args.accepted)
    proposal = _load(args.proposal)
    plan = head_ownership_plan(
        accepted_manifest["trainable_edge_ids"],
        new_manifest["trainable_edge_ids"],
        accepted.get("native_output_edges", np.array([], dtype=np.int64)),
        accepted.get("native_output_weights", np.array([], dtype=np.float32)),
    )
    arrays, update = constrain_head_arrays(accepted, proposal, plan)
    metadata = json.loads(str(arrays["metadata"]))
    metadata["semidisjoint_head_update"] = {
        "schema": "arcfly-semidisjoint-head-update-v1",
        "scope": __doc__,
        "accepted_checkpoint_sha256": sha256(args.accepted),
        "proposal_checkpoint_sha256": sha256(args.proposal),
        "accepted_manifest_sha256": sha256(args.accepted_manifest),
        "new_manifest_sha256": sha256(args.new_manifest),
        "accepted_expert_id": accepted_manifest["expert_id"],
        "new_expert_id": new_manifest["expert_id"],
        "output_currents_frozen": True,
        **{key: value for key, value in plan.items()
           if key not in ("writable_mask", "writable_edge_ids",
                          "active_motor_conflict_edge_ids")},
        "active_motor_conflict_edge_ids": plan[
            "active_motor_conflict_edge_ids"].tolist(),
        "writable_edge_ids_sha256": hashlib.sha256(
            np.ascontiguousarray(plan["writable_edge_ids"]).tobytes()).hexdigest(),
        **update,
    }
    arrays["metadata"] = np.array(json.dumps(metadata))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    report = dict(metadata["semidisjoint_head_update"])
    report.update(checkpoint=str(args.out.resolve()), checkpoint_sha256=sha256(args.out))
    report_path = args.out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--accepted-manifest", type=Path, required=True)
    parser.add_argument("--new-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
