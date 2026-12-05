# TR87 verification

On 2026-12-05, two new offline native runs from a fresh checkout of the public source (`c1a8cc6`) used the pinned official ARC SDK game build `tr87-cd924810` and the verified MaleCNS graph. The fly controller chose each action. The archived actions were not supplied to the policy.

| Check | Original checkpoint | Release copy |
| --- | --- | --- |
| Capped levels cleared | 2 | 2 |
| Native decisions | 39 | 39 |
| Archived trajectory | Exact match | Exact match |

The comparison covers action, click coordinates, before/after frame hashes, neural ticks, spike counts, and output counts. The runner also required one neural reset and unchanged weights within each run. The digest of the ordered decision record is `beec06496cb117949a56c7c8b40942fc292cb73426884b416858635d9a038369`.

The release archive omits nine local build paths in metadata. The numerical arrays retained identical dtype, shape, and bytes. Metadata-only checksum fields were regenerated. Release copy SHA-256: `e2cd1e27eac1bfca4f2327e89e04e1d1e18473f71be52cebf260b93f0a9e9d1c`.

This verifies a frozen fitted-game inference run. It does not reproduce training, establish performance on held-out games, or rerun AR25 or FT09.
