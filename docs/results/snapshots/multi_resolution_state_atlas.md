# Shard-state classification report

## Overall counts

- bridge shard: 6
- basin shard: 4
- branch-state shard: 4

## Protein-level pattern

- XCL1: branch-state shard=2, bridge shard=2
- XRCC1: basin shard=1, bridge shard=1
- SNCA: branch-state shard=2, basin shard=1
- BAX: bridge shard=2, basin shard=1
- SNAP25: basin shard=1, bridge shard=1

## Interpretation

These labels are observation-level calls from same-sequence shard/context evidence. A basin shard is repeatedly occupied and retained. A bridge shard participates in family-changing state edges. A branch-state shard connects multiple neighborhoods or basins and is the main third-state candidate signal.
