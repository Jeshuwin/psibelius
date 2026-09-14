# External Fold-Switch Discovery Report

This discovery pass uses the frozen PEG stack. It does not retrain, retune, or change the PEG front door.

- Ranked source candidates: `2806`
- Candidate family clusters: `22`
- Precursor motif candidates: `52`

## Top Candidate Sources

- `1P6O`: priority `0.5061182852983475`, score `0.5061182852983475`, transition `family_9312477231->family_8397154683`, coverage `truly_novel_family_pair`, recommendation `queue_for_manual_follow_up`
- `1LUG`: priority `0.505328639626503`, score `0.505328639626503`, transition `family_8080230062->family_1512978305`, coverage `truly_novel_family_pair`, recommendation `keep_low_confidence_precursor_candidate`
- `ss_pair_971912202614`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_961249326665`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_121465527123`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_846400231863`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_671255646507`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_746675556076`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_739574041819`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_908068526724`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_365774132447`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_916932641122`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_643702034775`: priority `0.4915972359391203`, score `0.610679796197665`, transition `family_4452298952->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_511319701551`: priority `0.4830003840664242`, score `0.6000004771011481`, transition `family_3870858192->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`
- `ss_pair_079115616507`: priority `0.4830003840664242`, score `0.6000004771011481`, transition `family_3870858192->family_6521936783`, coverage `partial_neighbor_single_known_family`, recommendation `queue_for_manual_follow_up`

## Coverage Gaps

- `already_represented_transition`: candidates `2542`, high-confidence `5`, assessment `already_represented_or_positive_control`
- `near_neighbor_known_families_new_transition`: candidates `161`, high-confidence `0`, assessment `limited_support_or_likely_false_positive`
- `partial_neighbor_single_known_family`: candidates `448`, high-confidence `0`, assessment `medium_confidence_near_neighbor_follow_up`
- `truly_novel_family_pair`: candidates `2152`, high-confidence `0`, assessment `limited_support_or_likely_false_positive`

## Recommendation

`queue for manual follow-up`: frozen-stack evidence finds medium-confidence external candidates, but they should expand the atlas only after structure/state review.
