# Q3 Engineering Review

Owner: platform team
Period: 2026-Q3
Sources: data/latency.csv, data/incidents.csv, notes/oncall.md

## Summary
Median API latency improved 18% quarter-over-quarter after the caching rollout in
July. Two Sev-2 incidents, both resolved within SLA. Error budget spend was 41%.

## Highlights
- Cache hit ratio reached 0.87 on the read path (see data/latency.csv).
- Incident INC-204 (queue backpressure) drove the only customer-visible degradation.
- On-call load fell after the paging rule cleanup (notes/oncall.md).

## Risks
- The single-region write path remains a availability risk for Q4.
- Backfill jobs still contend with online traffic during peak hours.

## Recommendation
Proceed with the multi-region write pilot in Q4; keep the caching config frozen.
