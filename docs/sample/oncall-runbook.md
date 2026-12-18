# On-call runbook (Acme Data Platform)

## Paging and response times
P1 incidents (warehouse down, payments feed missing) page the primary on-call immediately.
Acknowledge a P1 page within 10 minutes and post in #data-incidents within 15 minutes.
P2 incidents (single dashboard stale, one non-critical feed late) are handled in working hours.

## Late feed procedure
If a partner feed misses its deadline, first check the landing bucket for a partial upload.
If nothing arrived, contact the partner using the escalation sheet, then mark the feed as late in the status page.
Do not backfill a late feed manually; rerun the Airflow DAG for that logical date instead, because the load replaces the day's partition.

## Handover
At the end of the week, the outgoing on-call writes a handover note listing open incidents, silenced alerts and any manual fixes still in place.
