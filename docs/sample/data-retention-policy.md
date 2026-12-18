# Data retention policy

## Raw landing data
Raw files in the landing bucket are kept for 30 days, then deleted by a lifecycle rule.
Files that failed validation are moved to the quarantine bucket and kept for 90 days for investigation.

## Warehouse tables
Raw tables in BigQuery keep 400 days of partitions. Curated tables keep 7 years to meet financial record-keeping rules.
Partition expiration is set on the table, so old partitions disappear automatically; nobody deletes them by hand.

## Personal data
Customer personal data is deleted within 30 days of a verified deletion request.
Masked analytics copies do not need a separate deletion step because they are views over the masked columns.
