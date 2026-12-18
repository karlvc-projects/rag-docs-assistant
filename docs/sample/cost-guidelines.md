# BigQuery cost guidelines

## Query habits
Always filter on the partition column; queries that scan a whole table over 1 TB are blocked by a custom quota.
Select only the columns you need instead of SELECT *.
Use the dry run in the console to see bytes scanned before running a large query.

## Storage
Tables not queried for 90 days move to long-term storage pricing automatically.
Clustering is set on the most common filter columns, such as account_id for transactions.

## Budgets
Each team has a monthly BigQuery budget with alerts at 50%, 90% and 100%.
