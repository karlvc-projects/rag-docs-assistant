# Pipeline engineering standards

## New feeds
A new feed is added as one entry in the feed config, never as a new copy of a DAG.
Every feed declares a schema, a delivery deadline, a minimum row count and the owning team.

## Validation
Files are validated before loading: schema drift, data types, required columns and null ratios.
A file that fails validation is never loaded, and the run fails without retries because retrying cannot fix a bad file.

## Idempotency
Every load targets a single date partition with write-truncate, so rerunning a day replaces it instead of duplicating rows.
After loading, the row count in the partition must equal the row count of the file.
