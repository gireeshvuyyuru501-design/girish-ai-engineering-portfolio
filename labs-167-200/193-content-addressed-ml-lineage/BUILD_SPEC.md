# Project 193: Content-Addressed ML Lineage

## Implemented
Hash recipes and propagate invalidation through dependency DAG. Three deterministic synthetic scenarios; unit tests and local dashboard/API.

## Limitation
Content-addressed DAG manifest with transitive rebuild decisions; hashes synthetic recipe strings, not full artifact bytes or a deployed MLflow/DVC pipeline.

## Optional future integration
DVC, MLflow. Not implemented or required.
