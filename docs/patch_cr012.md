# CR-012: Atomic JSON ledger writes (first durability layer)

Serialize before writing, stage in the destination directory, flush and fsync, then atomically replace the previous JSON. Regression tests inject replacement and fsync failures. This protects individual JSON records on handled I/O failures. It does not provide multi-file transaction recovery, directory fsync/power-loss guarantees or reconciliation after SIGKILL. Existing historical artifacts are not rewritten.
