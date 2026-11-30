# CR-013: Qwen checkpoint provenance and reference environment (first phase)

The [official pinned Git LFS pointer](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/raw/2e1fd397ee46e1388853d2af2c993145b0f1098a/model.safetensors) gives the exact byte count and SHA-256. Verify the complete expected safetensors file set and bytes before loading. Record configuration/tokenizer hashes and key runtime versions; these ancillary hashes are observed, not independent signatures. No historical archive is relabelled.

The reference constraints file captures key packages from successful [flagship CI](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403819521), not a full transitive lock. The new dedicated CPU workflow verifies actual Qwen inference with those constraints. Final candidate flagship integration, complete dependency locking, and OAT-family trusted manifests remain follow-up work. Replay historical evidence at its original revision.
