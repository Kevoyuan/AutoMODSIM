# CR-009: Archive provenance validation

Current native study ingestion, freeze and held-out comparison validate exact trusted Point-E URL/size/digest and CLIP source/model metadata, rather than accepting arbitrary digest strings. Reject legacy metadata in the current evaluator; reproduce legacy studies at their original revision. The check is not an archive signature and cannot prove past execution. No historical metrics or checkpoint records are modified.
