# CR-005: Candidate-specific release gate

Derive the prerelease tag from the current package version and require a successful flagship run for the exact main SHA. The audit builds and installs the candidate on Python 3.9/3.12; it never publishes on ordinary push. Publication is a separate explicitly authorized dispatch and will reject stale/foreign/replayed evidence and pre-existing tags. Preserve the raw flagship evidence archive, report, package builds and checksums. This PR changes candidate metadata, not an actual release. No historical release is replaced.
