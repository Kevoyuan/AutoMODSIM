# CR-008: Consistent Point-E CI dependency installation

All six workflows that directly install Point-E now reinstall the exact official CLIP source from one requirements file and verify the installed revision before inference. A static regression checks the pin and installation order. The existing actual checkpoint CPU workflow is enabled on the fix branch. A fresh complete flagship run remains a final release gate, not evidence supplied by this patch. Historical archives and FEM code are unchanged.
