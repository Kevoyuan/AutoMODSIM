# Geometry and field interchange

The mask is indexed (x,y) or (x,y,z). Cell (0,0,0) starts at the origin. Design generators receive the allowed domain and preserved pads explicitly. The evaluator enforces binary occupancy, containment, complete pads and face connectivity. The regular grid imposes a one-cell minimum representable thickness. It allows stair steps and sharp re-entrant corners. Watertight surface import, general mesh repair, smooth CAD and process-specific minimum wall rules are outside the model.

The procedural generator ranks material by flange depth, web distance and root taper. Stable sorting selects the requested cell count after fixing the pads. Random and coordinate strategies change these weights. The hybrid operator can additionally exchange individual voxels using observed strain energy. A sampled negative-inside sphere SDF and set difference are available as primitives. A separate density projection ranks an aligned, finite 2D high-is-solid field and validates its mask.

NPZ uses numeric arrays only and opens with allow_pickle=False. Points are in mm, tensor shear strain components are represented as engineering shear, and each field's last axis indexes the load case. Element owner indices address the flattened C-order mask. The rendered surface removes all faces shared by two tetrahedra.
