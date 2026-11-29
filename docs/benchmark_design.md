# Fixed benchmark suite

Coordinates are in mm. Each cell has 1 mm sides. All domains fix the full material face at x=0 and retain all original cells in the first and last x slices. A 10 N resultant acts as uniform traction on the material end face. The initial solid reference establishes the absolute mechanical response, and is explicitly labeled infeasible under the design volume cap.

| Case | Domain in cells | Loads | Role |
| --- | --- | --- | --- |
| cantilever_2d | 16 × 6, plane stress | −y | Development |
| cantilever_3d | 10 × 5 × 4 | −y | Development |
| bracket_3d | 9 × 6 × 4 envelope, upper half removed at x ≥ 3 | −y on the smaller end face | Final |
| multi_load | 10 × 5 × 4 | Separate −y and −z | Final |

The bracket models a clamped mounting pad and an offset arm. It has no bolt contact model. Each independent load has its own displacement and stress solution. The multi-load objective uses the mean compliance of the two columns. A single FEM call denotes one assembled geometry and its prescribed load matrix. [Case definitions](../automodsim/problems.py)
