import numpy as np
from scipy import ndimage

from toporesearch.strategies import next_candidate


def _connected(mask, structure):
    return ndimage.label(mask, structure)[1] == 1


def _trim(mask, pads, target, cost, structure):
    """Remove cheap cells while preserving every connection."""
    count = int(mask.sum())
    for index in np.argsort(cost.ravel(), kind="stable"):
        if count <= target:
            break
        if not mask.flat[index] or pads.flat[index]:
            continue
        mask.flat[index] = False
        if _connected(mask, structure):
            count -= 1
        else:
            mask.flat[index] = True
    return mask


def _initial(request, domain, pads, target, structure, noise):
    preferred = np.asarray(next_candidate(request, "random")["mask"], dtype=bool)
    labels, count = ndimage.label(domain, structure)
    required = np.unique(labels[pads])
    if len(required) > 1 or 0 in required or not count:
        raise ValueError("The domain cannot connect the mandatory pads")
    component = int(required[0]) if len(required) else 1 + np.argmax(
        np.bincount(labels.ravel())[1:]
    )
    solid = labels == component
    if preferred.sum() <= target and _connected(preferred, structure) and (
        not np.any(preferred & ~solid) and not np.any(pads & ~preferred)
    ):
        return preferred
    # Keep the original ranking's selected material wherever connectivity permits.
    mask = _trim(solid.copy(), pads, target, preferred + noise, structure)
    if mask.sum() > target:
        # Retry with interior cells prioritized when the template traps a long path.
        interior = ndimage.distance_transform_edt(np.pad(solid, 1))[
            (slice(1, -1),) * solid.ndim
        ]
        mask = _trim(solid, pads, target, interior + noise, structure)
    if mask.sum() > target:
        raise ValueError("Could not construct a connected pad layout within target")
    return mask


def _energy_field(value, shape):
    if value is None:
        return np.zeros(shape)
    energy = np.asarray(value, dtype=float)
    if energy.shape == shape:
        field = energy
    elif energy.ndim == len(shape) + 1 and energy.shape[1:] == shape:
        field = energy.sum(axis=0)
    elif energy.ndim == len(shape) + 1 and energy.shape[:-1] == shape:
        field = energy.sum(axis=-1)
    elif energy.size == np.prod(shape):
        field = energy.reshape(shape)
    else:
        return np.zeros(shape)
    return np.where(np.isfinite(field) & (field > 0), field, 0)


def _outward_energy(mask, energy):
    """Estimate reinforcement value from energy trends inside each solid face."""
    padded_mask = np.pad(mask, 2)
    padded_energy = np.pad(energy * mask, 2)
    estimate = np.zeros_like(energy)
    for axis, size in enumerate(mask.shape):
        for direction in (-1, 1):
            face = [slice(2, -2)] * mask.ndim
            interior = face.copy()
            face[axis] = slice(2 + direction, 2 + direction + size)
            interior[axis] = slice(2 + 2 * direction, 2 + 2 * direction + size)
            face = tuple(face)
            interior = tuple(interior)
            surface_energy = padded_energy[face]
            trend = np.clip(
                surface_energy - padded_energy[interior],
                -surface_energy,
                surface_energy,
            )
            # Two occupied cells provide the samples needed for extrapolation.
            estimate = np.maximum(
                estimate,
                np.where(
                    padded_mask[face] & padded_mask[interior],
                    surface_energy + 0.5 * trend,
                    0.0,
                ),
            )
    return estimate


def _refine_exchange(incumbent, domain, pads, target, energy, kernel, noise, structure):
    """Make paired swaps that favor linking two stressed incumbent cells."""
    mask = incumbent.copy()
    added = np.zeros_like(mask)
    for _ in range(max(1, round(0.0125 * target))):
        contacts = ndimage.convolve(mask.astype(float), kernel, mode="constant")
        known_contacts = ndimage.convolve(
            (mask & incumbent).astype(float), kernel, mode="constant"
        )
        nearby = ndimage.convolve(energy * mask, kernel, mode="constant")
        mean_energy = nearby / np.maximum(known_contacts, 1)
        # A single hot neighbor can also make an unsupported protrusion rank
        # highly. The second-largest energy rewards a second stressed contact.
        padded = np.pad(energy * mask, 1)
        strongest = np.zeros_like(energy)
        second = np.zeros_like(energy)
        for axis, size in enumerate(mask.shape):
            for start in (0, 2):
                slices = [slice(1, -1)] * mask.ndim
                slices[axis] = slice(start, start + size)
                neighbor = padded[tuple(slices)]
                second = np.maximum(second, np.minimum(strongest, neighbor))
                strongest = np.maximum(strongest, neighbor)
        addition = 0.5 * (mean_energy + second) + 0.18 * contacts + noise
        if mask.ndim == 3:
            outward = _outward_energy(mask & incumbent, energy)
            addition = 0.4 * addition + 0.6 * outward
        removal = energy + 0.35 * mean_energy + 0.12 * contacts + noise
        # A removed incumbent cell cannot undo an earlier swap in this proposal.
        frontier = np.flatnonzero(domain & ~incumbent & ~mask & (contacts > 0))
        if not frontier.size:
            break
        index = frontier[np.argmax(addition.flat[frontier])]
        trial = mask.copy()
        trial.flat[index] = True
        locked = pads | added
        locked.flat[index] = True
        _trim(trial, locked, target, removal, structure)
        if trial.sum() > target:
            break
        mask = trial
        added.flat[index] = True
    return mask


def _progressive_reinforcement(incumbent, domain, pads, target, energy, kernel,
                               noise, structure):
    """Grow reinforcement in small rounds using surviving measured material."""
    mask = incumbent.copy()
    budget = max(1, round(0.03 * target))
    round_size = max(1, (budget + 2) // 3)
    for offset in range(0, budget, round_size):
        measured = mask & incumbent
        contacts = ndimage.convolve(mask.astype(float), kernel, mode="constant")
        known = ndimage.convolve(measured.astype(float), kernel, mode="constant")
        nearby = ndimage.convolve(energy * measured, kernel, mode="constant")
        mean_energy = nearby / np.maximum(known, 1)
        outward = _outward_energy(measured, energy)
        frontier = np.flatnonzero(domain & ~incumbent & ~mask & (contacts > 0))
        if not frontier.size:
            break

        addition = 0.6 * outward + 0.4 * (mean_energy + 0.18 * contacts) + noise
        removal = energy + 0.35 * mean_energy + 0.12 * contacts + noise
        ranked = frontier[np.argsort(-addition.ravel()[frontier], kind="stable")]
        trial = mask.copy()
        trial.flat[ranked[:min(round_size, budget - offset)]] = True
        _trim(trial, pads | (trial & ~incumbent), target, removal, structure)
        if trial.sum() > target:
            break
        mask = trial
    return mask


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool)
    target = int(request["target"])
    step = int(request["step"])
    rng = np.random.default_rng([int(request["seed"]), step])
    noise = rng.uniform(0, 0.08, domain.shape)
    structure = ndimage.generate_binary_structure(domain.ndim, 1)
    best = request.get("best")
    if best is None:
        mask = _initial(request, domain, pads, target, structure, noise)
        return {"mask": mask.astype(int).tolist(), "params": {"phase": "initial"}}

    incumbent = np.asarray(best["mask"], dtype=bool)
    energy = _energy_field(best.get("energy"), domain.shape) * incumbent
    positive = energy[energy > 0]
    if positive.size:
        energy = np.log1p(energy / np.median(positive))
    kernel = structure.astype(float)
    kernel[(1,) * domain.ndim] = 0
    if domain.ndim == 3 and step % 4 == 3:
        mask = _progressive_reinforcement(
            incumbent, domain, pads, target, energy, kernel, noise, structure
        )
        return {
            "mask": mask.astype(int).tolist(),
            "params": {"phase": "progressive_reinforcement"},
        }

    # At the end of each batch-size cycle, probe a smaller paired exchange.
    if step > 0 and step % 4 == 0:
        mask = _refine_exchange(
            incumbent, domain, pads, target, energy, kernel, noise, structure
        )
        return {
            "mask": mask.astype(int).tolist(),
            "params": {"phase": "outward_energy_refinement" if domain.ndim == 3 else "two_contact_refinement"},
        }

    contacts = ndimage.convolve(incumbent.astype(float), kernel, mode="constant")
    nearby = ndimage.convolve(energy, kernel, mode="constant")
    mean_neighbor_energy = nearby / np.maximum(contacts, 1)
    # Prefer voids that touch several solid cells and reinforce stressed material.
    addition = mean_neighbor_energy + 0.18 * contacts + noise
    removal = energy + 0.35 * mean_neighbor_energy + 0.12 * contacts + noise
    mask = incumbent.copy()
    frontier = np.flatnonzero(domain & ~incumbent & (contacts > 0))
    ranked = frontier[np.argsort(-addition.ravel()[frontier], kind="stable")]
    batch = max(1, round(target * (0.025 + 0.015 * ((step - 1) % 4))))
    mask.flat[ranked[:batch]] = True
    # Keep the newly added cells unless no connected exchange is possible.
    locked = pads | (mask & ~incumbent)
    mask = _trim(mask, locked, target, removal, structure)
    mask = _trim(mask, pads, target, removal, structure)
    if mask.sum() > target:
        mask = incumbent
    return {"mask": mask.astype(int).tolist(), "params": {"phase": "exchange"}}
