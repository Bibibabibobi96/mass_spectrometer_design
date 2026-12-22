"""EI yields on actual births. Preserve the parent of every accepted ion."""
from dataclasses import dataclass

import numpy as np

from ...analysis.population import EventTotals, event_totals, product_rows
from ...particles.provenance import require_yield
from ...particles.release import named_groups
from ...physics.quantities import immutable
from ...physics.species import electron


@dataclass(frozen=True)
class IonYield:
    formed: EventTotals
    extracted: EventTotals
    accepted: EventTotals
    ion_keys: tuple
    parent_rows: np.ndarray
    positions_m: np.ndarray
    extracted_mask: np.ndarray
    accepted_mask: np.ndarray

    def contributions(self):
        """One count per original electron including zeros, before weighting or error analysis."""
        return np.bincount(self.parent_rows[self.accepted_mask.astype(bool)], minlength=self.formed.population.count)


def ion_yield(source, descendants, events, *, model, ion, event_counts, capacity, extracted, accepted):
    """Single positive ion and one electron per event. Full sets of extracted/accepted product keys."""
    descendants = tuple(descendants)
    groups = named_groups((source, *descendants))
    events = tuple(events)
    if source.state_kind == "secondary" or source.species != electron() or ion.charge_c != -electron().charge_c:
        raise ValueError("Require primary electrons and singly charged product ions")
    expected = {(g.cohort, int(pid)) for g in groups.values() if g.species == electron() for pid in g.particle_id}
    if set(event_counts) != expected:
        raise ValueError("Require independent counts including electrons with zero events")
    require_yield(groups.values(), events, model=model, event_counts=event_counts,
                  product_species=(ion, electron()), capacity=capacity)
    reactions = [e for e in events if e.model == model]
    keys = tuple(e.products[0] for e in reactions)
    extracted, accepted = tuple(extracted), tuple(accepted)
    if (len(set(extracted)) != len(extracted) or len(set(accepted)) != len(accepted)
            or not set(accepted) <= set(extracted) <= set(keys)):
        raise ValueError("Require unique nested ion selections")
    selected = {}
    for e in reactions:
        for name, pid in e.products:
            selected.setdefault(name, []).append(pid)
    products, parent_rows = product_rows(source, descendants, events, selected=selected)
    by_key = dict(zip(products, parent_rows, strict=True))
    rows = immutable(np.fromiter((by_key[key] for key in keys), dtype=np.int64))
    masks = [immutable(np.fromiter((k in selected for k in keys), dtype=np.uint8))
             for selected in (set(extracted), set(accepted))]
    totals = [event_totals(source, parent_rows=rows[m.astype(bool)]) for m in masks]
    points = immutable(np.asarray([e.position_m for e in reactions], dtype=float).reshape(-1, 3))
    return IonYield(event_totals(source, parent_rows=rows), *totals, keys, rows, points, *masks)
