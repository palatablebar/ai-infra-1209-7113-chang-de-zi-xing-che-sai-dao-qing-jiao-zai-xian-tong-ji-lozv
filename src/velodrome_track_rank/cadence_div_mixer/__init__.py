"""Public facade for sliding-window cadence-group diversity mixing and quota conservation."""

from .contracts import (
    CadenceMixError,
    CadenceMixPlan,
    MixedSlotItem,
)
from .service import (
    CadenceDiversityMixerService,
    hamilton_largest_remainder_quotas,
)

__all__ = [
    "CadenceDiversityMixerService",
    "CadenceMixError",
    "CadenceMixPlan",
    "MixedSlotItem",
    "hamilton_largest_remainder_quotas",
]
