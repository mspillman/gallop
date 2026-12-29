"""Setting-aware space-group resolution, symmetry operations and validation."""

from gallop.core.space_group.model import ResolvedSpaceGroup
from gallop.core.space_group.operations import (
    same_symmetry_operations,
    validate_cell_compatibility,
    validate_space_group_operations,
)
from gallop.core.space_group.resolve import (
    resolve_space_group,
    space_group_from_cif_metadata,
)

__all__ = [
    "ResolvedSpaceGroup",
    "resolve_space_group",
    "same_symmetry_operations",
    "space_group_from_cif_metadata",
    "validate_cell_compatibility",
    "validate_space_group_operations",
]
