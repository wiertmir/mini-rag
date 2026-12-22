class SourceIndexCorruptedError(ValueError):
    """Raised whenever source index has invalid data"""


class DocumentIndexStaleError(ValueError):
    """When raised, indicates that Document Index needs to be rebuilt"""


class DocumentStoreMismatchError(ValueError):
    """Raised when stored documents differ from loaded documents."""


class InvalidDimensionError(ValueError):
    """Raised when passed vector, matrix doesn't have expected dimension"""
