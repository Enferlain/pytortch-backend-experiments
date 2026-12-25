"""Errors shared by the descriptor compiler and its front ends."""


class UnsupportedCubeCL(NotImplementedError):
    """The construct cannot be expressed by the CubeCL backend; the message says why."""


class UnsupportedPolicyContract(UnsupportedCubeCL):
    """An explicit execution policy or configuration contract is unsupported.

    Subclasses ``UnsupportedCubeCL`` so strict-mode callers see the same
    exception hierarchy, while graceful fallback treats it as non-recoverable
    so explicit user-requested policies (such as ``align_random_eager`` or
    ``numerics == 'strict'``) are never silently downgraded.
    """


class MalformedDescriptor(ValueError):
    """A descriptor does not conform to its schema; nothing was compiled."""
