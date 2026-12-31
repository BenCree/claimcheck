"""Every error that claimcheck raises on purpose.

Most of them are a `ProjectError`: something in your project is wrong, and you can repair it. A command says it in one
line and ends with exit status 2. Any other error keeps its traceback, because then the bug may be in claimcheck.
"""

__all__ = [
    "BeliefError",
    "CrateError",
    "DatasetError",
    "EmitError",
    "JobError",
    "ProjectError",
    "RegisterError",
    "ReproduceError",
    "ScaffoldError",
    "Unanswerable",
    "UndeclarableValue",
    "UnknownUnit",
    "Unreadable",
    "UnusableLabelRule",
]


class ProjectError(ValueError):
    """Something in a project that its author can repair."""


class DatasetError(ProjectError):
    """A table is missing, was changed without a word, or is not declared the way it has to be."""


class BeliefError(ProjectError):
    """The `[belief]` part of a project says something that has no meaning, such as a predicate that does not exist."""


class JobError(ProjectError):
    """A job record lacks something that a reader would need."""


class EmitError(ProjectError):
    """Somebody asked for a format that does not exist or is not installed."""


class UndeclarableValue(ProjectError):
    """A value that the PSDI format has no place for. Leaving it out without a word would hide it from the author."""


class CrateError(ProjectError):
    """The RO-Crate cannot be written where it was asked to go."""


class ScaffoldError(ProjectError):
    """A new project cannot be started like this. Nothing was written."""


class UnusableLabelRule(ValueError):
    """The rule for a label lacks a part, so nobody else could work out the same labels."""


class RegisterError(ValueError):
    """The register of rulings is not written the way it has to be."""


class UnknownUnit(KeyError):
    """A unit that claimcheck does not know. It does not guess."""


class Unreadable(Exception):
    """A file looks like metadata and cannot be read. That is not the same as having no metadata."""


class ReproduceError(RuntimeError):
    """A result could not be made again. That says nothing about whether it is right."""


class Unanswerable(RuntimeError):
    """The computer or the scheduler could not be asked about a job. That says nothing about the job."""
