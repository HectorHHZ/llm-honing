"""Grading under landlock and seccomp, for machines with no Docker daemon and no root (the Orchard cluster).

:mod:`~honing.backends.landlock.grading` holds :class:`~honing.backends.landlock.grading.LandlockGrading`,
a grading sandbox opener; :mod:`~honing.backends.landlock.confine` is the standard-library script that
confines each process it starts.
"""
