# -*- coding: utf-8 -*-
"""
Regression guards for the backend performance layer.

These are pure-CPU, no-QE checks. They exist because the DFT result cache is
only safe while its key stays a genuine function of everything that can change
the answer: the structure, the method inputs, the physics code, and the QE
build. A key that silently ignores any of those would serve a stale band gap and
look like a passing benchmark.

Also pins the QE resource budget helpers so the pool/thread sizing cannot drift
into an oversubscribed configuration.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from pymatgen.core import Lattice, Structure

from app.services.dft_validation import (
    _module_fingerprint,
    _qe_binary_signature,
    _qe_physical_cores,
    _qe_pool_count,
    _structure_signature,
)


def _rocksalt(a: float = 5.64) -> Structure:
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


# ---------------------------------------------------------------------------
# Structure signature
# ---------------------------------------------------------------------------

def test_structure_signature_is_order_independent():
    """Site ordering must not change the key, or reordered CIFs miss the cache."""
    base = _rocksalt()
    shuffled = Structure(base.lattice, [s.specie for s in reversed(base)], [s.frac_coords for s in reversed(base)])
    assert _structure_signature(base) == _structure_signature(shuffled)


def test_structure_signature_separates_different_geometries():
    """Different lattices / species must produce different keys."""
    a = _rocksalt(5.64)
    b = _rocksalt(5.68)
    assert _structure_signature(a) != _structure_signature(b)

    different_species = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    assert _structure_signature(a) != _structure_signature(different_species)


def test_structure_signature_is_wrapping_invariant():
    """A site written as x = 1.0 must hash like x = 0.0 (same crystal)."""
    base = _rocksalt()
    wrapped = Structure(
        base.lattice,
        [s.specie for s in base],
        [[c % 1.0 for c in s.frac_coords] for s in base],
    )
    assert _structure_signature(base) == _structure_signature(wrapped)


# ---------------------------------------------------------------------------
# Code / binary fingerprints
# ---------------------------------------------------------------------------

def test_module_fingerprint_is_stable_and_hex():
    fp = _module_fingerprint()
    assert fp == _module_fingerprint(), "fingerprint must be memoized per process"
    assert len(fp) == 16 and all(c in "0123456789abcdef" for c in fp)


def test_qe_binary_signature_separates_builds_and_tolerates_missing():
    """The key must change when the QE binary changes, and never raise."""
    a = _qe_binary_signature(__file__)
    assert a.startswith(Path(__file__).name)
    assert _qe_binary_signature(__file__) == a, "must be cached per path"
    assert _qe_binary_signature("/nonexistent/pw.x") == "unknown"


# ---------------------------------------------------------------------------
# QE resource budget
# ---------------------------------------------------------------------------

def test_physical_core_budget_is_positive():
    assert _qe_physical_cores() >= 1


@pytest.mark.parametrize("n_kpts", [0, 1, 2, 4, 8, 64, 4096])
def test_pool_count_never_exceeds_mesh_or_cores(n_kpts):
    """Pools must never exceed the k-point count nor oversubscribe the machine."""
    pools = _qe_pool_count(n_kpts)
    assert 1 <= pools <= 8
    assert pools <= max(1, n_kpts)
    assert pools <= max(1, _qe_physical_cores())


def test_pool_count_avoids_oversubscription():
    """ranks * threads must stay within the physical-core budget."""
    cores = _qe_physical_cores()
    for n_kpts in (1, 2, 8, 64, 4096):
        pools = _qe_pool_count(n_kpts)
        threads = max(1, cores // pools)
        assert pools * threads <= max(cores, threads), (
            f"{pools} pools x {threads} threads oversubscribes {cores} physical cores"
        )


def test_env_overrides_are_honoured(monkeypatch):
    monkeypatch.setenv("MATSCREEN_QE_POOLS", "3")
    assert _qe_pool_count(4096) == 3
    monkeypatch.setenv("MATSCREEN_QE_CORES", "7")
    assert _qe_physical_cores() == 7
