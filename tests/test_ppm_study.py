import copy
from pathlib import Path

import pytest

from nexus_atom_geos.ppm.study import IsolatedPPMStudyModel, frozen_splits, input_fingerprint


def model(development, heldout):
    return IsolatedPPMStudyModel(
        development,
        heldout,
        python=Path("/runtime/python"),
        python_base=Path("/runtime"),
        site_packages=Path("/runtime/site"),
    )


def test_frozen_pilot_and_full_splits_are_disjoint():
    for pilot, size in ((True, 16), (False, 1368)):
        dev, held = frozen_splits(pilot=pilot)
        assert len(dev) == len(held) == size
        assert not {input_fingerprint(c) for c in dev} & {input_fingerprint(c) for c in held}
        assert model(dev, held).version == model(*frozen_splits(pilot=pilot)).version


def test_mutating_caller_lists_cannot_change_frozen_cases():
    dev, held = frozen_splits()
    frozen = model(dev, held)
    original = frozen._development
    dev[0]["q"][0][0] = 1e9
    assert frozen._development == original
    assert model(dev, held).version != frozen.version


def test_renaming_id_cannot_hide_input_leakage():
    dev, held = frozen_splits()
    duplicate = copy.deepcopy(dev[0])
    duplicate["id"] = "renamed"
    with pytest.raises(ValueError, match="overlap"):
        model(dev, [duplicate])
    with pytest.raises(ValueError, match="Duplicate numerical"):
        model([*dev, duplicate], held)
    with pytest.raises(ValueError, match="unique"):
        model(dev, dev)
