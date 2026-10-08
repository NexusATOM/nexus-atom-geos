import pytest

from geos_agents.fortran import routine_packet, spans
from nexus_atom_geos.ppm.reference import DATA, extract, verified_source


def test_real_dependency_packet():
    packet = routine_packet(DATA, "tp_core.F90", ["xppm", "yppm"])
    assert [r["name"] for r in packet["routines"]] == ["xppm", "yppm", "pert_ppm"]
    assert all(r["complete"] and r["declarations"] for r in packet["routines"])
    assert packet["unresolved_calls"] == []
    assert "fv_arrays_mod" in packet["module_dependencies"]
    assert any("r3" in p["text"] for p in packet["module_parameters"])
    source = verified_source()
    standalone = extract(source)
    for row in packet["routines"]:
        assert row["text"] in standalone
    with pytest.raises(ValueError, match="budget"):
        routine_packet(DATA, "tp_core.F90", ["xppm"], max_chars=20)
    with pytest.raises(ValueError, match="pinned"):
        extract(source + "\n! changed")


def test_missing_escape_and_incomplete(tmp_path):
    (tmp_path / "test.f90").write_text("subroutine a()\ncall external()\nend subroutine a\n")
    assert routine_packet(tmp_path, "test.f90", ["a"])["unresolved_calls"] == ["external"]
    with pytest.raises(ValueError):
        routine_packet(tmp_path, "../test.f90", ["a"])
    with pytest.raises(ValueError):
        routine_packet(tmp_path, "test.f90", ["b"])
    with pytest.raises(ValueError):
        spans("subroutine a()\n")
    with pytest.raises(ValueError):
        spans("subroutine a()\nsubroutine b()\n")
    with pytest.raises(ValueError):
        spans("subroutine a()\nend subroutine b\n")
    (tmp_path / "link.f90").symlink_to(tmp_path / "test.f90")
    with pytest.raises(ValueError):
        routine_packet(tmp_path, "link.f90", ["a"])
