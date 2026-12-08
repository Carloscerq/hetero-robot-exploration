"""A mixed fleet renders under ogre2, not the TB4 vendor's ogre."""

import importlib.util
import sys

import pytest

from mrexp_core import paths


@pytest.fixture(scope="module")
def bringup():
    spec = importlib.util.spec_from_file_location(
        "bringup_launch_engine",
        paths.repo_root() / "src" / "mrexp_sim" / "launch" / "bringup.launch.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["bringup_launch_engine"] = module
    spec.loader.exec_module(module)
    return module


VENDOR = ("<robot><gazebo><plugin filename='libgz-sim-sensors-system.so' "
          "name='gz::sim::systems::Sensors'>\n  <render_engine>ogre</render_engine>\n"
          "</plugin></gazebo></robot>")


def test_default_engine_is_ogre2(bringup):
    assert bringup.TB4_RENDER_ENGINE == "ogre2"


def test_rewrites_the_vendor_engine(bringup):
    out = bringup.set_tb4_render_engine(VENDOR, "ogre2")
    assert "<render_engine>ogre2</render_engine>" in out
    assert "<render_engine>ogre</render_engine>" not in out
    # Idempotent and reversible.
    assert bringup.set_tb4_render_engine(out, "ogre2") == out
    assert bringup.set_tb4_render_engine(out, "ogre") == VENDOR


@pytest.mark.parametrize("urdf", ["<robot/>", VENDOR + VENDOR])
def test_refuses_a_changed_description(bringup, urdf):
    with pytest.raises(RuntimeError):
        bringup.set_tb4_render_engine(urdf, "ogre2")
