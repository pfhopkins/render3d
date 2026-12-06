"""Hopkins-style colormaps, vendored from pfh_python visualization/colors.py
(load_my_custom_color_tables, lines 28-118) and make_threeband_image.py
(pick_custom_cmap, line 31), plus per-field defaults for render3d presets.

Vendored (not imported) so this repo has zero dependency on pfh_python and
its 3.9-only C extensions -- see design doc D1. Registration uses the modern
matplotlib.colormaps API (matplotlib.cm.register_cmap is removed as of 3.9+).
"""
from __future__ import annotations

import matplotlib
import matplotlib.colors as mcolors
import cmocean  # noqa: F401 -- import registers 'cmo.*' colormaps with matplotlib

_CUSTOM_CMAP_DEFS = {
    "heat_red": {
        "red":   ((0., 0.0416, 0.0416), (0.365079, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "green": ((0., 0., 0.), (0.71, 0.0, 0.0), (1., 1.0, 1.0), (1.0, 1.0, 1.0)),
        "blue":  ((0., 0., 0.), (0.71, 0.0, 0.0), (1.0, 1.0, 1.0)),
    },
    "heat_blue": {
        "blue":  ((0., 0.0416, 0.0416), (0.365079, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "green": ((0., 0., 0.), (0.365079, 0.0, 0.0), (0.746032, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "red":   ((0., 0., 0.), (0.746032, 0.0, 0.0), (1.0, 1.0, 1.0)),
    },
    "heat_green": {
        "green": ((0., 0.0416, 0.0416), (0.365079, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "red":   ((0., 0., 0.), (0.365079, 0.0, 0.0), (1.000000, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "blue":  ((0., 0., 0.), (0.1, 0.0, 0.0), (1.0, 1.0, 1.0)),
    },
    "heat_redyellow": {
        "red":   ((0., 0.0416, 0.0416), (0.365079, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "green": ((0., 0., 0.), (0.365079, 0.0, 0.0), (0.746032, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "blue":  ((0., 0., 0.), (0.746032, 0.0, 0.0), (1.0, 1.0, 1.0)),
    },
    "heat_yellow": {
        "red":   ((0., 0.0416, 0.0416), (0.365079, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "green": ((0., 0.0416, 0.0416), (0.365079, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "blue":  ((0., 0., 0.), (0.746032, 0.0, 0.0), (1.0, 1.0, 1.0)),
    },
    "heat_purple": {
        "red":   ((0., 0.0416, 0.0416), (0.565079, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "green": ((0., 0., 0.), (0.565079, 0.0, 0.0), (0.946032, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "blue":  ((0., 0.0416, 0.0416), (0.565079, 1.0, 1.0), (1.0, 1.0, 1.0)),
    },
    "heat_orange": {
        "red":   ((0., 0.0416, 0.0416), (0.365079, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "green": ((0., 0.0416, 0.0416), (0.365079, 0.4, 0.4), (1.0, 1.0, 1.0)),
        "blue":  ((0., 0., 0.), (0.746032, 0.0, 0.0), (1.0, 1.0, 1.0)),
    },
}


def _cmap_registered(name: str) -> bool:
    try:
        matplotlib.colormaps[name]
        return True
    except KeyError:
        return False


def register_custom_colormaps():
    """Register the Hopkins heat_* colormaps with matplotlib, idempotently."""
    for name, cdict in _CUSTOM_CMAP_DEFS.items():
        if not _cmap_registered(name):
            cmap = mcolors.LinearSegmentedColormap(name, cdict, 256)
            matplotlib.colormaps.register(cmap, name=name)


register_custom_colormaps()


# Layer-order convention, ported verbatim from
# pfh_python visualization/make_threeband_image.py:pick_custom_cmap.
_LAYER_CMAP_ORDER = [
    "heat_redyellow", "heat_green", "heat_purple", "heat_yellow", "heat_red",
    "heat_orange", "pink", "bone", "copper", "gray",
    "spring", "summer", "winter", "autumn", "gist_earth",
    "Blues_r", "Greens_r", "Oranges_r", "Purples_r", "RdPu_r", "Reds_r",
]


def pick_custom_cmap(i: int) -> str:
    """Ordered colormap choice for the i-th layer of a multi-layer render,
    matching pfh_python's convention so multi-layer renders read consistently
    with existing figures."""
    if 0 <= i < len(_LAYER_CMAP_ORDER):
        return _LAYER_CMAP_ORDER[i]
    return "hot"


# Named presets inspired by the aesthetic-computation.com gallery (design doc §6),
# added alongside (not replacing) the Hopkins defaults below.
EXTRA_PRESET_CMAPS = {
    "ember": mcolors.LinearSegmentedColormap.from_list(
        "ember", ["#000000", "#3a0000", "#8f1c00", "#e35a00", "#ffb347", "#ffffff"]
    ),
    "shells_navy_cyan_gold": mcolors.LinearSegmentedColormap.from_list(
        "shells_navy_cyan_gold",
        [(0.00, "#050d24"), (0.28, "#0e3b6e"), (0.56, "#1ca3c4"), (0.80, "#f2b84b"), (1.00, "#fff5cc")],
    ),
    "shells_hybrid": mcolors.LinearSegmentedColormap.from_list(
        "shells_hybrid",
        [(0.00, "#07081c"), (0.25, "#261b6b"), (0.50, "#1c8eb8"), (0.76, "#e86a2c"), (0.92, "#ffcf56"), (1.00, "#ffffff")],
    ),
    "xray": "bone",
}
for _name, _cmap in EXTRA_PRESET_CMAPS.items():
    if isinstance(_cmap, mcolors.Colormap) and not _cmap_registered(_name):
        matplotlib.colormaps.register(_cmap, name=_name)


# Per-field default colormap table (design doc §6). Deliberately small and
# editable -- extend as new fields/styles get used.
FIELD_DEFAULT_CMAP = {
    "Density": "inferno",
    "Temperature": "heat_redyellow",
    "MagneticField.mag": "cmo.haline",
    "Velocities.rad": "coolwarm",
}

# Hue ramp used for the two-field 'phase' preset default (opacity=Density,
# hue=Temperature), calibrated to feel like pfh_python's
# colors.py:temperature_map_color_index (line 142): cool/dense to hot/diffuse.
PHASE_HUE_CMAP = "RdYlBu_r"
