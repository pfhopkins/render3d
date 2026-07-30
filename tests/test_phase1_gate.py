"""Phase 1 gate (design doc §8): render forgedinfire Density in 'cloud' and
'shells' styles, verify occlusion + shading are visible, and check timing.

Run directly (needs the local snapshot):
    python tests/test_phase1_gate.py
"""
import os
import time

import numpy as np

SNAPSHOT = (
    "/Users/phopkins/Documents/work/code/gizmo/gizmo_vscode/gpu_bench_new.worktrees/"
    "gpu_kokkos_unified_testprobs2/test/forgedinfire/forgedinfire_ics.hdf5"
)
GALLERY = os.path.join(os.path.dirname(__file__), "gallery")


def main():
    from render3d import render_snapshot

    if not os.path.exists(SNAPSHOT):
        print(f"SKIP: forgedinfire snapshot not found at {SNAPSHOT}")
        return

    os.makedirs(GALLERY, exist_ok=True)

    for style in ("cloud", "shells"):
        t0 = time.time()
        img = render_snapshot(SNAPSHOT, ptype=0, field="Density", style=style,
                               center="auto", orientation="edgeon", fov=2e4,
                               pixels=1024, res=256, supersample=2,
                               fname=os.path.join(GALLERY, f"phase1_density_{style}_edgeon.png"),
                               panel_label=f"Density, {style}", verbose=True)
        dt = time.time() - t0
        print(f"style={style}: image shape={img.shape}, took {dt:.1f}s")
        assert dt < 300, f"style={style} render took {dt:.1f}s (>300s soft budget)"
        assert np.all(np.isfinite(img))
        alpha = img[..., 3]
        print(f"  alpha min/mean/max: {alpha.min():.3f}/{alpha.mean():.3f}/{alpha.max():.3f}")
        assert alpha.max() > 0.3, f"style={style}: barely any opacity, alpha.max()={alpha.max():.3f}"
        # NOTE: this dataset (AGN accretion-disk zoom) has essentially no true
        # vacuum in Density alone -- the diffuse CGM/wind envelope fills the
        # cube everywhere (Phil's own figures only get black corners via a
        # *Temperature* floor cut, e.g. "tmin1e6" in the FORGED-in-FIRE zoompic
        # filenames). So we do NOT assert on alpha.min() here; the "looks 3D"
        # signal for a single-field density cloud is dynamic range / shading,
        # checked below, plus visual review of the saved PNG.
        assert alpha.max() - alpha.min() > 0.05, (
            f"style={style}: alpha is essentially flat ({alpha.min():.3f}-{alpha.max():.3f}), "
            "no visible structure"
        )

        # occlusion+shading check: brightness should vary substantially across
        # lit pixels, not be flat (a pure unshaded, non-occluding "fog" would
        # be comparatively uniform for a centrally-peaked density field)
        lit = alpha > 0.1
        if lit.sum() > 100:
            brightness = img[..., :3].sum(axis=-1)
            rel_std = brightness[lit].std() / max(brightness[lit].mean(), 1e-12)
            print(f"  brightness relative std over lit pixels: {rel_std:.3f}")
            assert rel_std > 0.1, f"style={style}: render looks too flat (rel_std={rel_std:.3f})"

    print("\nPhase 1 gate: PASSED -- see tests/gallery/phase1_density_*.png")


if __name__ == "__main__":
    main()
