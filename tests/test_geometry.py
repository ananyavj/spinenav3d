import numpy as np

from spinenav.drr import CArmGeometry, project_points, render_drr
from spinenav.reconstruct import mask_to_mesh, mesh_stats, save_stl
from spinenav.registration import register_2d3d, registration_errors


def _sphere_volume(center, radius=4, shape=(48, 48, 48)):
    Z, Y, X = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    hu = np.full(shape, -1000.0, np.float32)
    hu[(Z - center[0]) ** 2 + (Y - center[1]) ** 2 + (X - center[2]) ** 2 <= radius**2] = 1500
    return hu


def test_drr_projection_matches_bright_spot():
    c = np.array([30.0, 20.0, 15.0])
    hu = _sphere_volume(c)
    g = CArmGeometry(det_shape=(96, 96), pixel_mm=1.0, n_samples=96)
    for pose in [(0, 0, 0, 0, 0, 0), (35, 0, 0, 5, 0, -4)]:
        drr = render_drr(hu, (2, 2, 2), pose, g)
        w = np.where(drr > 0.5 * drr.max(), drr, 0)       # intensity-weighted blob centre
        rows, cols = np.indices(drr.shape)
        peak = np.array([(rows * w).sum(), (cols * w).sum()]) / w.sum()
        proj = project_points(c[None], hu.shape, (2, 2, 2), pose, g)[0]
        assert np.abs(peak - proj).max() <= 0.5


def test_mesh_volume_of_sphere():
    Z, Y, X = np.meshgrid(*[np.arange(40)] * 3, indexing="ij")
    mask = (Z - 20) ** 2 + (Y - 20) ** 2 + (X - 20) ** 2 <= 12**2
    v, f = mask_to_mesh(mask, (1, 1, 1), smooth_sigma=0)
    vol = mesh_stats(v, f)["volume_ml"] * 1000
    assert abs(vol - 4 / 3 * np.pi * 12**3) / (4 / 3 * np.pi * 12**3) < 0.05


def test_stl_writer(tmp_path):
    v = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    f = np.array([[0, 1, 2]])
    p = tmp_path / "t.stl"
    save_stl(str(p), v, f)
    assert p.stat().st_size == 84 + 50


def test_registration_recovers_small_offset():
    from spinenav.data import generate_phantom

    ph = generate_phantom((64, 64, 64), (2.5, 2.5, 2.5), seed=5)
    g = CArmGeometry(det_shape=(64, 64), pixel_mm=4.8, n_samples=64)
    true = np.array([8.0, 0, 0, 4.0, 0, -3.0])
    target = render_drr(ph["image"], ph["spacing"], true, g)
    r = register_2d3d(target, ph["image"], ph["spacing"], np.zeros(6), g, rot_search=10, z_starts=(0.0,),
                      n_rot_candidates=1, maxiter=800)
    err = registration_errors(ph["centroids"], ph["image"].shape, ph["spacing"], true, r["pose"], g)
    assert err["mPD_mm"] < 1.0
