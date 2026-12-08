"""hgrid post-processing: elevations from another mesh inside a mask, and
the constant elevations of cte_depth (needs OCSMesh)."""
import numpy as np
import pytest

pytest.importorskip("ocsmesh")
gpd = pytest.importorskip("geopandas")
from shapely.geometry import box  # noqa: E402

from stofs3dak_mesh.hgrid import (cte_depth, load_recipe, mesh_elevations,  # noqa: E402
                                  read_mesh_file)


def _write_gr3(path, lon, lat, depth, tri, quad=()):
    with open(path, "w") as fh:
        fh.write("test\n")
        fh.write(f"{len(tri) + len(quad)} {len(lon)}\n")
        for i, (x, y, d) in enumerate(zip(lon, lat, depth)):
            fh.write(f"{i + 1} {x:.6f} {y:.6f} {d:.4f}\n")
        k = 1
        for t in tri:
            fh.write(f"{k} 3 {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
            k += 1
        for q in quad:
            fh.write(f"{k} 4 {q[0] + 1} {q[1] + 1} {q[2] + 1} {q[3] + 1}\n")
            k += 1
        fh.write("0 = Number of open boundaries\n"
                 "0 = Total number of open boundary nodes\n"
                 "0 = Number of land boundaries\n"
                 "0 = Total number of land boundary nodes\n")


def _grid_gr3(path, lon0, lon1, lat0, lat1, n=21, depth=None):
    """Triangulated grid in -180..180 longitudes (as STOFS-3D-Pacific)."""
    xs = np.linspace(lon0, lon1, n)
    ys = np.linspace(lat0, lat1, n)
    X, Y = np.meshgrid(xs, ys)
    lon, lat = X.ravel(), Y.ravel()
    lon_m180 = np.where(lon > 180, lon - 360, lon)
    d = depth(lon, lat)
    tri = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            tri += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    _write_gr3(path, lon_m180, lat, d, tri)


def test_read_gr3_across_180_and_quads(tmp_path):
    f = tmp_path / "q.gr3"
    lon = np.array([179.5, -179.5, -179.5, 179.5, 179.0])
    lat = np.array([60.0, 60.0, 61.0, 61.0, 60.5])
    _write_gr3(f, lon, lat, [10, 20, 30, 40, 50], tri=[[0, 4, 3]],
               quad=[[0, 1, 2, 3]])
    x, y, z, tri = read_mesh_file(f)
    assert x.min() >= 0 and np.isclose(x.max(), 180.5)
    np.testing.assert_allclose(z, [-10, -20, -30, -40, -50])
    assert tri.shape == (3, 3)
    x2, _, _, tri2 = read_mesh_file(f, bbox=(179.9, 59, 181, 62))
    assert len(tri2) == 2 and len(x2) == 4          # the quad, not the triangle


def test_mesh_elevations_inside_mask_only(tmp_path):
    src = tmp_path / "pac.gr3"
    # depth (positive down) = 100 * (lon - 178) on 178..182E, i.e. linear
    _grid_gr3(src, 178.0, 182.0, 59.0, 63.0,
              depth=lambda lo, la: 100.0 * (lo - 178.0))
    mask = tmp_path / "mask.shp"
    gpd.GeoSeries([box(-179.5, 60.0, -178.5, 61.0)],      # 180.5..181.5E
                  crs="EPSG:4326").to_file(mask)
    x = np.array([179.0, 180.7, 181.2, 181.4, 183.0])
    y = np.array([60.5, 60.5, 60.2, 60.9, 60.5])
    z = np.full(5, -1.0)
    out, rep = mesh_elevations(x, y, z, {"mesh": src, "mask": mask})
    inside = np.array([False, True, True, True, False])
    np.testing.assert_allclose(out[inside], -100.0 * (x[inside] - 178.0),
                               atol=1e-6)
    np.testing.assert_array_equal(out[~inside], -1.0)
    assert rep["nodes_in_mask"] == 3 and rep["nodes_replaced"] == 3


def test_cte_depth_sets_polygon_values_last(tmp_path):
    shp = tmp_path / "cte.shp"
    gpd.GeoDataFrame({"Depth": [-7.0, 0.0]},
                     geometry=[box(190, 60, 191, 61), box(-169, 62, -168, 63)],
                     crs="EPSG:4326").to_file(shp)
    x = np.array([190.5, 191.5, 191.5])
    y = np.array([60.5, 62.5, 60.5])
    z = np.array([-30.0, 4.0, -2.0])
    out, rep = cte_depth(x, y, z, {"shp": shp, "field": "Depth"})
    np.testing.assert_allclose(out, [-7.0, 0.0, -2.0])
    assert rep["nodes_set"] == 2


def test_cte_depth_needs_the_field(tmp_path):
    shp = tmp_path / "cte.shp"
    gpd.GeoDataFrame({"other": [1.0]}, geometry=[box(190, 60, 191, 61)],
                     crs="EPSG:4326").to_file(shp)
    with pytest.raises(ValueError, match="Depth"):
        cte_depth(np.array([190.5]), np.array([60.5]), np.array([0.0]),
                  {"shp": shp, "field": "Depth"})


def test_mesh_elevations_small_mask_in_coarse_source(tmp_path):
    """A mask smaller than the source elements: its nodes lie in triangles
    whose corners are all outside the mask, and still get values."""
    src = tmp_path / "coarse.gr3"
    _grid_gr3(src, 178.0, 182.0, 59.0, 63.0, n=5,          # 1 degree elements
              depth=lambda lo, la: 100.0 * (lo - 178.0))
    mask = tmp_path / "mask.shp"
    gpd.GeoSeries([box(-179.4, 60.2, -178.8, 60.7)], crs="EPSG:4326").to_file(mask)
    x = np.array([180.7, 181.0, 181.1])
    y = np.array([60.3, 60.5, 60.6])
    out, rep = mesh_elevations(x, y, np.zeros(3), {"mesh": src, "mask": mask})
    assert rep["nodes_replaced"] == 3
    np.testing.assert_allclose(out, -100.0 * (x - 178.0), atol=1e-6)


def _write_2dm(path, lon, lat, val, tri, quad=(), ids=None):
    """2DM with node ids ``ids`` (default 1..n), elements first."""
    ids = list(range(1, len(lon) + 1)) if ids is None else list(ids)
    with open(path, "w") as fh:
        fh.write("MESH2D\n")
        k = 1
        for t in tri:
            fh.write(f"E3T {k} {ids[t[0]]} {ids[t[1]]} {ids[t[2]]} 1\n")
            k += 1
        for q in quad:
            fh.write(f"E4Q {k} {ids[q[0]]} {ids[q[1]]} {ids[q[2]]} {ids[q[3]]} 1\n")
            k += 1
        for i, (x, y, v) in enumerate(zip(lon, lat, val)):
            fh.write(f"ND {ids[i]} {x:.6f} {y:.6f} {v:.4f}\n")


def test_read_2dm_ids_quads_and_sign(tmp_path):
    """OCSMesh reads the .2dm; the sign comes from values."""
    f = tmp_path / "m.2dm"
    lon = np.array([179.5, -179.5, -179.5, 179.5, 179.0])
    lat = np.array([60.0, 60.0, 61.0, 61.0, 60.5])
    _write_2dm(f, lon, lat, [10, 20, 30, 40, 50], tri=[[0, 4, 3]],
               quad=[[0, 1, 2, 3]], ids=[7, 3, 12, 5, 9])        # any order
    x, y, z, tri = read_mesh_file(f, values="depth")
    np.testing.assert_allclose(np.sort(z), -np.array([50, 40, 30, 20, 10.]))
    assert x.min() >= 0 and tri.shape == (3, 3)
    pts = np.column_stack([x, y])[tri[0]]                        # first triangle
    np.testing.assert_allclose(sorted(pts[:, 0]), sorted([179.5, 179.0, 179.5]))
    _, _, z2, _ = read_mesh_file(f, values="elevation")
    np.testing.assert_allclose(z2, -z)


def test_mesh_elevations_from_2dm_depths_and_sign_check(tmp_path):
    n = 21
    xs, ys = np.meshgrid(np.linspace(178.0, 182.0, n), np.linspace(59.0, 63.0, n))
    lon, lat = xs.ravel(), ys.ravel()
    depth = 100.0 * (lon - 178.0) + 5.0
    tri = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            tri += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    src = tmp_path / "pac.2dm"
    _write_2dm(src, np.where(lon > 180, lon - 360, lon), lat, depth, tri)
    mask = tmp_path / "mask.shp"
    gpd.GeoSeries([box(179.2, 59.5, 181.5, 62.5)], crs="EPSG:4326").to_file(mask)
    rng = np.random.default_rng(1)
    x = rng.uniform(179.3, 181.4, 60)
    y = rng.uniform(59.6, 62.4, 60)
    dem = -(100.0 * (x - 178.0) + 5.0) + rng.normal(0, 5, 60)     # GEBCO-like
    out, rep = mesh_elevations(x, y, dem, {"mesh": src, "mask": mask,
                                           "values": "depth"})
    np.testing.assert_allclose(out, -(100.0 * (x - 178.0) + 5.0), atol=1e-6)
    sc = rep["sign_check"]
    assert sc["median_abs_diff_m"] < 0.5 * sc["median_abs_diff_flipped_m"]
    with pytest.raises(ValueError, match="flipped"):
        mesh_elevations(x, y, dem, {"mesh": src, "mask": mask,
                                    "values": "elevation"})


def test_recipe_2dm_needs_values(tmp_path):
    r = tmp_path / "h.yaml"
    r.write_text("name: t\ndem: d.tif\nmax_elevation: -3\n"
                 "mesh_elevations: {mesh: p.2dm, mask: m.shp}\n")
    with pytest.raises(ValueError, match="values"):
        load_recipe(r)
    r.write_text("name: t\ndem: d.tif\nmax_elevation: -3\n"
                 "mesh_elevations: {mesh: p.2dm, mask: m.shp, values: depth}\n")
    assert load_recipe(r)["mesh_elevations"]["values"] == "depth"
