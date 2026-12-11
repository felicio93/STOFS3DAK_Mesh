"""From the OCSMesh mesh (.2dm) to the SCHISM hgrid: order, depths,
elevation limits, boundaries.

Steps (recipe configs/hgrid_*.yaml, command ``akmesh hgrid``):

1. open the mesh (EPSG:4326, lon 0-360) and orient every element
   counterclockwise (``ocsmesh.utils.order_mesh``);
1b. ``min_edge_m`` (optional): every pair of nodes joined by an edge
   shorter than this (metres) is merged into one node at their mean
   position, and the triangles that collapse are removed (stops if a
   remaining triangle would turn over). Always reported: the triangles WW3
   (PDLIB, single-precision node coordinates) would see as zero-area; a
   0.30 m edge of the m7_250m mesh stopped UFS SCHISM+WW3 (M14). 1 m
   removes it with margin (resolution at 200 deg lon is ~0.8 m);
2. interpolate the DEM (GEBCO, 0-360) to the nodes;
2b. ``mesh_elevations`` (optional): inside the ``mask`` polygons, the
   elevations of another mesh (.2dm, .gr3 or .ll; e.g.
   ``stofs_3d_pac_hgrid.2dm`` with ``stofs_clip_mask.shp``) replace the
   DEM's: the source mesh is clipped to the mask and interpolated linearly
   on its triangles. ``values`` says whether the file holds depths (positive
   down, default; always so for .gr3) or elevations; a source that matches
   the DEM much better flipped (sign inverted) stops the run;
3. elevation limits, all as maxima on the elevation (positive up):
   - ``max_elevation`` (default -3) everywhere: at least 3 m deep;
   - ``max_elevation_areas``: polygons with their own maximum (0 at or below
     MSL, 5 m above MSL for the floodplain) in place of the default; where
     these polygons overlap, the highest maximum applies;
   - ``force_channels``: polygons whose attribute (``Depth``) gives a
     minimum depth; the node is at least that deep (|Depth| m below MSL),
     whatever the area limit. The sign of the attribute is ignored.
3b. ``cte_depth`` (optional, last): every node inside a polygon of the
   shapefile gets the polygon's ``Depth`` value as its elevation (negative
   below MSL: -7 = 7 m deep, 0 = MSL), over every step above;
4. boundaries: all land (``auto_generate`` with a threshold below any
   elevation), then the mesh edges crossing the ``open_boundaries`` shapes
   become open boundaries; each boundary type is written largest first;
5. write ``<name>.gr3`` (SCHISM depth positive down, with boundaries),
   ``<name>.2dm``, ``<name>.ll`` (= the .gr3: the mesh is in lon/lat) and
   ``<name>_summary.json``.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import __version__
from .build import _git_commit
from .inputs import open_dem, read_polygons, shift_to_360

_logger = logging.getLogger("akmesh")


def _nodes_in(geoms, x, y):
    """Boolean mask of the nodes inside any of ``geoms``."""
    import shapely
    from shapely.ops import unary_union
    shape = unary_union(list(geoms))
    if shape.is_empty:
        return np.zeros(len(x), bool)
    shapely.prepare(shape)
    x0, y0, x1, y1 = shape.bounds
    box = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    out = np.zeros(len(x), bool)
    out[box] = shapely.contains_xy(shape, x[box], y[box])
    return out


def _read_lines_or_polygons(shp: Path):
    """Union of all geometries of ``shp`` (any type), EPSG:4326, 0-360."""
    import geopandas as gpd
    from shapely.ops import unary_union
    gdf = gpd.read_file(shp)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    if not gdf.crs.is_geographic:
        gdf = gdf.to_crs("EPSG:4326")
    gdf = gdf[gdf.geometry.notna()]
    if gdf.empty:
        raise ValueError(f"no geometry in {shp}")
    return unary_union(list(shift_to_360(gdf.geometry.values)))


def elevation_limits(x, y, z, hc) -> tuple:
    """New elevations and a report of what each limit changed."""
    z = np.asarray(z, dtype="f8").copy()
    cap = np.full(len(z), float(hc["max_elevation"]))
    report = {"max_elevation": float(hc["max_elevation"]), "areas": [],
              "channels": []}

    in_any = np.zeros(len(z), bool)
    area_caps = np.full(len(z), -np.inf)
    for a in hc.get("max_elevation_areas") or []:
        gdf = read_polygons(a["shp"])
        m = _nodes_in(gdf.geometry, x, y)
        overlap = int((m & in_any).sum())
        area_caps[m] = np.maximum(area_caps[m], float(a["max_elevation"]))
        in_any |= m
        report["areas"].append({"shp": Path(a["shp"]).name,
                                "max_elevation": float(a["max_elevation"]),
                                "nodes": int(m.sum()),
                                "nodes_overlapping_earlier_areas": overlap})
    cap[in_any] = area_caps[in_any]

    fc = hc.get("force_channels")
    if fc:
        gdf = read_polygons(fc["shp"])
        fld = fc.get("depth_field", "Depth")
        if fld not in gdf.columns:
            raise ValueError(f"{Path(fc['shp']).name}: no attribute {fld!r} "
                             f"(columns: {list(gdf.columns)})")
        for i, row in gdf.iterrows():
            d = row[fld]
            try:
                d = abs(float(d))
            except (TypeError, ValueError):
                d = np.nan
            m = _nodes_in([row.geometry], x, y)
            entry = {"feature": int(i), "depth": None if np.isnan(d) else d,
                     "nodes": int(m.sum())}
            if np.isnan(d):
                entry["skipped"] = f"no {fld} value"
                _logger.warning("  force_channels feature %s has no %s: skipped "
                                "(%d nodes)", i, fld, m.sum())
            else:
                entry["nodes_deepened"] = int((m & (np.minimum(z, cap) > -d)).sum())
                cap[m] = np.minimum(cap[m], -d)
            report["channels"].append(entry)

    over = z > cap
    report["nodes_lowered"] = int(over.sum())
    report["nodes_lowered_by_default"] = int((over & ~in_any).sum())
    z[over] = cap[over]
    return z, report


def _subset(lon, lat, val, tri, bbox):
    """The elements with a node inside ``bbox`` (and their nodes)."""
    if bbox is None:
        return lon, lat, val, tri
    x0, y0, x1, y1 = bbox
    inb = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
    tri = tri[inb[tri].any(axis=1)]
    keep = np.unique(tri)
    new = np.full(len(lon), -1)
    new[keep] = np.arange(len(keep))
    return lon[keep], lat[keep], val[keep], new[tri]


def read_mesh_file(path: Path, bbox=None, values=None) -> tuple:
    """``(lon, lat, elevation, tria)`` of a mesh read with OCSMesh
    (``Mesh.open``: .gr3, .ll or .2dm): longitudes 0-360, elevation positive
    up, 0-based triangles (quads split). OCSMesh turns a .gr3's depths into
    elevations but returns .2dm values as they are in the file, so a .2dm
    needs ``values``: 'depth' (positive down) or 'elevation'. With ``bbox``
    (lon0, lat0, lon1, lat1 in 0-360) only the elements with a node inside
    it, and their nodes, are kept."""
    from ocsmesh import Mesh
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".gr3", ".ll", ".2dm"):
        raise ValueError(f"{path.name}: mesh must be .gr3, .ll or .2dm")
    if suffix == ".2dm" and values not in ("depth", "elevation"):
        raise ValueError(f"{path.name}: a .2dm needs values: depth or "
                         f"values: elevation")
    md = Mesh.open(str(path), crs=4326).meshdata
    val = np.asarray(md.values, dtype="f8").reshape(-1)
    if suffix == ".2dm" and values == "depth":
        val = -val
    elif suffix != ".2dm" and values == "elevation":
        val = -val                     # a .gr3 that holds elevations
    tri = np.asarray(md.tria, dtype=int).reshape(-1, 3)
    quad = np.asarray(md.quad if md.quad is not None else [], dtype=int)
    if quad.size:
        quad = quad.reshape(-1, 4)
        tri = np.vstack([tri, quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
    lon = np.mod(np.asarray(md.coords[:, 0], dtype="f8"), 360.0)
    lat = np.asarray(md.coords[:, 1], dtype="f8")
    return _subset(lon, lat, val, tri, bbox)


def mesh_elevations(x, y, z, me) -> tuple:
    """Elevations of another SCHISM mesh (e.g. STOFS-3D-Pacific) in place of
    ``z`` at the nodes inside ``me['mask']``: the source mesh is clipped to
    the mask (``ocsmesh.utils.clip_mesh_by_shape``, mask grown by two source
    elements)
    and interpolated linearly on its triangles. Nodes inside the mask that
    no source triangle covers keep their value."""
    import matplotlib.tri as mtri
    from ocsmesh import utils
    from ocsmesh.internal import MeshData
    z = np.asarray(z, dtype="f8").copy()
    mask = _read_lines_or_polygons(me["mask"])
    inside = _nodes_in([mask], x, y)
    report = {"mesh": Path(me["mesh"]).name, "mask": Path(me["mask"]).name,
              "nodes_in_mask": int(inside.sum())}
    if not inside.any():
        _logger.warning("  no mesh node inside %s: nothing replaced",
                        Path(me["mask"]).name)
        report["nodes_replaced"] = 0
        return z, report
    pad = 0.25
    x0, y0, x1, y1 = mask.bounds
    lon, lat, elev, tri = read_mesh_file(
        me["mesh"], (x0 - pad, y0 - pad, x1 + pad, y1 + pad), me.get("values"))
    if len(tri) == 0:
        raise ValueError(f"{Path(me['mesh']).name} has no element inside the "
                         f"bounds of {Path(me['mask']).name}")
    src = MeshData(coords=np.column_stack([lon, lat]), tria=tri,
                   values=elev.reshape(-1, 1), crs="EPSG:4326")
    # Clip with the mask grown by twice the largest source element size here,
    # so that a node inside the mask never falls in a source triangle whose
    # corners are all outside it (values are replaced only inside the mask).
    edges = np.hypot(lon[tri] - lon[np.roll(tri, 1, axis=1)],
                     lat[tri] - lat[np.roll(tri, 1, axis=1)])
    grow = 2.0 * float(np.percentile(edges, 99))
    sub = utils.clip_mesh_by_shape(src, mask.buffer(grow), fit_inside=False)
    vals = np.asarray(sub.values, dtype="f8").reshape(-1)
    interp = mtri.LinearTriInterpolator(
        mtri.Triangulation(sub.coords[:, 0], sub.coords[:, 1], sub.tria), vals)
    idx = np.nonzero(inside)[0]
    v = np.ma.filled(interp(x[idx], y[idx]), np.nan)
    ok = np.isfinite(v)
    change = v[ok] - z[idx[ok]]
    # A source read with the wrong sign (depth taken as elevation or the
    # reverse) matches the DEM values it replaces far better when flipped:
    # stop if the flipped source is at least twice as close (median absolute
    # difference) where the DEM is at least 2 m from MSL.
    sign = None
    if ok.sum() >= 20:
        zz, vv = z[idx[ok]], v[ok]
        w = np.abs(zz) >= 2.0
        if w.sum() >= 20:
            as_read = float(np.median(np.abs(vv[w] - zz[w])))
            flipped = float(np.median(np.abs(-vv[w] - zz[w])))
            sign = {"median_abs_diff_m": as_read,
                    "median_abs_diff_flipped_m": flipped}
            if flipped < 0.5 * as_read:
                other = ("elevation" if me.get("values", "depth") == "depth"
                         else "depth")
                raise ValueError(
                    f"{Path(me['mesh']).name}: flipped, its values are much "
                    f"closer to the DEM inside the mask (median difference "
                    f"{flipped:.1f} m against {as_read:.1f} m as read): the "
                    f"sign is probably wrong; set mesh_elevations values to "
                    f"{other}")
    z[idx[ok]] = v[ok]
    report.update({
        "values": me.get("values", "depth"),
        "sign_check": sign,
        "source_nodes_used": int(len(sub.coords)),
        "nodes_replaced": int(ok.sum()),
        "nodes_in_mask_without_source": int((~ok).sum()),
        "change_m": ({"median": float(np.median(change)),
                      "max_abs": float(np.abs(change).max())}
                     if ok.any() else None)})
    if (~ok).any():
        _logger.warning("  %d node(s) inside the mask are outside the source "
                        "mesh: values kept", int((~ok).sum()))
    return z, report


def cte_depth(x, y, z, ce) -> tuple:
    """Constant elevation per polygon of ``ce['shp']``: every node inside
    gets the polygon's ``ce['field']`` value (elevation in m, negative below
    MSL: -7 = 7 m deep). Applied last, over every other step; where polygons
    overlap the later one wins."""
    z = np.asarray(z, dtype="f8").copy()
    gdf = read_polygons(ce["shp"])
    fld = ce.get("field", "Depth")
    if fld not in gdf.columns:
        raise ValueError(f"{Path(ce['shp']).name}: no attribute {fld!r} "
                         f"(columns: {list(gdf.columns)})")
    report = {"shp": Path(ce["shp"]).name, "field": fld, "polygons": []}
    done = np.zeros(len(z), bool)
    for i, row in gdf.iterrows():
        try:
            v = float(row[fld])
        except (TypeError, ValueError):
            v = np.nan
        m = _nodes_in([row.geometry], x, y)
        entry = {"feature": int(i), "elevation": None if np.isnan(v) else v,
                 "nodes": int(m.sum()), "overlap_earlier": int((m & done).sum())}
        if np.isnan(v):
            entry["skipped"] = f"no {fld} value"
            _logger.warning("  cte_depth feature %s has no %s: skipped", i, fld)
        else:
            z[m] = v
            done |= m
        report["polygons"].append(entry)
    report["nodes_set"] = int(done.sum())
    return z, report


def sort_boundaries(mesh) -> dict:
    """Each boundary type largest first (number of nodes). Returns the
    segment sizes per type."""
    data = deepcopy(mesh.boundaries.data)
    sizes = {}
    for key, segs in data.items():
        if not segs:
            continue
        ordered = sorted(segs.values(), key=lambda b: len(b["indexes"]),
                         reverse=True)
        data[key] = {i: s for i, s in enumerate(ordered)}
        sizes[str(key)] = [len(s["indexes"]) for s in ordered]
    mesh.boundaries._refresh_boundaries(data)
    return sizes


_R_EARTH = 6371000.0


def edge_lengths_m(lon, lat, a, b):
    """Great-circle-ish (equirectangular) length in metres of edges a-b."""
    phi = np.radians(0.5 * (lat[a] + lat[b]))
    dx = np.radians(lon[b] - lon[a]) * np.cos(phi)
    dy = np.radians(lat[b] - lat[a])
    return _R_EARTH * np.hypot(dx, dy)


def single_precision_degenerate(lon, lat, tri) -> np.ndarray:
    """Indices of the triangles whose area is < tiny in single precision,
    computed as WW3 PDLIB does (yowpdlibmain.F90: node x/y in rkind = 4)."""
    x = np.asarray(lon, dtype=np.float32)
    y = np.asarray(lat, dtype=np.float32)
    i1, i2, i3 = tri[:, 0], tri[:, 1], tri[:, 2]
    dxp1, dyp1 = x[i2] - x[i1], y[i2] - y[i1]
    dxp3, dyp3 = x[i1] - x[i3], y[i1] - y[i3]
    area = (dxp3 * dyp1 - dyp3 * dxp1) * np.float32(0.5)
    return np.where(area < np.finfo(np.float32).tiny)[0]


def _signed_area(lon, lat, tri):
    phi = np.radians(lat[tri].mean(axis=1))
    x = np.radians(lon[tri]) * np.cos(phi)[:, None]
    y = np.radians(lat[tri])
    return 0.5 * ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
                  - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))


def merge_short_edges(lon, lat, tri, min_edge_m: float):
    """Merge the nodes of every edge shorter than min_edge_m (metres).

    Returns (lon, lat, tri, report): merged nodes sit at the mean position
    of their group, collapsed triangles are dropped, unused nodes removed
    and the rest renumbered in their original order. Raises if a remaining
    triangle that touched a merged node is no longer counterclockwise."""
    lon = np.asarray(lon, dtype="f8")
    lat = np.asarray(lat, dtype="f8")
    tri = np.asarray(tri, dtype=np.int64)
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    length = edge_lengths_m(lon, lat, edges[:, 0], edges[:, 1])
    short = edges[length < float(min_edge_m)]
    rep = {"min_edge_m": float(min_edge_m), "short_edges": int(len(short)),
           "merged_groups": [], "removed_triangles": 0, "removed_nodes": 0}
    if not len(short):
        return lon, lat, tri, rep

    parent = np.arange(len(lon))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in short:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    root = np.array([find(i) for i in range(len(lon))])
    groups = {}
    for i in np.where(root != np.arange(len(lon)))[0]:
        groups.setdefault(int(root[i]), [int(root[i])]).append(int(i))
    lon2, lat2 = lon.copy(), lat.copy()
    for r, members in groups.items():
        lon2[r] = lon[members].mean()
        lat2[r] = lat[members].mean()
        rep["merged_groups"].append({
            "nodes_1based": [m + 1 for m in members],
            "lon": round(float(lon2[r]), 7), "lat": round(float(lat2[r]), 7),
            "edge_m": round(float(edge_lengths_m(lon, lat, np.array(members[:1]),
                                                 np.array(members[1:2]))[0]), 3)})
    tri2 = root[tri]
    keep = (tri2[:, 0] != tri2[:, 1]) & (tri2[:, 1] != tri2[:, 2]) & \
           (tri2[:, 2] != tri2[:, 0])
    rep["removed_triangles"] = int((~keep).sum())
    tri2 = tri2[keep]
    touched = np.isin(tri2, list(groups)).any(axis=1)
    if touched.any():
        area = _signed_area(lon2, lat2, tri2[touched])
        if (area <= 0).any():
            raise RuntimeError(
                f"merging edges < {min_edge_m} m turns {(area <= 0).sum()} "
                f"triangle(s) over: fix the mesh there by hand "
                f"({rep['merged_groups'][:3]})")
    used = np.zeros(len(lon), bool)
    used[tri2.ravel()] = True
    new_id = np.cumsum(used) - 1
    rep["removed_nodes"] = int((~used).sum())
    return lon2[used], lat2[used], new_id[tri2], rep


def make_hgrid(hc, mesh_path: Path, out_dir: Path) -> dict:
    import ocsmesh
    from ocsmesh import Mesh

    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = hc["name"]
    _logger.info("hgrid %s from %s", name, mesh_path)

    _logger.info("Step 1: open and order the mesh")
    mesh = Mesh.open(str(mesh_path), crs=4326)
    md = mesh.meshdata if hasattr(mesh, "meshdata") else mesh.msh_t
    mesh = Mesh(ocsmesh.utils.order_mesh(md))
    md = mesh.meshdata if hasattr(mesh, "meshdata") else mesh.msh_t
    edge_rep = None
    if hc.get("min_edge_m"):
        quad = getattr(md, "quad", None)
        if quad is not None and len(np.asarray(quad).reshape(-1)):
            raise ValueError("min_edge_m: the mesh has quadrilaterals")
        _logger.info("Step 1b: merge nodes of edges shorter than %s m",
                     hc["min_edge_m"])
        lon, lat, tri, edge_rep = merge_short_edges(
            md.coords[:, 0], md.coords[:, 1],
            np.asarray(md.tria, dtype=np.int64).reshape(-1, 3),
            float(hc["min_edge_m"]))
        _logger.info("  %s", json.dumps(edge_rep))
        if edge_rep["short_edges"]:
            from pyproj import CRS
            mesh = Mesh(ocsmesh.utils.msht_from_numpy(
                np.column_stack([lon, lat]), triangles=tri,
                crs=CRS.from_epsg(4326)))
            md = mesh.meshdata if hasattr(mesh, "meshdata") else mesh.msh_t
    x, y = md.coords[:, 0], md.coords[:, 1]
    if x.min() < 0:
        raise ValueError(f"mesh longitudes {x.min():.2f}..{x.max():.2f}: "
                         f"expected the 0-360 mesh of akmesh build")
    _logger.info("  %d nodes, %d triangles", len(x), len(md.tria))

    _logger.info("Step 2: interpolate %s (%s)", Path(hc["dem"]).name,
                 hc.get("interp_method", "linear"))
    mesh.interpolate([open_dem(hc["dem"])],
                     method=hc.get("interp_method", "linear"))
    z = np.asarray(mesh.value, dtype="f8").reshape(-1)
    n_nan = int(np.isnan(z).sum())
    if n_nan:
        raise RuntimeError(f"{n_nan} nodes got no DEM value (outside the raster?)")
    z_dem = z.copy()

    mesh_rep = None
    if hc.get("mesh_elevations"):
        me = hc["mesh_elevations"]
        _logger.info("Step 2b: elevations of %s inside %s",
                     Path(me["mesh"]).name, Path(me["mask"]).name)
        z, mesh_rep = mesh_elevations(x, y, z, me)
        _logger.info("  %s", json.dumps(mesh_rep))

    _logger.info("Step 3: elevation limits")
    z, limits = elevation_limits(x, y, z, hc)
    _logger.info("  %s", json.dumps(limits))

    cte_rep = None
    if hc.get("cte_depth"):
        _logger.info("Step 3b: constant elevations of %s (last, over every "
                     "other step)", Path(hc["cte_depth"]["shp"]).name)
        z, cte_rep = cte_depth(x, y, z, hc["cte_depth"])
        _logger.info("  %s", json.dumps(cte_rep))
    mesh.value[:] = z.reshape(np.shape(mesh.value))

    _logger.info("Step 4: boundaries")
    mesh.boundaries.auto_generate(threshold=-999999)
    n_open_shapes = 0
    if hc.get("open_boundaries"):
        region = _read_lines_or_polygons(hc["open_boundaries"])
        n_open_shapes = len(getattr(region, "geoms", [region]))
        mesh.boundaries.set_open(region, merge=True)
    sizes = sort_boundaries(mesh)
    n_open = len(sizes.get("None", []))
    _logger.info("  open %s, land %d, island %d", sizes.get("None", []),
                 len(sizes.get("0", [])), len(sizes.get("1", [])))
    if hc.get("open_boundaries") and n_open == 0:
        raise RuntimeError("no open boundary: the open_boundaries shapes do "
                           "not cross the mesh edge")

    sp_bad = single_precision_degenerate(
        md.coords[:, 0], md.coords[:, 1],
        np.asarray(md.tria, dtype=np.int64).reshape(-1, 3))
    if len(sp_bad):
        _logger.warning("  %d triangle(s) degenerate in single precision "
                        "(WW3 PDLIB stops on them), first: %s; set "
                        "min_edge_m: 1.0 in the recipe", len(sp_bad),
                        [int(i) + 1 for i in sp_bad[:5]])
    else:
        _logger.info("  no triangle degenerate in single precision (WW3 PDLIB)")

    _logger.info("Step 5: write")
    gr3 = out / f"{name}.gr3"
    mesh.write(str(gr3), format="grd", overwrite=True)
    mesh.write(str(out / f"{name}.2dm"), format="2dm", overwrite=True)
    shutil.copyfile(gr3, out / f"{name}.ll")

    depth = -z
    summary = {
        "name": name, "mesh": str(mesh_path), "config": hc.get("_raw"),
        "stofs3dak_mesh": {"version": __version__,
                           "commit": _git_commit(Path(__file__).parent)},
        "ocsmesh": _git_commit(Path(ocsmesh.__file__).parent),
        "nodes": int(len(z)), "triangles": int(len(md.tria)),
        "dem_elevation": {"min": float(z_dem.min()), "max": float(z_dem.max())},
        "depth": {"min": float(depth.min()), "max": float(depth.max())},
        "min_edge": edge_rep,
        "single_precision_degenerate": [int(i) + 1 for i in sp_bad[:20]],
        "single_precision_degenerate_count": int(len(sp_bad)),
        "mesh_elevations": mesh_rep,
        "limits": limits,
        "cte_depth": cte_rep,
        "boundaries": {"open_shapes": n_open_shapes,
                       "open_nodes": sizes.get("None", []),
                       "land": len(sizes.get("0", [])),
                       "island": len(sizes.get("1", []))},
        "time_s": time.time() - t0,
    }
    with open(out / f"{name}_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    _logger.info("Done in %.1f min: %s", summary["time_s"] / 60, out)
    return summary


def load_recipe(path, data_dir=None) -> dict:
    """The hgrid recipe with input paths resolved (relative data_dir from
    the recipe folder, relative files from data_dir)."""
    import os
    import yaml
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    for k in ("name", "dem", "max_elevation"):
        if k not in raw:
            raise ValueError(f"{path.name}: '{k}' is required")
    known = {"name", "description", "data_dir", "dem", "interp_method",
             "max_elevation", "max_elevation_areas", "force_channels",
             "mesh_elevations", "cte_depth", "open_boundaries", "machine",
             "job", "min_edge_m"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{path.name}: unknown key(s) {sorted(unknown)}")
    if data_dir is None:
        data_dir = Path(os.path.expanduser(str(raw.get("data_dir", "."))))
        if not data_dir.is_absolute():
            data_dir = path.resolve().parent / data_dir
    data_dir = Path(os.path.normpath(os.path.abspath(data_dir)))

    def p(v):
        v = Path(os.path.expanduser(str(v)))
        return v if v.is_absolute() else data_dir / v

    hc = dict(raw)
    hc["_raw"] = raw
    hc["data_dir"] = data_dir
    hc["dem"] = p(raw["dem"])
    hc["max_elevation_areas"] = [
        {"shp": p(a["shp"]), "max_elevation": float(a["max_elevation"])}
        for a in raw.get("max_elevation_areas") or []]
    if raw.get("force_channels"):
        hc["force_channels"] = {**raw["force_channels"],
                                "shp": p(raw["force_channels"]["shp"])}
    if raw.get("open_boundaries"):
        hc["open_boundaries"] = p(raw["open_boundaries"])
    if raw.get("mesh_elevations"):
        me = raw["mesh_elevations"]
        if not isinstance(me, dict) or not {"mesh", "mask"} <= set(me):
            raise ValueError(f"{path.name}: mesh_elevations needs mesh and mask")
        values = me.get("values")
        if values is not None and values not in ("depth", "elevation"):
            raise ValueError(f"{path.name}: mesh_elevations values must be "
                             f"depth or elevation, got {values!r}")
        if str(me["mesh"]).lower().endswith(".2dm") and values is None:
            raise ValueError(f"{path.name}: mesh_elevations of a .2dm needs "
                             f"values: depth (positive down) or elevation "
                             f"(positive up)")
        hc["mesh_elevations"] = {"mesh": p(me["mesh"]), "mask": p(me["mask"]),
                                 "values": values or "depth"}
    if raw.get("cte_depth"):
        ce = raw["cte_depth"]
        if not isinstance(ce, dict) or "shp" not in ce:
            raise ValueError(f"{path.name}: cte_depth needs shp (and field)")
        hc["cte_depth"] = {"shp": p(ce["shp"]),
                           "field": str(ce.get("field", "Depth"))}
    if raw.get("min_edge_m") is not None and float(raw["min_edge_m"]) <= 0:
        raise ValueError(f"{path.name}: min_edge_m must be > 0")
    if hc.get("interp_method", "linear") not in ("linear", "nearest", "spline"):
        raise ValueError("interp_method must be linear, nearest or spline")
    return hc


def inputs_of(hc) -> list:
    files = [hc["dem"]] + [a["shp"] for a in hc["max_elevation_areas"]]
    if hc.get("force_channels"):
        files.append(hc["force_channels"]["shp"])
    if hc.get("open_boundaries"):
        files.append(hc["open_boundaries"])
    if hc.get("mesh_elevations"):
        files += [hc["mesh_elevations"]["mesh"], hc["mesh_elevations"]["mask"]]
    if hc.get("cte_depth"):
        files.append(hc["cte_depth"]["shp"])
    return files
