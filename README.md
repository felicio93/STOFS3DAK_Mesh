# STOFS3DAK_Mesh

Mesh generation for the STOFS-3D-Alaska SCHISM domain with
[OCSMesh](https://github.com/noaa-ocs-modeling/OCSMesh). The domain crosses
the antimeridian in the Bering Sea and is meshed in continuous 0-360
longitudes (0 = Greenwich, 180 = Bering Sea).

One YAML **recipe** per mesh: domain polygon, DEM, `hmin`/`hmax`, method,
and a list of refinements, each a shapefile with a target size. The
`akmesh` command checks a recipe on a laptop in seconds, then writes and
submits the batch job that builds the mesh on the HPC.

| recipe | mesh |
|---|---|
| `configs/m5_no_center.yaml` | the recipe of the M70-M74 mesh (2026-11-19, `fast`, 1,701,388 nodes; built then with `bnd_factor` 1.5 and the patched OCSMesh, now 1.0 and OCSMesh main) |
| `configs/m6_hires.yaml` | m5 + 750 m areas from `500m_areas.shp` (to 1500 m over ~10 km) |
| `configs/m7_250m.yaml` | m6 + 250 m areas from `250m_areas.shp` (to the 750 m of `500m_areas` within 2 km); `hmin` 250, `method: exact` |

`inputs/` holds every input file (domain, refinement and clipping polygons,
GEBCO), so a clone has all it needs; the recipes point at it with
`data_dir: ../inputs` (relative to the recipe file). `legacy/AK_test/` is
the script that built the M70 mesh, kept as it was, with its logs and
summary.

## Install

```bash
conda activate <env with ocsmesh and gmsh>     # on Gaea: ocsmesh_mpi_test
pip install -e .                               # optional: job.sh puts this checkout on PYTHONPATH
akmesh --help
```
`akmesh build` and `akmesh hgrid` need OCSMesh main after the antimeridian
work (#267-#271); the machine file's `ocsmesh_path` points at that checkout,
and the build stops with a message on an older OCSMesh.
Without `pip install`, use `PYTHONPATH=<checkout> python -m stofs3dak_mesh.cli`
in place of `akmesh`. `akmesh check` needs geopandas, rasterio, scipy and
matplotlib, but not OCSMesh.

## Workflow

```bash
akmesh check  -c configs/m6_hires.yaml                    # inputs, warnings, preview, node estimate
akmesh submit -c configs/m6_hires.yaml --dry-run          # look at job.sh first
akmesh submit -c configs/m6_hires.yaml                    # sbatch
```
`--data-dir` overrides the recipe's `data_dir`, e.g. to check a recipe on a
laptop against a local copy of the inputs.

**check** reads every input, shifts it to 0-360 and evaluates the recipe on a
2 km grid (`--res`) in the recipe's `metric_crs` with the OCSMesh rules. It prints each
refinement (area, transition distance), the area and node count per size
class, an estimated node count, and notes where a region constraint raises a
finer patch. It writes `preview/<name>/<name>_hfun_preview.png` and a GeoTIFF
of the size field to open in QGIS. Calibration: for `m5_no_center` it
estimates 1,624,212 nodes against 1,701,388 in the built mesh (-4.5 %). The
estimate leaves out the boundary treatment, so it is low for very coarse
meshes; use it to compare recipes.

**submit** makes `<out_root>/<name>_<method>_<YYYYmmdd_HHMM>/` with a copy of
the recipe (`config.yaml`) and `job.sh`, and submits it. The job runs
`akmesh build` there and leaves:
- `<name>.2dm`, `<name>.gr3`: the mesh (EPSG:4326, lon 0-360);
- `<name>_summary.json`: recipe, package and OCSMesh commits, timings, node count;
- `shapes_360/`: the shifted inputs, one shapefile per refinement with its size and rate;
- `akmesh_<jobid>.out/.err`: the SLURM logs.

## Recipe

```yaml
name: AK_m6_hires
data_dir: ../inputs                                  # relative to this file; paths below are taken from here
out_root: /gpfs/.../results                          # optional; default from the machine file
domain: AKdomain_20261014.shp
dem: GEBCO_2026.tif                                  # 0-360, or global -180..180 (read as it is)
hmin: 750
hmax: 3500
method: fast                                         # fast | exact
engine: gmsh                                         # gmsh | triangle
bnd_factor: 1.0                                      # Gmsh 'adapt' boundary spacing = size x this; keep 1.0
metric_crs: "+proj=lcc +lat_1=52.75 +lat_2=71.75 +lat_0=62.25 +lon_0=-171.5 +k_0=1.014049 +ellps=WGS84 +units=m +no_defs"   # where sizes are measured
machine: gaea_c6                                     # stofs3dak_mesh/machines/<name>.yaml, or a path
job: {time: "08:00:00"}                              # optional sbatch overrides
refinements:
  - {name: shelf_150, kind: patch, shp: 150m_contour.shp, size: 1500, rate: 1.48e-5}
  - {name: below_200, kind: region, shp: below_200m_contour.shp, size: 2500, rate: 5.0e-5}
  - {name: hires, kind: patch, shp: 500m_areas.shp, size: 750, rate: 1.0e-4, size_field: size_m}
```

Sizes in m, rates in 1/m, `d` = distance in m from the polygon:

| kind | effect |
|---|---|
| `patch` | `size` inside; `size * (1 + rate*d)` outside (none without a rate). Patches combine with min(): the finest wins. |
| `region` (`value_type: min`, default) | "no finer than `size`": the bound is `size * (1 - rate*d)` outside. |
| `region` (`value_type: max`) | "no coarser than `size`": the bound is `size * (1 + rate*d)` outside. |

OCSMesh applies all patches first, then the regions, then clips to
`[hmin, hmax]`. A `min` region therefore raises any finer patch inside it:
a high-resolution area inside `below_200` (deep water) or `coarse_*` stays at
2500 or 3500 m. `akmesh check` reports this.

`size_field` names a numeric shapefile attribute with a size per polygon
(polygons without a value take `size`); `rate_field` does the same for the
rate. Shapefiles can be in any CRS and in -180..180 or 0-360.

With `method: fast`, OCSMesh evaluates the size function on a raster of
`hmin/2` over the whole domain (750 m for the M70 mesh), so going from
`hmin` 1500 to 750 m makes that raster about 4 times larger.

## From mesh to SCHISM hgrid

```bash
akmesh hgrid -c configs/hgrid_m70.yaml --mesh <results folder>/AK_m6_hires.2dm --submit
akmesh hgrid -c configs/hgrid_m73.yaml --mesh <results folder>/AK_m6_hires.2dm --submit
```
Without `--submit` it runs in the terminal (a few minutes for 1.7 million
nodes). Output in `<results folder>/<name>/`: `<name>.gr3` (SCHISM depth,
positive down, with boundaries), `<name>.ll` (the same file: the mesh is in
lon/lat), `<name>.2dm` and `<name>_summary.json` (nodes changed by each
limit, depth range, boundary sizes).

Steps:
1. open the mesh and orient every element counterclockwise (`order_mesh`);
2. interpolate GEBCO to the nodes (`interp_method`, default linear);
   - `mesh_elevations` (optional): inside the `mask` polygons
     (`stofs_clip_mask.shp`), the elevations of another mesh
     (`stofs_3d_pac_hgrid.2dm`; `.2dm`, `.gr3` or `.ll`, in `data_dir` or a
     full path) replace GEBCO's: the source mesh is clipped to the mask
     (`ocsmesh.utils.clip_mesh_by_shape`) and interpolated linearly on its
     triangles. `values: depth` (positive down; always for `.gr3`) or
     `values: elevation` says what the file holds (required for `.2dm`;
     OCSMesh returns `.2dm` values as they are in the file); the step stops
     if the source matches GEBCO at least twice as well flipped (sign
     inverted). The summary reports the nodes replaced, the change and the
     sign check;
3. elevation limits, all maxima on the elevation (positive up):
   - `max_elevation: -3`: at least 3 m deep everywhere;
   - `max_elevation_areas`: polygons with their own maximum in place of -3
     (`clip_to_zero` 0, `clip_to_five` +5); the highest applies where they overlap;
   - `force_channels`: each polygon at least `|Depth|` m deep (the sign of
     the attribute is ignored; a polygon without a value is skipped and
     reported), to open channels the DEM blocks;
   - `cte_depth` (optional, last): every node inside a polygon of
     `cte_depth.shp` gets the polygon's `Depth` value as its elevation
     (m, negative below MSL: -7 = 7 m deep, 0 = MSL), over everything above;
4. boundaries: everything land (islands as interior boundaries), then the
   mesh edges crossing `open_boundaries` (`bnd1.shp`) become open; each
   boundary type is written largest first.

| recipe | limits |
|---|---|
| `configs/hgrid_m70.yaml` | M70-M72: force channels, -3 m everywhere else |
| `configs/hgrid_m73.yaml` | M73: force channels, 0 m in `clip_to_zero`, +5 m in `clip_to_five`, -3 m elsewhere |
| `configs/hgrid_m74.yaml` | M74: as `hgrid_m73`, written as `hgrid_m74` (made with the polygons of 2026-11-30) |
| `configs/hgrid_m7_250m.yaml` | as `hgrid_m74`, plus STOFS-3D-Pacific elevations (`stofs_3d_pac_hgrid.2dm`) inside `stofs_clip_mask.shp` and the constant elevations of `cte_depth.shp` |

## High-resolution areas

1. Draw the polygons in QGIS into one shapefile (`500m_areas.shp`), with an
   optional numeric field `size_m`.
2. Put it in `inputs/` and commit it.
3. `akmesh check -c configs/m6_hires.yaml`: look at the preview and the notes,
   then adjust sizes and rates.
4. `akmesh submit -c configs/m6_hires.yaml`.

## Machines

`stofs3dak_mesh/machines/gaea_c6.yaml` holds the `#SBATCH` options, the shell
setup (modules, conda env), the OCSMesh checkout to put first on
`PYTHONPATH`, the default `out_root` and the launcher. Another HPC is another
file of the same form.

## Antimeridian

OCSMesh (main after #267-#271) handles the domain across 180 itself:
`akmesh build` gives Geom, Hfun and MeshDriver `lon_convention: 0-360` and
`metric_crs` (default: the Lambert conformal below), passes the DEM as it is (a global
-180..180 GEBCO is shown in 0-360 longitudes by OCSMesh when it is clipped to
the domain; `akmesh hgrid` does the same through `Raster.roll_lon`, with no
copy), and the mesh comes out in EPSG:4326 with 0-360 longitudes. The build
still stops if an element spans more than 90 degrees of longitude. The
earlier workarounds (`force_metric_crs`, the `<stem>_360.tif` DEM copy, the
output wrap) are gone; a recipe with `force_metric_crs` is refused with a
message.

`metric_crs` defaults to a Lambert conformal projection fitted to the domain
(the one OCSMesh `metric_crs: auto` picks), scaled so elements are never
coarser than requested (0.964-1.000 of the size over the domain). Being
conformal, it keeps triangles equilateral on the ground everywhere; EPSG:3338
(Alaska Albers, equal-area) gave the typical triangle north of 72N a 7%
stretch (median longest/shortest edge 1.069 against 1.004, tested on the
recipe 2026-12-08). The M70-M74 meshes used EPSG:3338.

## Tests

```bash
pip install -e .[test]; pytest -q
```
