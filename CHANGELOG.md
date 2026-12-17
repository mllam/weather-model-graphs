# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased](https://github.com/mllam/weather-model-graphs/compare/v0.5.0...HEAD)

## [v0.5.0](https://github.com/mllam/weather-model-graphs/releases/tag/v0.5.0)

This release adds a second mesh node layout, `triangular` (an equilateral
triangle lattice with 6-connectivity, supported for flat, flat-multiscale and
hierarchical graphs), together with a public `MESH_LAYOUT_OPTIONS` constant so
downstream tools such as neural-lam can list the available layouts, and an
option to crop the mesh to the convex hull of the grid coordinates. Connecting
nodes across graphs is now 2-3x faster through vectorised KD-tree queries,
which also fixes wrong edges being created when source nodes are not inserted
in sorted order and two crashes with the `nearest_neighbours` method. In
addition, CI now tests on Python 3.10-3.12 and runs an automated benchmark
regression check on pull requests.

### Added

- Add public `weather_model_graphs.create.MESH_LAYOUT_OPTIONS` constant listing the
  supported `mesh_layout` names, so downstream tools (e.g. neural-lam's
  `create_graph_with_wmg` CLI) can populate their layout choices without
  hardcoding the list. Also used for argument validation and error messages, making
  it the single source of truth for which layouts exist.
  [\#661](https://github.com/mllam/neural-lam/issues/661), @prajwal-tech07
- Add `mesh_layout="triangular"` support to `create_all_graph_components`, using
  `networkx.triangular_lattice_graph` to produce an equilateral-triangle lattice
  with 6-connectivity. Supports all three `m2m_connectivity` modes: `flat`,
  `hierarchical`, and `flat_multiscale`. The lattice is scaled by a single
  factor in both directions, so the triangles stay equilateral for any domain
  shape and `mesh_node_spacing` is the actual distance between neighbouring
  mesh nodes; the lattice is sized to cover the domain, so the outermost nodes
  can sit just outside it. Multi-level meshes anchor every level to the same
  origin, so coarser-level nodes coincide with finer-level ones as multiscale
  connectivity requires. New module `create/mesh/layout/triangular.py` contains
  the coordinate creation functions for triangular meshes.
  [\#80](https://github.com/mllam/weather-model-graphs/issues/80), @prajwal-tech07
- Add `crop_to_grid_nodes_convex_hull` option (in `mesh_layout_kwargs` and the
  `keisler` and `oskarsson_hierarchical` archetypes) to remove mesh nodes lying
  more than one mesh node spacing outside the convex hull of the grid
  coordinates. Not yet supported for `flat_multiscale` (GraphCast) graphs.
  [\#58](https://github.com/mllam/weather-model-graphs/pull/58), @AdMub

### Fixes

- Fix `IndexError` in `connect_nodes_across_graphs` with `nearest_neighbours`
  when `max_num_neighbours` exceeds the number of source nodes; the number of
  neighbours is now clamped to the number of source nodes, with a warning
  logged when this happens. Reported by @vishalharkal15.
  [\#153](https://github.com/mllam/weather-model-graphs/issues/153),
  [\#159](https://github.com/mllam/weather-model-graphs/pull/159) @ArnabOPP
- Fix incorrect source-node mapping in `connect_nodes_across_graphs` where KDTree
  was built from insertion-order nodes but indices resolved against sorted nodes,
  silently creating wrong edges
  [\#82](https://github.com/mllam/weather-model-graphs/issues/82),
  [\#142](https://github.com/mllam/weather-model-graphs/pull/142) @Raj-Taware
- Fix `TypeError: 'numpy.int64' object is not iterable` crash in
  `connect_nodes_across_graphs` when using `method="nearest_neighbours"` with
  `max_num_neighbours=1`
  [\#83](https://github.com/mllam/weather-model-graphs/issues/83),
  [\#142](https://github.com/mllam/weather-model-graphs/pull/142) @Raj-Taware
- Relax `torch-geometric` floor in `pytorch` optional dependencies from
  `>=2.5.3` to `>=2.3.1` to restore compatibility with `neural-lam`.
  [\#152](https://github.com/mllam/weather-model-graphs/pull/152), @harshitthek
- Make `max_num_levels` optional in the multi-level layout primitives
  (`create_multirange_2d_mesh_primitives`, both layouts). It was a required
  positional argument, so calling `create_all_graph_components` with
  `m2m_connectivity="flat_multiscale"` or `"hierarchical"` and without
  `max_num_refinement_levels` raised a `TypeError`, despite the argument being
  documented as optional. Omitting it now creates as many levels as the domain
  allows. The archetypes were unaffected as they always pass the argument.
  [\#92](https://github.com/mllam/weather-model-graphs/pull/92), @prajwal-tech07
- Fix duplicate `coords_crs` condition in `create_all_graph_components` that should check `graph_crs`
  [\#69](https://github.com/mllam/weather-model-graphs/issues/69)

### Maintenance

- Pin the Python version used by `pre-commit` hooks to 3.12, as `black`
  22.3.0 crashes on Python 3.14 (now the default on GitHub runners).
  [\#156](https://github.com/mllam/weather-model-graphs/pull/156), @Joltsy10
- Run the test workflow on Python 3.10, 3.11 and 3.12 (was 3.8, below the
  supported `>=3.10`), install `torch==2.3.0+cpu` instead of `1.8.1+cpu`, and
  update `actions/checkout` and `actions/setup-python`.
  [\#96](https://github.com/mllam/weather-model-graphs/pull/96), @Jayant-kernel
- Add an automated benchmark regression check in CI: the scaling benchmark is
  run on the PR and its base branch back-to-back on the same runner (swapping
  only the library under test), and a sticky pull-request comment reports the
  relative runtime and peak-memory change per grid size. Adds
  `tests/benchmarks/compare.py` and a GitHub Actions workflow; informational
  and non-blocking for now, with a low starting threshold to be calibrated
  against the runner's noise floor.
  [\#144](https://github.com/mllam/weather-model-graphs/issues/144), @prajwal-tech07

## [v0.4.0](https://github.com/mllam/weather-model-graphs/releases/tag/v0.4.0)

This release lays the foundations for introducing new mesh node layouts
(through the `mesh_layout` argument) and for creating graphs for
`neural-lam` (by adding `save.neural_lam.torch_tensors` supporting the `v0.1.0`
`neural-lam` graph format specification). In addition, this release introduces
graph-filtering functionality (based on node and edge features), graph
diagnostics (checking for e.g. unconnected grid nodes) and graph creation
benchmarks (to support future runtime optimisation work).

### Added

- Add `mesh_layout` argument to mesh graph creation functions, with `rectilinear`
  as the first supported layout. Uses a two-step architecture separating coordinate
  creation from connectivity creation, enabling future alternative layouts (e.g. triangular).
  [\#78](https://github.com/mllam/weather-model-graphs/issues/78), @prajwal-tech07
- Add a standalone graph consistency checking tool
  (`wmg.diagnostics.check_graph_consistency`) to ensure structural health, such
  as verifying all grid nodes successfully connect to the mesh
  [\#59](https://github.com/mllam/weather-model-graphs/pull/59), @AdMub
- Add Django-style graph filtering via `filter_graph`, for example to select
  nodes by type (`node__type="mesh"`), edges by component
  (`edge__component="g2m"`), long edges (`edge__len__gt=...`), and spatial
  windows (`node__pos__bbox=(8, 16, 8, 16)`), including combined filters.
  [\#46](https://github.com/mllam/weather-model-graphs/pull/46), @leifdenby & @Joltsy10
- Add `__version__` attribute to the package init
  [\#56](https://github.com/mllam/weather-model-graphs/pull/56) @AdMub
- Add runtime and scaling benchmarks with CLI,
  [\#117](https://github.com/mllam/weather-model-graphs/pull/117), @leifdenby
- Add `wmg.save.to_torch_tensors_on_disk` to save graphs in the neural-lam
  tensor-on-disk format (graph storage spec v0.1.0), tested against
  neural-lam's own graph validator. `wmg.save` is restructured into a package
  (`save.base`, `save.neural_lam.torch_tensors`, `save.neural_lam.deprecated`)
  with all existing entrypoints re-exported unchanged.
  [\#123](https://github.com/mllam/weather-model-graphs/pull/123), @prajwal-tech07
- Add support for writing benchmarking results to json,
  [\#140](https://github.com/mllam/weather-model-graphs/pull/140),
  @yuvraajnarula & @leifdenby

### Deprecated

- `wmg.save.to_pyg` now emits a `DeprecationWarning` and will not be
  maintained going forward; use `wmg.save.to_torch_tensors_on_disk` instead.
  [\#123](https://github.com/mllam/weather-model-graphs/pull/123), @prajwal-tech07

### Maintenance

- Improve isolation of README example tests by executing each code block in an isolated namespace.
  [\#65](https://github.com/mllam/weather-model-graphs/pull/64) @Shristi-Goel
- add `nb-clean` to `pre-commit` config to ensure that committed jupyter
  notebooks have empty output cells (to keep notebook filesizes at minimum),
  [\#146](https://github.com/mllam/weather-model-graphs/pull/146), @leifdenby

## [v0.3.0](https://github.com/mllam/weather-model-graphs/releases/tag/v0.3.0)


### Added

- Add a decoding mask option to only include subset of grid nodes in m2g
  [\#34](https://github.com/mllam/weather-model-graphs/pull/34) @joeloskarsson

- Add test to check python codeblocks in README keep working as code changes
  [\#38](https://github.com/mllam/weather-model-graphs/pull/38) @leifdenby

- Add coords_crs and graph_crs arguments to allow for using lat-lons coordinates
  or other CRSs as input. These are then converted to the specific CRS used when
  constructing the graph.
  [\#32](https://github.com/mllam/weather-model-graphs/pull/32), @joeloskarsson

### Changed

- Change coordinate input to array of shape [N_grid_points, 2] (was previously
  [2, Ny, Nx]), to allow for non-regularly gridded coordinates
  [\#32](https://github.com/mllam/weather-model-graphs/pull/32), @joeloskarsson

### Fixed

- Fix the bug with edgeless nodes being dropped
  [\#51](https://github.com/mllam/weather-model-graphs/pull/51), @pkhalaj, @wi-spang, @krikru

- Fix crash when trying to create flat multiscale graphs with >= 3 levels
  [\#41](https://github.com/mllam/weather-model-graphs/pull/41), @joeloskarsson

- Fix example in README
  [\#38](https://github.com/mllam/weather-model-graphs/pull/38) @leifdenby

### Maintenance

- Update github CI actions, including pre-commit action to fix caching issue
  that lead to tests failing
  [\#48](https://github.com/mllam/weather-model-graphs/pull/48), @leifdenby

- Update github CI actions to fix failing build and deploy of jupyterbook
  [\#49](https://github.com/mllam/weather-model-graphs/pull/49),
  [\#54](https://github.com/mllam/weather-model-graphs/pull/54), @leifdenby

## [v0.2.0](https://github.com/mllam/weather-model-graphs/releases/tag/v0.2.0)

### Added

- added github pull-request template to ease contribution and review process
  [\#18](https://github.com/mllam/weather-model-graphs/pull/18), @joeloskarsson

- Allow for specifying relative distance as `rel_max_dist` when connecting nodes using `within_radius` method.
  [\#19](https://github.com/mllam/weather-model-graphs/pull/19)
  @joeloskarsson

- `save.to_pyg` can now handle any number of 1D or 2D edge or node features when
  converting pytorch-geometric `Data` objects to `torch.Tensor` objects.
  [\#31](https://github.com/mllam/weather-model-graphs/pull/31)
  @maxiimilian

- Add containing_rectangle graph connection method for m2g edges
  [\#28](https://github.com/mllam/weather-model-graphs/pull/28)
  @joeloskarsson

### Changed

- Create different number of mesh nodes in x- and y-direction.
  [\#21](https://github.com/mllam/weather-model-graphs/pull/21)
  @joeloskarsson

- Changed the `refinement_factor` argument into two: a `grid_refinement_factor` and a `level_refinement_factor`.
  [\#19](https://github.com/mllam/weather-model-graphs/pull/19)
  @joeloskarsson

- Connect grid nodes only to the bottom level of hierarchical mesh graphs.
  [\#19](https://github.com/mllam/weather-model-graphs/pull/19)
  @joeloskarsson

- Change default archetypes to match the graph creation from neural-lam.
  [\#19](https://github.com/mllam/weather-model-graphs/pull/19)
  @joeloskarsson

### Fixed

- Fix `attribute` keyword bug in save function
  [\#35](https://github.com/mllam/weather-model-graphs/pull/35)
  @joeloskarsson

- Fix wrong number of mesh levels when grid is multiple of refinement factor
  [\#26](https://github.com/mllam/weather-model-graphs/pull/26)
  @joeloskarsson

### Maintenance

- Ensure that cell execution doesn't time out when building jupyterbook based
  documentation [\#25](https://github.com/mllam/weather-model-graphs/pull/25),
  @leifdenby

## [v0.1.0](https://github.com/mllam/weather-model-graphs/releases/tag/v0.1.0)

First tagged release of `weather-model-graphs` which includes functionality to
create three graph archetypes (Keisler nearest-neighbour, GraphCast multi-range
and Oskarsson hierarchical graphs) deliniating the different connectivity
options, background on graph-based data-driven models, 2D plotting utilities,
JupyterBook based documentation. In this version the graph assumes grid
coordinates are Cartesian coordinates.
