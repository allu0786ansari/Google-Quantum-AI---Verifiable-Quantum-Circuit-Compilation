# Mirror of parts of `Agnuxo1/qvc-chemistry-compiler`

The upstream repository (github.com/Agnuxo1/qvc-chemistry-compiler) is no longer publicly reachable (December 2026).
This folder holds, unchanged and at their original relative paths, the files from its commit
`b0b0a4ffb18b13a2faa92972c9c6b737f2d13e78` (14 Nov 2026) that `notebooks/vqcc_from_source.ipynb` builds from:

- `tools/build_chemistry.py`, `tools/reconstruir_quimica.py`, `recipes/h14-deep512/`: Francisco Angulo de Lafuente's
  chemistry loader compiler and recipe (MIT OR Apache-2.0; the recipe includes marculera's Apache-2.0 pipeline,
  see `recipes/h14-deep512/UPSTREAM_*`).
- `studies/compact_invsqrt46/invsqrt_source.zip` and `studies/source_portfolio889/upstream/dqi_source.zip`:
  Syed Asad Ali's Apache-2.0 generator sources (their own LICENSE / NOTICE files are inside the archives).
- `LICENSE`, `LICENSES/`, `NOTICE`, `CITATION.cff`, `CONTRIBUTORS.md`, `docs/LICENSE_POLICY.md`, `vendor/notices/`,
  `vendor/dfthc_refit/LICENSE` and `NOTICE`: the upstream licence and credit files, kept as the licences require.

No file here was modified. The notebook checks the SHA-256 of both archives and of every recipe file before use.
