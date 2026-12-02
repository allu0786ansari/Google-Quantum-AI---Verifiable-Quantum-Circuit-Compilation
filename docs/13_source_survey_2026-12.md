# 13. Public generator survey (2 Dec 2026) and the upgraded from-source notebook

## Leaderboard context

- Rank 1 is now about 35.08 ("Entangled Team"). The public frontier built from public compiled circuits is
  about 33.33–33.40.
- The best portfolio whose three circuits are all generated from published source sits at about 32.3–33.1. Its
  reported values come from other teams' receipts, collected in the GitHub research log
  `Acceleratorer/quantum-circuit-compilation-clean`.

## Where the sources are

Almost every frontier generator is published as a **Kaggle dataset**, not on GitHub. They cannot be fetched from
this workspace. A Kaggle notebook can attach them as inputs and build from them, just as our notebook builds from
GitHub.

| Task | Source | Licence | Documented cost | Independent rebuild | Used |
|---|---|---|---|---|---|
| invsqrt | `dziyanavalenta/q2026-v155-isr-generator` (Quantum 2026, on ThemBones' fork of Syed Asad Ali's generator) | Apache-2.0 | 62,993.5, 39 Q | exp-085: hash `b4ba2126…` matched, 668 s on Kaggle | yes, first |
| invsqrt | Syed Asad Ali 46Q (GitHub `Agnuxo1/qvc-chemistry-compiler`) | Apache-2.0 | 80,163, 46 Q | – | fallback |
| invsqrt | ThemBones generator + recipe (`mliston/vqcc-milestone-generators-32-30740`) | Apache-2.0 | 63,035.5 | – | no (v155 is cheaper) |
| invsqrt | Tony Li `quantum-ai-32-85306-task-generators` | "other" | 61,696 | – | **excluded**: reassembles released circuits byte for byte |
| dqi | `rithvikredrouthu/qcc-milestone-generators` `dqi/` | Apache-2.0 | 3.0945e11, 890 Q, 0 failures | exp-102: both output hashes matched, official PASS | yes, first |
| dqi | Syed Asad Ali 889Q v12 (GitHub) | Apache-2.0 | 3.607e11 | – | fallback |
| dqi | QV2 / mliston combo-m4 | Apache-2.0 | 3.137e11 at the author's salt; 3 value errors at another | exp-089 | no (failures; reads tables extracted from a compiled decoder) |
| dqi | Quantum 2026 v150 / v156 | unclear ("private" in README) | 3.415e11 / 3.390e11 | exp-100 / exp-101 | no (worse than Rithvik) |
| dqi | manwithacat Quantum Voodoo QV-DQI-1 (GitHub) | Apache-2.0 | −0.026 % vs Syed v12 | – | no (negligible) |
| chem | `dziyanavalenta/q2026-v154-chemistry-generator` | **unclear** | 2.563e8 | exp-104: timed out at 2 h; needs up to 6 h | optional, off by default |
| chem | Agnuxo1 `recipes/h14-deep512` (GitHub) | MIT or Apache-2.0 | 2.951e8 | – | yes (default) |
| chem | ThemBones / mliston kit | Apache-2.0 | 2.554e8 | – | **excluded**: loaders are released `.kmx` programs converted to `.kmb`, not built |
| chem | Goodpjw2008 V20 | Apache-2.0 | 2.499e8 | exp-074 | **excluded**: base loaders come from Tony Li's reassembled circuits |

## Expected scores (from receipts; the notebook has not run end to end)

| Configuration | invsqrt ratio | dqi ratio | chem ratio | Overall |
|---|---|---|---|---|
| Previous from-source notebook | 25.91 | 67.76 | 11.37 | ≈ 27.0 |
| **New default** (v155 + Rithvik + Agnuxo1 chem) | 32.97 | 78.98 | 11.37 | **≈ 30.9** |
| New, with the optional v154 chemistry | 32.97 | 78.98 | 13.09 | ≈ 32.4 |

## Risks

- The v155 invsqrt passes with almost no margin: worst error 0.99967 of tolerance. The second-seed check can
  reject it, in which case the notebook falls back to the 46Q generator.
- The Rithvik build needs two documented workarounds: the `syed_complete` alias, and `src/kit.zip` packed from
  `src/kit`. It also needs a `python3.13` name for the interpreter. All three are in the notebook. If the dataset
  layout has changed, the build falls back to Syed v12.
- The two Kaggle sources' generator code was not inspected here: Kaggle cannot be reached from this workspace. The
  provenance check rejects only byte-identical copies. It does not detect reassembly from disassembled stages.
  Those sources' own CREDITS state that no public `.kmb`/`.kmx` is read.

## The notebook (`notebooks/vqcc_from_source.ipynb`)

- Sources are tried in priority order per task. The first one that builds, passes the provenance check and passes
  official verification is kept.
- Hash checks on every source archive and documented output. A hash mismatch is reported; with
  `REQUIRE_HASH_MATCH=True` it is also rejected.
- Second-seed verification for invsqrt and chemistry. `report.json` lists every attempt with its reason.
- Dry run here: stub builders standing in for the third-party builds, quick verification. Missing inputs were
  skipped, a planted copied circuit was rejected, fallback and packaging worked.

## Fix (2 Dec): upstream repository gone

`github.com/Agnuxo1/qvc-chemistry-compiler` stopped being public. The Kaggle run failed at the fallback download
with `could not read Username`. The files the notebook needs are now mirrored unchanged, with their licence and
notice files, in `third_party/qvc-chemistry-compiler/` of our public repository, at commit `aee12ca2…`
(see `MIRROR.md` there). The notebook fetches that commit, and all SHA-256 pins are unchanged. Git no longer prompts
for a password, so a failed fetch fails at once. A preflight step prints which datasets are attached and whether
GitHub is reachable before anything is built.
