# %% [markdown]
# # VQCC: every circuit built from open-source generators, best verified build per task
#
# This notebook downloads **no finished circuit**. For each task it builds circuits from published, licensed
# generator **source code**, checks each one with the **official verifiers**, and keeps the cheapest build that
# passes. If a build fails, does not reproduce, or fails verification, the next source in the list is used.
#
# ## Credits (the generators are other people's work)
#
# | Task | Source (priority order) | Authors | Licence | Documented cost |
# |---|---|---|---|---|
# | invsqrt | `q2026-v155-isr-generator` (Kaggle dataset `dziyanavalenta/q2026-v155-isr-generator`) | team Quantum 2026, on team ThemBones' generator, a fork of Syed Asad Ali's generator | Apache-2.0 | 62,993.5 (39 qubits) |
# | invsqrt | 46-qubit generator `invsqrt_source.zip` (`Agnuxo1/qvc-chemistry-compiler`, mirrored in our repo) | Syed Asad Ali and his AI-agent team | Apache-2.0 | 80,163 (46 qubits) |
# | dqi | `qcc-milestone-generators/dqi` (Kaggle dataset `rithvikredrouthu/qcc-milestone-generators`) | Rithvik Redrouthu, on Syed Asad Ali's decoder source | Apache-2.0 | 3.0945e11 (890 qubits, 0 failures) |
# | dqi | 889-qubit decoder generator `dqi_source.zip` (`Agnuxo1/qvc-chemistry-compiler`, mirrored in our repo) | Syed Asad Ali and his AI-agent team | Apache-2.0 | 3.607e11 (889 qubits) |
# | dfthcsos | optional: `q2026-v154-chemistry-generator` (Kaggle dataset `dziyanavalenta/q2026-v154-chemistry-generator`) | team Quantum 2026 | see note below | 2.563e8 |
# | dfthcsos | (8, 143, 44) table + GF(2) product-plan loader compiler `recipes/h14-deep512` (`Agnuxo1/qvc-chemistry-compiler`, mirrored in our repo) | Francisco Angulo de Lafuente; loader design after mrmeows, somejoint, kirilltym, marculera | MIT or Apache-2.0 | 2.951e8 |
#
# Each source names further upstream authors in its own LICENSE / NOTICE / CREDITS files (Syed Asad Ali first,
# team ThemBones, Atakan Aldemir and co-authors, James Day, manwithacat and others); keep those files and this
# table if you share the notebook. The kickmix engine and the verifiers are Google Quantum AI's competition data.
#
# **Licence note for the optional chemistry source.** The v154 chemistry archive includes Apache-2.0 licences
# for its Syed Asad Ali and ThemBones parts, but its README calls the bundle "private" and the licence of the
# Quantum 2026 additions is not stated. It is therefore **off by default**; switch it on only after you have
# confirmed its licence. Its build also takes 2-6 hours.
#
# ## What is ours in this notebook
#
# Source selection with automatic fallback, pinned SHA-256 checks of every source archive and documented output,
# a provenance check (no built circuit may be byte-identical to a compiled file shipped in the sources or the
# inputs), official verification with a second seed, best-of selection by official cost, and the packaging.
# **No circuit-level technique of our own is applied**; section 7 lists what we tried.
#
# ## How to run on Kaggle
# 1. *Add input → Competition*: this competition.
# 2. *Add input → Datasets*: `dziyanavalenta/q2026-v155-isr-generator` and `rithvikredrouthu/qcc-milestone-generators`
#    (optional, licence permitting: `dziyanavalenta/q2026-v154-chemistry-generator`).
# 3. Turn **Internet on**: the fallback sources and the default chemistry come from GitHub (our repository's
#    unchanged mirror of `Agnuxo1/qvc-chemistry-compiler`, which is no longer public). Section 2 prints which
#    sources are attached and reachable before anything is built.
# 4. Run all (about 1.5-3 hours; add 2-6 hours with the optional chemistry source).
# 5. Upload `/kaggle/working/submission.zip` on the Submit page.
#
# Expected with the default settings: invsqrt 62,993.5, dqi 3.0945e11, dfthcsos 2.951e8 → overall about **30.9**
# (about **32.4** with the optional chemistry source). These come from the sources' published receipts and an
# independent rebuild of each on Kaggle; this notebook as a whole has not been run yet.

# %%
# ---- Settings ---------------------------------------------------------------
CANDIDATES = {                     # tried in order; a source whose input is not attached is skipped
    'invsqrt': ['v155_isr', 'syed46'],
    'dqi': ['rithvik_dqi', 'syed889'],
    'dfthcsos': ['agnuxo1_h14'],   # put 'q2026_v154_chem' first only after checking its licence (see above)
}
VERIFY = 'full'                    # 'full': official verification; 'quick': reduced checks for a dry run
SECOND_SALT = 'vqcc-second-seed'   # also verify invsqrt and chemistry with other measurement outcomes ('' = skip)
DQI_SECOND_SALT = False            # a second full dqi verification (about as long as the first)
REQUIRE_HASH_MATCH = False         # True: reject a build that differs from its documented SHA-256 even if it verifies
CHEM_V154_TIMEOUT_H = 6.0
# Fallback sources. The original repository (github.com/Agnuxo1/qvc-chemistry-compiler, commit b0b0a4f) is no longer
# public; its files are mirrored unchanged, with their licences, in third_party/qvc-chemistry-compiler of our repository.
SOURCE_REPO = 'https://github.com/allu0786ansari/Google-Quantum-AI---Verifiable-Quantum-Circuit-Compilation.git'
SOURCE_COMMIT = 'aee12ca2f67e5355edf2538883dc0e1807eef3d0'
SOURCE_SUBDIR = 'third_party/qvc-chemistry-compiler'
SOURCE_DIR = None                  # a folder holding those files (e.g. an attached dataset), to skip the download
LOCAL_DATA = None                  # only outside Kaggle: folder with verifiers/, kickmix/ and sample_submission/

# Pinned inputs and documented outputs
V155 = dict(file='isr_source_targz.bin', hint='v155', bytes=2_130_989,
            sha='5d34399e677402091cd18505637c88711dcce9a64ad66e594f1dd1e8651ef405',
            out='b4ba2126a1ac435af2ab4e8e8394eb79bdf9dfae1ccb2aad06e5fad177e47608')
RITHVIK = dict(hint='qcc-milestone-generators', out_name='dqi_175a61e31f5a.kmb',
               out='175a61e31f5ac33e2869c2d945caf194c12e1011a50588855e71546b16042099')
V154_CHEM = dict(file='chemistry_source_targz.bin', hint='v154-chemistry',
                 sha='cbfc4d50ce5a8a9750019b256ca349e8192bf2102e8046cbb5f1b80b88bf24d0')
GITHUB_PINNED = {
    'studies/compact_invsqrt46/invsqrt_source.zip': '7d9801ae20e942dba2211a656bba6014a0a16d57da534c0b60328d1c5d9d8254',
    'studies/source_portfolio889/upstream/dqi_source.zip': '49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763',
}
GITHUB_OUT = {'syed46': '321aff83636214196daa9cbc9dcc9c5e12a155bcff8d9989e98b8cee40935177',
              'syed889': '7cbe8ecf6f6e9743529b574f019504bb1712ce06fbb570c719ce9d9e2c914cd9'}
CHEM_RECIPE = 'recipes/h14-deep512'
EXPECTED_COST = {'v155_isr': 62993.5, 'syed46': 80163, 'rithvik_dqi': 3.0945e11, 'syed889': 3.607e11,
                 'q2026_v154_chem': 2.5633e8, 'agnuxo1_h14': 2.9513e8}

# %% [markdown]
# ## 1. Setup

# %%
import fnmatch
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import types
import zipfile
from fractions import Fraction
from pathlib import Path, PurePosixPath

COMPETITION = 'google-verifiable-quantum-circuit-compilation'
MARKER = Path('verifiers') / 'invsqrt' / 'verify_submission_invsqrt.py'
BASELINE_SCORE = {'invsqrt': 2076774.23, 'dqi': 24439397322564.6, 'dfthcsos': 3355599588.3155375}
INPUT = Path('/kaggle/input')


def walk_files(root, max_depth=10):
    root = Path(root)
    if not root.is_dir():
        return
    base = len(root.parts)
    for folder, dirs, files in os.walk(root, followlinks=True):
        if len(Path(folder).parts) - base >= max_depth:
            dirs[:] = []
        for f in files:
            yield Path(folder) / f


def find_data_root():
    roots = [LOCAL_DATA, os.environ.get('VQCC_DATA')]
    try:
        import kagglehub
        roots.append(kagglehub.competition_download(COMPETITION))
    except Exception as ex:
        print(f'kagglehub competition download failed: {type(ex).__name__}')
    roots.append(INPUT)
    for r in roots:
        if not r or not Path(r).expanduser().exists():
            continue
        r = Path(r).expanduser().resolve()
        if (r / MARKER).exists():
            return r
        for f in walk_files(r):
            if f.name == MARKER.name and f.parent.name == 'invsqrt' and f.parent.parent.name == 'verifiers':
                return f.parents[2]
    raise FileNotFoundError('Competition data not found: add the competition as input.')


def load_kickmix(data_root):
    api = ('CircuitBuilder', 'Circuit', 'GF2Field')
    try:
        import kickmix
        if all(hasattr(kickmix, a) for a in api):
            return kickmix
    except ImportError:
        pass
    sys.modules.pop('kickmix', None)
    for so in [f for r in (data_root, INPUT) for f in walk_files(r) if fnmatch.fnmatch(f.name, 'kickmix*.so')]:
        try:
            spec = importlib.util.spec_from_file_location('kickmix', so)
            module = importlib.util.module_from_spec(spec)
            sys.modules['kickmix'] = module
            spec.loader.exec_module(module)
            if all(hasattr(module, a) for a in api):
                return module
        except Exception:
            pass
        sys.modules.pop('kickmix', None)
    raise ImportError(f'kickmix not usable with Python {sys.version.split()[0]}')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, cwd=None, env=None, timeout=3600, log=None):
    """Run a build command; on failure keep the log and raise."""
    t0 = time.time()
    res = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    out = res.stdout + res.stderr
    if log:
        Path(log).write_text(out)
    print(f'   {" ".join(str(c) for c in cmd[:3])} ... exit {res.returncode} ({time.time() - t0:.0f}s)')
    if res.returncode:
        print(out[-3000:])
        raise RuntimeError(f'build step failed (full log: {log})')
    return out


def clean_env(engine_path=False, single_thread=False, **extra):
    """The build environment without credentials; each source gets exactly the settings its documented build used."""
    env = {k: v for k, v in os.environ.items()
           if not (k.upper() == 'KAGGLE_USERNAME' or k.upper().endswith('_KEY') or k.upper().startswith('SSH_')
                   or any(m in k.upper() for m in ('TOKEN', 'SECRET', 'PASSWORD', 'CREDENTIAL')))}
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    if engine_path:
        env['PYTHONPATH'] = os.pathsep.join([str(ENGINE), str(VERIFIERS)])
    if single_thread:
        env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env.pop('PYTHONOPTIMIZE', None)
    env.update({k: str(v) for k, v in extra.items()})
    return env


DATA = find_data_root()
VERIFIERS = DATA / 'verifiers'
ENGINE = DATA / 'kickmix'
assert (ENGINE / 'kickmix.so').exists(), f'{ENGINE}/kickmix.so not found (the generators need the competition engine)'
km = load_kickmix(DATA)
sys.path.insert(0, str(VERIFIERS))
OUT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('output_from_source').resolve()
WORK = Path(tempfile.mkdtemp(prefix='vqcc_build_'))      # large build files stay out of /kaggle/working
SUB = OUT / 'submission'
if SUB.exists():
    shutil.rmtree(SUB)
(SUB / 'dfthcsos').mkdir(parents=True)
print('data:', DATA, '| Python', sys.version.split()[0], '| cpus', os.cpu_count(), '| work', WORK)

# %% [markdown]
# ## 2. Locating sources, integrity and provenance checks

# %%
_found = {}


def find_input_file(name, hint, sha=None):
    """An attached input file, found by name anywhere under /kaggle/input and confirmed by its pinned SHA-256
    (so the dataset's mount path does not matter)."""
    key = (name, sha)
    if key not in _found:
        hits = [p for p in walk_files(INPUT, 14) if p.name == name]
        if sha:
            hits = [p for p in hits if sha256(p) == sha]
        if len(hits) > 1:
            hits = [p for p in hits if hint in p.as_posix()] or hits[:1]
        _found[key] = hits[0] if hits else None
    return _found[key]


def find_input_dir(dirname, marker, hint, must_have=()):
    """An attached source folder, found by its layout (a `dirname` folder holding `marker` and `must_have`)."""
    key = (dirname, marker, tuple(must_have))
    if key not in _found:
        hits = sorted({p.parent for p in walk_files(INPUT, 14)
                       if p.name == marker and p.parent.name == dirname
                       and all((p.parent / m).exists() for m in must_have)})
        if len(hits) > 1:
            hits = [p for p in hits if hint in p.as_posix()] or hits[:1]
        _found[key] = hits[0] if hits else None
    return _found[key]


def show_inputs(depth=4, limit=60):
    """Print the folders under /kaggle/input, to see where Kaggle mounted the attached datasets."""
    shown = 0
    for folder, dirs, files in os.walk(INPUT, followlinks=True):
        level = len(Path(folder).relative_to(INPUT).parts)
        if level >= depth:
            dirs[:] = []
        print('   ' + '  ' * level + (Path(folder).name or str(INPUT)) + f'/  ({len(files)} files)')
        shown += 1
        if shown >= limit:
            print('   ...')
            return


def safe_untar(archive, dest):
    """Extract a .tar.gz, refusing absolute paths, '..' and links that leave the folder."""
    dest.mkdir(parents=True)
    root = dest.resolve()
    with tarfile.open(archive, 'r:gz') as t:
        for m in t.getmembers():
            rel = PurePosixPath(m.name)
            if rel.is_absolute() or '..' in rel.parts:
                raise RuntimeError(f'unsafe path in {archive.name}: {m.name}')
            if (m.issym() or m.islnk()) and not (dest / rel.parent / m.linkname).resolve().is_relative_to(root):
                raise RuntimeError(f'unsafe link in {archive.name}: {m.name}')
        if hasattr(tarfile, 'data_filter'):
            t.extractall(dest, filter='data')
        else:
            t.extractall(dest)
    return dest


_repo = None


def github_repo():
    """The pinned GitHub repository with the fallback sources (fetched only when needed)."""
    global _repo
    if _repo is None:
        if SOURCE_DIR:
            _repo = Path(SOURCE_DIR)
        else:
            clone = WORK / 'github_sources'
            clone.mkdir()
            env = dict(os.environ, GIT_TERMINAL_PROMPT='0')     # fail at once instead of asking for a password
            try:
                run(['git', 'init', '-q'], cwd=clone, env=env)
                run(['git', 'remote', 'add', 'origin', SOURCE_REPO], cwd=clone, env=env)
                run(['git', 'fetch', '-q', '--depth', '1', 'origin', SOURCE_COMMIT], cwd=clone, env=env, timeout=900)
                run(['git', 'checkout', '-q', 'FETCH_HEAD'], cwd=clone, env=env)
            except RuntimeError as ex:
                raise RuntimeError(f'could not download {SOURCE_REPO} at {SOURCE_COMMIT[:12]}: is Internet on in the '
                                   'notebook settings (Session options -> Internet)?') from ex
            _repo = clone / SOURCE_SUBDIR
        for rel, want in GITHUB_PINNED.items():
            got = sha256(_repo / rel)
            assert got == want, f'{rel}: SHA-256 {got} differs from the pinned {want}'
    return _repo


def compiled_inventory(tree):
    """Every compiled circuit file (.kmb / .kmx) shipped inside a source tree, with its size."""
    files = [p for p in walk_files(tree, 30) if p.suffix.lower() in ('.kmb', '.kmx')]
    return {str(p.relative_to(tree)): p.stat().st_size for p in files}


def assert_not_a_copy(built_files, trees):
    """Provenance check: a built circuit must not be byte-identical to any compiled file in the sources or inputs."""
    sizes = {}
    for tree in list(trees) + [INPUT]:
        for p in walk_files(tree, 30):
            if p.suffix.lower() in ('.kmb', '.kmx'):
                sizes.setdefault(p.stat().st_size, []).append(p)
    for f in built_files:
        h = sha256(f)
        for other in sizes.get(f.stat().st_size, []):
            if other.resolve() != f.resolve() and sha256(other) == h:
                raise RuntimeError(f'{f.name} is byte-identical to the shipped file {other}: a copy, not a build')


def preflight():
    """Say up front which sources can run, so a missing input is visible before hours of building."""
    have = {'v155_isr': find_input_file(V155['file'], V155['hint'], V155['sha']) is not None,
            'rithvik_dqi': find_input_dir('dqi', 'build.sh', RITHVIK['hint'], ('src/gen/syed',)) is not None,
            'q2026_v154_chem': find_input_file(V154_CHEM['file'], V154_CHEM['hint'], V154_CHEM['sha']) is not None}
    for task, names in CANDIDATES.items():
        for n in names:
            if n in have:
                print(f'{task:9} {n:16} {"attached" if have[n] else "NOT ATTACHED (Add input -> Datasets), will be skipped"}')
            else:
                print(f'{task:9} {n:16} from GitHub (needs Internet on)')
    first_missing = [names[0] for names in CANDIDATES.values() if names[0] in have and not have[names[0]]]
    if first_missing:
        print(f'\nWARNING: the best source is not attached for {first_missing}; the result will be lower than expected '
              '(about 27 instead of about 31). Attach the datasets named in the first cell. Inputs found now:')
        show_inputs()
    if SOURCE_DIR is None:
        r = subprocess.run(['git', 'ls-remote', SOURCE_REPO, 'HEAD'], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
        print('GitHub fallback sources:', 'reachable' if r.returncode == 0 else
              'NOT reachable: turn Internet on (Session options -> Internet) or set SOURCE_DIR')


preflight()

# %% [markdown]
# ## 3. Builders: each runs its generator exactly as its authors document it
#
# Each returns the built circuit (or the chemistry folder), the documented SHA-256 (or None), and the source trees
# for the provenance check.

# %%
def build_v155_isr():
    arch = find_input_file(V155['file'], V155['hint'], V155['sha'])
    if arch is None:
        raise LookupError('dataset dziyanavalenta/q2026-v155-isr-generator is not attached (no isr_source_targz.bin '
                          'with the pinned SHA-256 under /kaggle/input)')
    assert arch.stat().st_size == V155['bytes'], 'v155 source archive differs from the pinned release'
    src = safe_untar(arch, WORK / 'v155' / 'src')
    package = src / 'isr_source'
    assert (package / 'build.py').is_file(), 'v155 release has no isr_source/build.py'
    out = WORK / 'v155' / 'build'
    run([sys.executable, '-B', package / 'build.py', out], cwd=package, env=clean_env(VERIFY='0', S5LEND='1'),
        timeout=3 * 3600, log=WORK / 'v155_build.log')
    return out / 'invsqrt.kmb', V155['out'], [src]


def build_syed46():
    repo = github_repo()
    dest = WORK / 'syed46'
    with zipfile.ZipFile(repo / 'studies/compact_invsqrt46/invsqrt_source.zip') as z:
        z.extractall(dest / 'src')
    script = next((dest / 'src').rglob('build.sh'))
    (dest / 'out').mkdir()
    (dest / 'tmp').mkdir()
    run(['bash', script, ENGINE, VERIFIERS, dest / 'out'], env=clean_env(PY=sys.executable, WORK=dest / 'tmp'),
        timeout=2 * 3600, log=WORK / 'syed46_build.log')
    return dest / 'out' / 'invsqrt.kmb', GITHUB_OUT['syed46'], [dest / 'src']


def build_rithvik_dqi():
    source = find_input_dir('dqi', 'build.sh', RITHVIK['hint'], ('src/gen/syed',))
    if source is None:
        raise LookupError('dataset rithvikredrouthu/qcc-milestone-generators is not attached')
    root = WORK / 'rithvik'
    build_src = root / 'dqi'
    shutil.copytree(source, build_src)
    for p in walk_files(build_src, 30):                     # the dataset mount is read-only; the copy must be writable
        p.chmod(p.stat().st_mode | 0o200)
    # Two conveniences the published snapshot lacks (as documented in an independent rebuild): the Syed source
    # tree under the alias one adapter imports, and src/kit.zip packed from src/kit. No circuit is introduced.
    alias = build_src / 'src/gen/snap/gapb-simple-middle/syed_complete'
    if not alias.exists():
        shutil.copytree(build_src / 'src/gen/syed', alias)
    kit = build_src / 'src/kit'
    if kit.is_dir():
        with zipfile.ZipFile(build_src / 'src/kit.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(kit.rglob('*')):
                if p.is_file():
                    z.write(p, p.relative_to(kit).as_posix())
    verifiers = root / 'verifiers'
    shutil.copytree(VERIFIERS, verifiers)
    shutil.copyfile(ENGINE / 'kickmix.so', verifiers / 'dqi' / 'kickmix.so')
    bindir = root / 'bin'                                   # build.sh asks for a python3.13 beside PY
    bindir.mkdir()
    (bindir / 'python3.13').symlink_to(sys.executable)
    (bindir / 'python').symlink_to(sys.executable)
    out = root / 'out'
    env = clean_env(engine_path=True, PY=bindir / 'python3.13', VERIFIERS=verifiers, KEEP='1')
    env['PATH'] = f'{bindir}{os.pathsep}{env.get("PATH", "")}'
    run(['bash', build_src / 'build.sh', out], cwd=build_src, env=env, timeout=3 * 3600, log=WORK / 'rithvik_build.log')
    return out / RITHVIK['out_name'], RITHVIK['out'], [build_src]


def build_syed889():
    repo = github_repo()
    dest = WORK / 'syed889'
    with zipfile.ZipFile(repo / 'studies/source_portfolio889/upstream/dqi_source.zip') as z:
        z.extractall(dest / 'src')
    script = next((dest / 'src').rglob('build.sh'))
    (dest / 'out').mkdir()
    (dest / 'tmp').mkdir()
    run(['bash', script, ENGINE, VERIFIERS, dest / 'out'], env=clean_env(PY=sys.executable, WORK=dest / 'tmp'),
        timeout=3 * 3600, log=WORK / 'syed889_build.log')
    return dest / 'out' / 'dqi.kmb', GITHUB_OUT['syed889'], [dest / 'src']


def build_q2026_v154_chem():
    arch = find_input_file(V154_CHEM['file'], V154_CHEM['hint'], V154_CHEM['sha'])
    if arch is None:
        raise LookupError('dataset dziyanavalenta/q2026-v154-chemistry-generator is not attached (no '
                          'chemistry_source_targz.bin with the pinned SHA-256 under /kaggle/input)')
    src = safe_untar(arch, WORK / 'v154chem' / 'src')
    roots = [p.parent for p in walk_files(src, 12)
             if p.name == 'build.py' and (p.parent / 'BUILD.json').is_file() and (p.parent / 'README.md').is_file()]
    assert len(roots) == 1, f'expected one build.py in the v154 chemistry release, found {len(roots)}'
    out = WORK / 'v154chem' / 'built'
    run([sys.executable, '-B', roots[0] / 'build.py', out], cwd=roots[0], env=clean_env(engine_path=True, single_thread=True),
        timeout=int(CHEM_V154_TIMEOUT_H * 3600), log=WORK / 'v154chem_build.log')
    return out / 'dfthcsos', None, [src]


def build_agnuxo1_h14():
    repo = github_repo()
    assert (repo / CHEM_RECIPE / 'manifest.json').exists() and (repo / 'tools' / 'build_chemistry.py').exists()
    out = WORK / 'agnuxo1_chem'
    run([sys.executable, repo / 'tools' / 'build_chemistry.py', out, '--recipe', repo / CHEM_RECIPE,
         '--data', DATA, '--runtime', ENGINE], timeout=2 * 3600, log=WORK / 'agnuxo1_chem_build.log')
    return out, None, [repo / CHEM_RECIPE]


BUILDERS = {'v155_isr': build_v155_isr, 'syed46': build_syed46, 'rithvik_dqi': build_rithvik_dqi,
            'syed889': build_syed889, 'q2026_v154_chem': build_q2026_v154_chem, 'agnuxo1_h14': build_agnuxo1_h14}

# %% [markdown]
# ## 4. Official verification

# %%
from invsqrt import verify_submission_invsqrt as VINV
from dfthcsos.verify import verify as verify_chem


def load_dqi_verifier():
    """The official dqi verifier; only the reaction-depth report (not part of the score) is skipped, to save memory."""
    path = VERIFIERS / 'dqi' / 'verify_submission_dqi.py'
    mod = types.ModuleType('vdqi')
    mod.__file__ = str(path)
    sys.modules['vdqi'] = mod
    exec(compile(path.read_text().replace('circuit.reaction_depth()', '-1'), str(path), 'exec'), mod.__dict__)
    return mod


VDQI = load_dqi_verifier()
R_ZERO = math.log(2) / -math.log(0.5 + 2 * math.sqrt(1 - 2 ** (-128 / 102400)))
WORKERS = os.cpu_count() or 1


def timed(label, fn):
    t0 = time.time()
    r = fn()
    print(f'   {label}: PASS ({time.time() - t0:.0f}s)')
    return r


def verify_invsqrt(path):
    c = km.Circuit.from_file(str(path), format='kmb')
    if VERIFY == 'full':
        spec = VINV.ProblemSpecInvSqrt.for_n_p(10)
        r = timed('full, default seed', lambda: VINV.verify(c, spec, max_workers=WORKERS))
        if SECOND_SALT:
            timed('full, second seed', lambda: VINV.verify(c, spec, salt=SECOND_SALT, max_workers=WORKERS))
        score = r['score']
    else:
        spec = VINV.ProblemSpecInvSqrt(width=22, max_x=65536, beta=Fraction(1), precision_bits=24, shots_per_x=4,
                                       system_qubits=0)
        r = timed('quick (x <= 65,536)', lambda: VINV.verify(c, spec, batch_size=256, max_workers=WORKERS))
        score = r['num_qubits'] * (r['toffoli_count'] + (r['t_count'] + r['rotation_count'] * 28.0) / 4)
    return dict(score=score, qubits=r['num_qubits'], toffolis=r['toffoli_count'], rotations=r['rotation_count'])


def verify_dqi(path):
    c = km.Circuit.from_file(str(path), format='kmb')
    w = min(4, WORKERS)
    if VERIFY == 'full':
        spec = VDQI.ProblemSpecDQI.benchmark_instance()
        r = timed('full, 102,400 shots', lambda: VDQI.verify(c, spec, max_workers=w))
        if DQI_SECOND_SALT:
            timed('full, second seed', lambda: VDQI.verify(c, spec, salt=SECOND_SALT or 'vqcc-second-seed', max_workers=w))
        score = r['score']
    else:
        r = timed('quick, 1,024 shots', lambda: VDQI.verify(c, VDQI.ProblemSpecDQI.benchmark_instance(num_shots=1024),
                                                            max_workers=w, log2_delta=-1.0))
        assert r['value_errors'] + r['phase_errors'] == 0, 'failing shots in the quick check'
        score = R_ZERO * r['num_qubits'] ** 2 * r['toffoli_count']
    return dict(score=score, qubits=r['num_qubits'], toffolis=r['toffoli_count'],
                failures=r['value_errors'] + r['phase_errors'])


def verify_dfthcsos(folder):
    r = timed('full, default seed', lambda: verify_chem(str(folder)))
    if SECOND_SALT:
        timed('full, second seed', lambda: verify_chem(str(folder), salt=SECOND_SALT))
    return dict(score=r['score'], lambda_eff=r['lambda_eff'], toffolis=r['toffoli_count'], qubits=r['num_qubits'])


VERIFY_FN = {'invsqrt': verify_invsqrt, 'dqi': verify_dqi, 'dfthcsos': verify_dfthcsos}


def chem_files(folder):
    angle = sorted(Path(folder).glob('angle_k_*.kmb'), key=lambda f: int(f.stem.split('_')[-1]))
    assert angle and [int(f.stem.split('_')[-1]) for f in angle] == list(range(len(angle))), 'angle_k files incomplete'
    assert (Path(folder) / 'submission.npz').exists(), 'submission.npz missing'
    return angle

# %% [markdown]
# ## 5. Build, check and verify each task; keep the first source that passes
#
# Sources are listed best-first, so the first one that builds, passes the provenance check and passes official
# verification is also the cheapest available. Every failure is recorded with its reason.

# %%
REPORT, ATTEMPTS = {}, {}
for task, names in CANDIDATES.items():
    print(f'\n=== {task}')
    ATTEMPTS[task] = []
    for name in names:
        t0 = time.time()
        rec = {'source': name, 'expected_cost': EXPECTED_COST.get(name)}
        try:
            print(f'-- {name}: build')
            built, want, trees = BUILDERS[name]()
            rec['compiled_files_in_source'] = sum(len(compiled_inventory(t)) for t in trees)
            files = chem_files(built) if task == 'dfthcsos' else [built]
            assert all(f.is_file() for f in files), f'build produced no {built}'
            assert_not_a_copy(files, trees)
            if want is not None:
                rec['sha256'] = got = sha256(built)
                rec['documented_build'] = got == want
                if got != want:
                    msg = f'{built.name} differs from the documented build ({got[:12]} vs {want[:12]})'
                    if REQUIRE_HASH_MATCH:
                        raise RuntimeError(msg)
                    print('   note:', msg, '- the verifier decides')
            print(f'-- {name}: verify')
            result = VERIFY_FN[task](built)
            rec.update(status='PASS', **result)
        except LookupError as ex:
            rec.update(status='skipped', reason=str(ex))
            print('   skipped:', ex)
        except Exception as ex:
            rec.update(status='failed', reason=f'{type(ex).__name__}: {ex}'[:500])
            print('   FAILED:', rec['reason'])
            traceback.print_exc(limit=2)
        rec['seconds'] = round(time.time() - t0)
        ATTEMPTS[task].append(rec)
        if rec['status'] == 'PASS':
            if task == 'dfthcsos':
                for f in files + [Path(built) / 'submission.npz']:
                    shutil.copy(f, SUB / 'dfthcsos' / f.name)
            else:
                shutil.copy(built, SUB / f'{task}.kmb')
            REPORT[task] = dict(result, source=name)
            print(f'   -> {task} from {name}: cost {result["score"]:,.6g}')
            break
    if task not in REPORT:
        raise RuntimeError(f'no source for {task} built and verified; see ATTEMPTS[{task!r}] and the logs in {WORK}')

# %% [markdown]
# ## 6. Package and report

# %%
ratios = {t: BASELINE_SCORE[t] / REPORT[t]['score'] for t in BASELINE_SCORE}
overall = math.prod(ratios.values()) ** (1 / 3)
print(f'{"task":10} {"source":16} {"score":>16} {"ratio":>8}')
for t in BASELINE_SCORE:
    print(f'{t:10} {REPORT[t]["source"]:16} {REPORT[t]["score"]:16,.6g} {ratios[t]:8.3f}')
print(f'\nestimated overall score: {overall:.4f}' + ('' if VERIFY == 'full' else '  (quick estimate)'))

zip_path = OUT / 'submission.zip'
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f in sorted(SUB.rglob('*')):
        if f.is_file():
            z.write(f, f.relative_to(SUB).as_posix())
with zipfile.ZipFile(zip_path) as z:
    names = set(z.namelist())
n_angle = len([n for n in names if n.startswith('dfthcsos/angle_k_')])
assert {'invsqrt.kmb', 'dqi.kmb', 'dfthcsos/submission.npz'} <= names
assert sorted(n for n in names if n.startswith('dfthcsos/angle_k_')) == sorted(f'dfthcsos/angle_k_{i}.kmb' for i in range(n_angle))
json.dump(dict(tasks=REPORT, attempts=ATTEMPTS, ratios=ratios, overall=overall, verify=VERIFY,
               fallback_source_commit=SOURCE_COMMIT, submission_zip_sha256=sha256(zip_path)),
          open(OUT / 'report.json', 'w'), indent=1, default=str)
shutil.rmtree(SUB, ignore_errors=True)
shutil.rmtree(WORK, ignore_errors=True)
print(f'{zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB, {len(names)} files); details in report.json')

# %% [markdown]
# ## 7. Our own additions (status)
#
# | Addition | Status | Measured so far |
# |---|---|---|
# | Source selection with fallback, provenance check, second-seed verification (sections 2-5) | in this notebook | protects the submission; does not change any circuit |
# | Chemistry: sensitivity-weighted coding of bit 1 of the angle words, then a refit of the weights | tested, does not work in this form | coding 15 of the 75 columns raises the two-body error from 20 to 43 mHa; a weight-only refit recovers 39 mHa (limit 20); it needs a retraining of the vectors with the code built in |
# | Our own decoder (fixed-schedule Euclid, `ours/dqi`) | built and fully verified | ratio 4.94: far behind the decoders above, kept as research |
# | Our own invsqrt (`notebooks/src/invsqrt.py`, v4) | built and fully verified | ratio 7.50: far behind the generators above, kept as research |
#
# Sources considered and **not used**: generator kits that reassemble released circuits from disassembled stages
# (they reproduce public circuit files byte for byte, which is the same as submitting those files), and chemistry
# "rebuilds" that only convert released loader programs (.kmx) to .kmb.
