"""Check source dependencies once in pytest, without importing solvers or running studies."""
import ast
from graphlib import TopologicalSorter
from importlib.util import find_spec, resolve_name
from pathlib import Path


SCIENCE = {"physics", "geometry", "particles", "fields", "tracing", "analysis"}
DESIGN = {"components", "assemblies"}
ATTEMPT_WRITES = {"msdesign.store.assets.publish", "msdesign.store.assets.seal",
                  "msdesign.store.index.reserve", "msdesign.store.index.update_attempt"}
ALLOWED = {
    "physics": set(),
    "geometry": {"physics"},
    "particles": {"physics"},
    "fields": {"physics", "geometry"},
    "tracing": {"physics", "geometry", "particles", "fields"},
    "analysis": {"physics", "particles", "tracing"},
    "visualization": {"physics", "geometry", "particles", "tracing"},
    "components": SCIENCE,
    "assemblies": SCIENCE | {"components"},
    "invocations": set(),
    "store": SCIENCE - {"analysis"},
    "model_io": {"physics", "geometry", "particles", "fields", "store"} | DESIGN,
    "execution": {"invocations", "store"},
    "adapters": (SCIENCE - {"analysis"}) | {"invocations"},
    "compute": SCIENCE | DESIGN | {"invocations", "execution", "store"},
}


def _imports(path, package, names):
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Name) and node.id == "__import__":
            raise AssertionError(f"{path}:{node.lineno} use static imports")
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        if isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                child = f"{base}.{alias.name}"
                yield node.lineno, child if child in names else base


def _check(source, target, families, where):
    owner, _, local = source.partition(".")
    first = local.split(".")[0]
    external, _, name = target.partition(".")
    if owner == "msdesign_gui":
        assert external not in {"src", "apps", "research", "tests", "subprocess", "sqlite3", "multiprocessing"}, where
        if external == "msdesign":
            assert name.split(".")[0] in DESIGN | {"fields", "geometry", "visualization", "model_io"} or name in {
                "adapters.cadquery.exchange", "adapters.cadquery.queries", "adapters.cadquery.solids",
                "adapters.cadquery.step", "adapters.desktop.file_stamp", "adapters.comsol.delivery", "adapters.simion.delivery",
                "adapters.simion.geometry"}, where
        return
    assert external not in {"msdesign_gui", "apps"}, where
    if owner == external == "research":
        assert name.split(".")[0] == first, where
        return
    assert external not in {"tests", "research", "msplatform", "src"} and target != "importlib", where
    if external == "subprocess":
        assert owner == "execution", where
    if external in {"matplotlib", "pyvista", "vtk", "vtkmodules"}:
        assert owner == "visualization", where
    if external in {"PySide6", "PyQt6", "pyvistaqt", "qtpy", "pyqtgraph"}:
        raise AssertionError(f"{where} GUI event loops belong to the external application")
    if external == "sqlite3":
        assert owner == "store" and first != "codecs", where
    if external in {"pyarrow", "h5py"}:
        assert owner == "store" and first == "codecs", where
    if external in {"pyteomics", "psims", "pyopenms"}:
        assert owner == "adapters" and first == "mzml", where
    if target in ATTEMPT_WRITES:
        assert owner == "execution", where
    if owner in SCIENCE | DESIGN | {"visualization"}:
        assert external != "pathlib", where
    if owner == "adapters":
        # Native processes and managed assets stay behind the request boundary.
        assert external not in {"multiprocessing", "psutil"}, where
    if external != "msdesign" or owner == "research":
        return

    other, _, item = name.partition(".")
    group = item.split(".")[0]
    assert other == owner or other in ALLOWED.get(owner, ()), where
    if owner == other and owner in families and group in families[owner]:
        # A shared helper cannot call a concrete family, even as an intermediary.
        assert first == group, where
        if owner == "components" and tuple(item.split(".")[:2]) in families["structures"]:
            assert local.split(".")[:2] == item.split(".")[:2], where
    if owner == "assemblies":
        if first != "designs":
            assert other != "components", where
        if first == "designs" and other == "assemblies":
            assert group != "models", where
        if first == "models" and other == "assemblies":
            assert group == "models", where
        if other == "assemblies" and group == "designs":
            assert first == group and local.split(".")[1:2] == item.split(".")[1:2], where
    if source == "assemblies.measurements":
        assert other in {"physics", "geometry"} or name == "assemblies.assembly", where
    if owner == "adapters" and first == "mzml":
        assert name in {"physics.quantities", "physics.spectra"} or name.startswith("adapters.mzml."), where
    if other == "particles" and group in {"sampling", "distributions"}:
        # Storage, backends, analysis and solvers receive realized births.
        assert owner in DESIGN | {"particles", "compute"}, where
    if owner == "analysis":
        if other == "tracing":
            # Consume records only. Event extraction and propagation stay in tracing.
            assert group in {"terminal", "observations", "snapshots", "motion", "collisions"}, where
        if first == "motion":
            assert other in {"physics", "analysis"} or name == "tracing.motion", where
        if first in {"incidents", "response"} and other == owner:
            assert group not in {"induction", "signals", "readout", "spectra"}, where
        if first in {"induction", "signals", "readout"}:
            assert name in {"physics.quantities", "physics.signals"} or (first, name) in {
                ("induction", "tracing.motion"), ("signals", "physics.streams"),
                ("readout", "physics.spectra"), ("readout", "analysis.signals")}, where
        if first == "acceptance" and other == owner:
            assert group == "statistics", where
        # Numerical fits must stay independent of particle, event and task records.
        if first in {"search", "selection", "sensitivity", "periodic", "statistics", "transfer", "harmonics"}:
            assert name == "physics.quantities" or (
                first in {"transfer", "harmonics"} and name == "analysis.sensitivity"), where
        if first == "spectra":
            assert name in {"physics.quantities", "physics.spectra", "physics.signals",
                            "analysis.statistics", "analysis.curves"} or name.startswith("analysis.spectra."), where
        if first in {"focus", "phase_space", "curves", "optics", "field_quality"}:
            assert name in {"physics.quantities", "analysis.statistics"} or (first, name) in {
                ("focus", "analysis.search"), ("optics", "analysis.phase_space"),
                ("field_quality", "physics.kinematics"), ("field_quality", "analysis.periodic")}, where
    if owner == "visualization" and other != owner:
        assert name in {"physics.quantities", "physics.spectra", "geometry.placement", "particles.release",
                        "tracing.motion", "tracing.snapshots"}, where
    if source in {"compute.iteration", "compute.scan"}:
        assert name in {"physics.quantities", "analysis.search", "analysis.selection"}, where
    if source in {"compute.refinement", "compute.replay"}:
        assert other in SCIENCE or name == "compute.replay", where
    if other == "fields" and group == "timing":
        # A document can carry a control without deciding when to apply it.
        assert owner in DESIGN | {"fields", "compute", "model_io"}, where
    if owner == "model_io" and other == "store":
        assert item in {"codecs.parameters", "codecs.delivery"}, where
    if owner == "compute":
        if other == "assemblies":
            assert group in {"assembly", "models"} or (
                group == "designs" and item.split(".")[1:2] == [first]), where
        if other == "components":
            assert group == first and group in families[other], where
        if other == "compute" and any(group in families[d] for d in DESIGN):
            assert first == group, where
    if owner == "fields":
        if other == "physics":
            assert group != "collisions", where
        if other == "fields":
            if first in {"gas", "grid", "query", "accuracy", "coverage"}:
                assert first == "gas" and group in {"grid", "query"}, where
            if first in {"drive", "wiring", "timing"}:
                assert group in {"drive", "wiring"}, where
            if first in {"harmonic", "radial", "multipole", "symmetry"}:
                assert group in {"drive", "wiring", "query"}, where
            assert group != "gas", where
    if owner == other == "physics" and group == "collisions":
        assert first == "collisions", where
    if owner == "geometry" and other == "physics":
        assert group == "quantities", where
    if owner == "tracing" and other == "fields":
        assert group == "query" or (group == "electric" and source in {
            "tracing.solvers.axial", "tracing.solvers.uniform"}), where
    if owner == other == "store":
        assert (first == "codecs") == (group == "codecs"), where
    if owner == "store" and other != "store":
        assert first == "codecs", where
    if owner == "execution" and other == "store":
        assert group != "codecs", where
    if other == "tracing" and (owner == "store" or
                              owner == "tracing" and local and first != "solvers"):
        assert group and group != "solvers", where


def test_module_dependencies():
    project = Path(__file__).resolve().parents[1]
    root = project / "src/msdesign"
    if not root.is_dir():
        root = Path(find_spec("msdesign").origin).parent
    files = {".".join(p.relative_to(root.parent).with_suffix("").parts).removesuffix(".__init__"): p
             for p in root.rglob("*.py")}
    modules = {name.split(".")[1] for name in files if "." in name}
    assert modules == ALLOWED.keys()
    desktop = project / "apps/desktop"
    files.update({".".join(p.relative_to(desktop).with_suffix("").parts).removesuffix(".__init__"): p
                  for p in (desktop/"msdesign_gui").rglob("*.py")})
    files.update({".".join(p.relative_to(project).with_suffix("").parts).removesuffix(".__init__"): p
                  for p in (project / "research").rglob("*.py")})
    names = {".".join(name.split(".")[:i]) for name in files for i in range(1, name.count(".")+2)}
    names.update(ATTEMPT_WRITES)
    names.add("msdesign.adapters.desktop.file_stamp")
    families = {owner: {p.name for p in (root / owner).iterdir() if p.is_dir() and p.name != "__pycache__"}
                for owner in DESIGN | {"adapters"}}
    families["assemblies"].update(p.name for p in (root/"assemblies/designs").iterdir()
                                  if p.is_dir() and p.name != "__pycache__")
    families["structures"] = {tuple(p.relative_to(root/"components").parts[:2])
                              for p in (root/"components").glob("*/*/*.py")}
    graph = TopologicalSorter()
    for name, path in files.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for line, target in _imports(path, package, names):
            _check(name.removeprefix("msdesign."), target, families, f"{name}:{line} → {target}")
            if target.startswith(("msdesign.", "research.", "msdesign_gui.")):
                graph.add(name, target)
    # Check both module policy and actual source cycles, including function-local imports.
    TopologicalSorter(ALLOWED).prepare()
    graph.prepare()
