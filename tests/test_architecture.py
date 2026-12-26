"""Check source dependencies once in pytest, without importing solvers or running studies."""
import ast
from graphlib import TopologicalSorter
from importlib.util import find_spec, resolve_name
from pathlib import Path


SCIENCE = {"physics", "geometry", "particles", "fields", "tracing", "measurement", "analysis"}
DESIGN = {"components", "assemblies"}
NATIVE_WRITES = {"msdesign.store.assets.publish", "msdesign.store.assets.seal",
                 "msdesign.store.assets.staging_directory", "msdesign.store.index.initialize",
                 "msdesign.store.index.reserve", "msdesign.store.index.update_attempt"}
STATE_MODULES = {"msdesign.store.index", "msdesign.store.assets", "msdesign.store.workpoints", "msdesign.store.results",
                 "msdesign.store.commitments", "msdesign.store.retention", "msdesign.store.locations",
                 "msdesign.store.archives", "msdesign.store.publishing", "msdesign.store.disposal", "msdesign.store.legacy",
                 "msdesign.execution.maintenance"}
COORDINATION = {"concurrent.futures.CancelledError", "threading.Condition", "threading.get_ident", "threading.Event"}
ALLOWED = {
    "physics": set(),
    "geometry": {"physics"},
    "particles": {"physics"},
    "fields": {"physics", "geometry"},
    "tracing": {"physics", "geometry", "particles", "fields"},
    "measurement": {"physics"},
    "analysis": SCIENCE - {"geometry", "analysis"},
    "visualization": {"physics", "geometry", "tracing", "measurement"},
    "components": SCIENCE,
    "assemblies": SCIENCE | {"components"},
    "invocations": set(),
    "store": SCIENCE - {"analysis", "measurement"},
    "model_io": {"physics", "geometry", "particles", "fields", "measurement", "store"} | DESIGN,
    "execution": {"invocations", "store"},
    "adapters": (SCIENCE - {"analysis"}) | {"invocations"},
    "compute": SCIENCE | DESIGN | {"invocations", "store"},
    "application": SCIENCE | DESIGN | {"compute", "adapters", "execution", "model_io", "store"},
}


# Within analysis, each numeric family can also use its own algorithms.
NUMERIC = {"physics.quantities", "analysis.statistics"}
FIELD_OPTICS = {"analysis.sensitivity", "analysis.search", "physics.kinematics"}
ANALYSIS_INPUTS = {
    "fields": FIELD_OPTICS,
    "optics": FIELD_OPTICS,
    "motion": {"physics.time", "tracing.motion", "tracing.terminal", "analysis.uncertainty",
               "analysis.fields.quality", "analysis.sensitivity"},
    "spectra": {"physics.time", "measurement.acquisition", "measurement.signals",
                "measurement.spectra", "analysis.curves"},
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
                # Distinguish a named read from importing the whole writable module.
                yield node.lineno, child if child in names or base in STATE_MODULES else base


def _check(source, target, families, where):
    owner, _, local = source.partition(".")
    first = local.split(".")[0]
    external, _, name = target.partition(".")
    if external in {"subprocess", "psutil", "multiprocessing", "threadpoolctl", "win32api", "win32job", "win32con", "win32file"} or (
            external in {"concurrent", "threading"} and target not in COORDINATION):
        assert owner == "execution", where
    if owner == "msdesign_gui":
        assert external not in {"src", "apps", "research", "tests", "sqlite3"}, where
        if external == "msdesign":
            if name.startswith("application."):
                assert name.split(".")[1] in {"conditions", "coordinates", "projects", "jobs", "signals", "studies", "examples",
                                               "diagnostics", "maintenance", "cases", "magnetics", "emission"}, where
                return
            assert name.split(".")[0] in DESIGN | {"fields", "geometry", "visualization", "model_io"} or name in {
                "physics.parameters", "adapters.cadquery.exchange", "adapters.cadquery.queries", "adapters.cadquery.solids",
                "adapters.cadquery.step", "adapters.desktop.file_stamp", "adapters.comsol.delivery", "adapters.simion.delivery",
                "adapters.simion.geometry"}, where
        return
    assert external not in {"msdesign_gui", "apps"}, where
    if owner == external == "research":
        assert name.split(".")[0] == first, where
        return
    assert external not in {"tests", "research", "msplatform", "src"} and target != "importlib", where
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
    if target in STATE_MODULES or target.endswith(".*"):
        raise AssertionError(f"{where} import the required operations by name")
    if target in NATIVE_WRITES:
        assert source == "execution.runner", where
    if target == "msdesign.store.commitments.commitments":
        assert source == "execution.space", where
    if target == "msdesign.store.index.save_operation" or target.startswith(
            ("msdesign.store.publishing.", "msdesign.store.disposal.")):
        assert source == "execution.maintenance", where
    module, _, member = target.rpartition(".")
    if module in STATE_MODULES and (member.startswith("_") or member in {"transaction", "read_index"}):
        assert owner == module.split(".")[1], where
    if owner in SCIENCE | DESIGN | {"visualization"}:
        assert external != "pathlib", where
    if target.startswith("msdesign.tracing.solvers"):
        assert source == "tracing" or source.startswith("tracing.solvers."), where
    if external != "msdesign" or owner == "research":
        return

    other, _, item = name.partition(".")
    group = item.split(".")[0]
    assert other == owner or other in ALLOWED.get(owner, ()), where
    if owner == other and group in families.get(owner, ()):
        # A shared helper cannot call a concrete family, even as an intermediary.
        assert first == group, where
        if owner == "components" and tuple(item.split(".")[:2]) in families["structures"]:
            assert local.split(".")[:2] == item.split(".")[:2], where
    if owner == "components" and local.split(".")[-1] in {"geometry", "design", "layout", "electrodes"}:
        assert other not in {"analysis", "tracing"}, where
    if owner == "assemblies":
        assert first == "models" or other not in {"analysis", "tracing"}, where
        assert first == "designs" or other != "components", where
        if other == owner and group == "designs":
            assert local.split(".")[:2] == item.split(".")[:2], where
        if other == owner and first == "models":
            assert group == "models", where
        if first == "measurements":
            assert other in {"physics", "geometry"} or name in {"assemblies.assembly", "measurement.acquisition"}, where
    if owner == "adapters" and first == "mzml":
        assert name in {"physics.quantities", "measurement.spectra", "measurement.acquisition"} or name.startswith("adapters.mzml."), where
    if other == "particles" and group in {"sampling", "distributions"}:
        # Storage, backends, analysis and solvers receive realized births.
        assert owner in DESIGN | {"particles", "compute"} or source == "application.simulation", where
    if other == "measurement" and group in {"electronics", "readout"}:
        assert owner == "compute" or owner == "measurement" and first == "readout" or source == "application.signals", where
    if owner == "measurement" and other == "physics":
        assert group in {"quantities", "time", "species", "streams"}, where
    if owner == "analysis":
        if other == "tracing":
            assert group in {"terminal", "observations", "snapshots", "motion", "collisions"}, where
        if other == "fields":
            assert name == "fields.samples" and first == "detection", where
        if first == "beam":
            assert other != "measurement" and (other != owner or group not in {"detection", "spectra"}), where
            if source == "analysis.beam.acceptance" and other == owner:
                assert group == "statistics", where
        elif first == "detection":
            assert other != owner or group in {"beam", "detection", "statistics"}, where
        else:
            same_family = first in ANALYSIS_INPUTS and other == owner and group == first
            assert same_family or name in NUMERIC or name in ANALYSIS_INPUTS.get(first, ()), where
    if owner == "visualization" and other != owner:
        assert name in {"physics.quantities", "measurement.spectra", "geometry.placement",
                        "tracing.motion", "tracing.snapshots"}, where
    if source in {"compute.iteration", "compute.scan"}:
        assert name in {"physics.quantities", "analysis.search", "analysis.selection"}, where
    if source in {"compute.refinement", "compute.replay"}:
        assert other in SCIENCE or name == "compute.replay", where
    if other == "fields" and group == "timing":
        # A document can carry a control without deciding when to apply it.
        assert owner in DESIGN | {"fields", "compute", "model_io"} or source == "application.simulation", where
    if owner == "model_io" and first != "types":
        assert other in {"model_io", "store"} or name in {"physics.parameters", "physics.quantities"}, where
    if owner == "model_io" and other == "store":
        assert item in {"codecs.parameters", "codecs.delivery"}, where
    if owner == "compute":
        if other == "invocations":
            assert item == "operation.Submission", where
        if other == "assemblies":
            assert group in {"assembly", "models"} or (
                group == "designs" and item.split(".")[1:2] == [first]), where
        if other == "components":
            assert group == first and group in families[other], where
        if other == "compute" and any(group in families[d] for d in DESIGN):
            assert first == group, where
    if owner == "fields":
        assert other != "physics" or group != "collisions", where
        if other == "fields":
            if first in {"samples", "grid", "query", "accuracy", "coverage", "gas"}:
                assert first == "query" and group == "samples" or (
                    first == "gas" and group in {"samples", "grid", "query"}), where
            if first in {"drive", "wiring", "timing"}:
                assert group in {"drive", "wiring"}, where
            if first in {"harmonic", "radial", "multipole", "symmetry"}:
                assert group in {"drive", "wiring", "query", "samples"}, where
            assert group != "gas", where
    if owner == other == "physics" and group == "collisions":
        assert first == "collisions", where
    if owner == "geometry" and other == "physics":
        assert group == "quantities", where
    if owner == "tracing" and other == "fields":
        assert group in {"query", "samples"} or (group == "electric" and source in {
            "tracing.solvers.axial", "tracing.uniform"}), where
    if owner == "store":
        assert first != "portable", where
        if not (other == "store" and group == "portable"):
            assert (first == "codecs") == (other != "store" or group == "codecs"), where
    if owner == "execution" and other == "store":
        assert group != "codecs", where
    if other == "tracing":
        assert group or source == "application.simulation", where  # Only the calculation entry calls the facade.


def test_module_dependencies():
    project = Path(__file__).resolve().parents[1]
    root = project / "src/msdesign"
    if not root.is_dir():
        root = Path(find_spec("msdesign").origin).parent

    def modules_in(directory):
        return {".".join(p.relative_to(directory.parent).with_suffix("").parts).removesuffix(".__init__"): p
                for p in directory.rglob("*.py")}

    files = modules_in(root)
    modules = {name.split(".")[1] for name in files if "." in name}
    assert modules == ALLOWED.keys()
    files.update(modules_in(project / "apps/desktop/msdesign_gui"))
    files.update(modules_in(project / "research"))
    names = {".".join(name.split(".")[:i]) for name in files for i in range(1, name.count(".")+2)}
    names.update({"msdesign.adapters.desktop.file_stamp", "msdesign.invocations.operation.Submission"})
    names.update(COORDINATION)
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
                graph.add(name, target if target in files else target.rpartition(".")[0])
    # Check both module policy and actual source cycles, including function-local imports.
    TopologicalSorter(ALLOWED).prepare()
    graph.prepare()
