"""Build the portable Windows folder in a caller-selected location outside Git."""
from pathlib import Path
from importlib.metadata import distributions
import shutil
import sys
import sysconfig
from PyInstaller.__main__ import run
from msdesign_gui import __version__

app = Path(__file__).resolve().parent
repo = app.parents[1]
output = Path(sys.argv[1]).resolve()
if output.is_relative_to(repo) or (output/"MSDesign").exists():
    raise SystemExit("Choose a fresh output directory outside the repository")
site = Path(sysconfig.get_path("platlib"))
work = output/"work"
work.mkdir(parents=True, exist_ok=True)
assets = []
for name in ("comsol/GeometryRun.java", "simion/voltage_helpers.lua"):
    dest = "msdesign/adapters/"+name
    assets += ["--add-data", f"{repo/'src'/dest}:{Path(dest).parent}"]
for name in ("cadquery_ocp.libs", "vtk.libs"):
    if (site/name).is_dir():
        assets += ["--add-binary", f"{site/name}:{name}"]
run(["--windowed", "--onedir", "--name", "MSDesign", "--noupx", "--log-level", "WARN",
     "--distpath", str(output), "--workpath", str(work), "--specpath", str(work),
     "--paths", str(repo/"src"), "--paths", str(app), "--collect-all", "pyvista",
     "--collect-submodules", "vtkmodules", "--copy-metadata", "cadquery",
     "--hidden-import", "OCP.OCP", "--exclude-module", "pytest", "--exclude-module", "tkinter",
     "--exclude-module", "IPython", "--exclude-module", "numba", "--exclude-module", "trame",
     "--exclude-module", "msdesign.execution", "--exclude-module", "msdesign.adapters.comsol.batch",
     "--exclude-module", "msdesign.adapters.simion.requests", *assets, str(app/"msdesign_gui/__main__.py")])
folder = output/"MSDesign"
shutil.copyfile(app/"README.md", folder/"README.md")
notices = folder/"Notices"
notices.mkdir()
shutil.copyfile(Path(sys.base_prefix)/"LICENSE.txt", notices/"Python.txt")
versions = [f"MSDesign Desktop {__version__}", f"Python {sys.version}"]
for dist in distributions(path=[str(site)]):
    name = dist.metadata["Name"]
    versions.append(f"{name} {dist.version}")
    for path in dist.files or []:
        if (".dist-info/" in str(path) and ("licenses" in path.parts or
                path.name.lower().startswith(("license", "copying", "notice")))):
            dest = notices/name/Path(*path.parts[1:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path.locate(), dest)
(notices/"Build environment.txt").write_text("\n".join(versions)+"\n", encoding="utf-8")
