"""Build the portable Windows folder in a caller-selected location outside Git."""
from pathlib import Path
from importlib.metadata import distributions
import shutil
import sys
import sysconfig
import tomllib
from PyInstaller.__main__ import run
from msdesign_gui import __version__

app = Path(__file__).resolve().parent
repo = app.parents[1]
core = tomllib.loads((repo/"pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
if core != __version__:
    raise SystemExit("Build the desktop and scientific core from the same release")
sys.path.insert(0, str(repo/"src"))
output = Path(sys.argv[1]).resolve()
examples = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
models = ("RF-IP-MR.msd.json", "Full-Instrument-67.msd.json")
if examples and not all((examples / name).is_file() for name in models):
    raise SystemExit("Select the directory containing both instrument examples")
if output.is_relative_to(repo) or (output/"MSDesign").exists():
    raise SystemExit("Choose a fresh output directory outside the repository")
site = Path(sysconfig.get_path("platlib"))
work = output/"work"
work.mkdir(parents=True, exist_ok=True)
assets = []
for name in ("comsol/*.java", "simion/*.lua"):
    for source in (repo/"src/msdesign/adapters").glob(name):
        assets += ["--add-data", f"{source}:{source.parent.relative_to(repo/'src')}"]
for name in ("cadquery_ocp.libs", "vtk.libs"):
    if (site/name).is_dir():
        assets += ["--add-binary", f"{site/name}:{name}"]
run(["--windowed", "--onedir", "--name", "MSDesign", "--noupx", "--log-level", "WARN",
     "--distpath", str(output), "--workpath", str(work), "--specpath", str(work),
     "--paths", str(repo/"src"), "--paths", str(app), "--collect-all", "pyvista",
     "--collect-submodules", "vtkmodules", "--copy-metadata", "cadquery",
     "--hidden-import", "OCP.OCP", "--exclude-module", "pytest", "--exclude-module", "tkinter",
     "--exclude-module", "IPython", "--exclude-module", "numba", "--exclude-module", "trame",
     "--collect-submodules", "msdesign.application", "--collect-data", "psims",
     "--copy-metadata", "pyteomics", "--copy-metadata", "psims", *assets, str(app/"msdesign_gui/__main__.py")])
folder = output/"MSDesign"
if examples:
    (folder/"Examples").mkdir()
    for name in models:
        shutil.copyfile(examples/name, folder/"Examples"/name)
shutil.copyfile(app/"README.md", folder/"README.md")
notices = folder/"Notices"
notices.mkdir()
shutil.copyfile(Path(sys.base_prefix)/"LICENSE.txt", notices/"Python.txt")
versions = [f"MSDesign Desktop {__version__}", f"MSDesign core {core}", f"Python {sys.version}"]
for dist in distributions(path=[str(site)]):
    name = dist.metadata["Name"]
    if name.lower() in ("msdesign", "msdesign-desktop"):
        continue  # Built from this source tree, not an installed distribution.
    versions.append(f"{name} {dist.version}")
    for path in dist.files or []:
        if (".dist-info/" in str(path) and ("licenses" in path.parts or
                path.name.lower().startswith(("license", "copying", "notice")))):
            dest = notices/name/Path(*path.parts[1:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path.locate(), dest)
(notices/"Build environment.txt").write_text("\n".join(versions)+"\n", encoding="utf-8")
