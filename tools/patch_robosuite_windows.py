"""Make the pinned robosuite 1.4.1 importable on Windows (no-op elsewhere).

robosuite 1.4.1 has two Windows gaps that stop `import robosuite`:
- binding_utils loads `mujoco.dll` from its own utils/ folder, which the wheel
  does not ship; copy it from the installed MuJoCo package.
- MUJOCO_GPU_RENDERING defaults to True, which forces MUJOCO_GL=egl, a
  Linux-only backend; a private macro file turns it off so robosuite uses its
  GLFW (WGL) context for offscreen rendering instead.

Safe to rerun. Locates packages without importing robosuite, since that import
is what fails.
"""
from importlib import metadata, util
from pathlib import Path
import filecmp
import platform
import shutil

MACROS_PRIVATE = """\
# Written by tools/patch_robosuite_windows.py.
# EGL is Linux-only; on Windows robosuite renders offscreen through GLFW (WGL).
MUJOCO_GPU_RENDERING = False
"""


def package_dir(name):
    spec = util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"{name} is not installed in this environment")
    return Path(next(iter(spec.submodule_search_locations)))


def main():
    if platform.system() != "Windows":
        print("Not Windows; robosuite needs no patch")
        return
    version = metadata.version("robosuite")
    if version != "1.4.1":
        raise RuntimeError(f"Expected robosuite==1.4.1, found {version}")
    robosuite, mujoco = package_dir("robosuite"), package_dir("mujoco")

    source, target = mujoco / "mujoco.dll", robosuite / "utils/mujoco.dll"
    if not source.exists():
        raise RuntimeError(f"MuJoCo DLL not found at {source}")
    if not target.exists() or not filecmp.cmp(source, target, shallow=False):
        shutil.copy2(source, target)
        print(f"Copied {source} -> {target}")

    macros = robosuite / "macros_private.py"
    if not macros.exists():
        macros.write_text(MACROS_PRIVATE)
        print(f"Wrote {macros}")
    elif "MUJOCO_GPU_RENDERING = False" not in macros.read_text():
        # Keep a user's own private macros; only add the rendering flag (the last assignment wins).
        macros.write_text(macros.read_text().rstrip("\n") + "\n\n" + MACROS_PRIVATE)
        print(f"Appended MUJOCO_GPU_RENDERING = False to {macros}")
    print("robosuite Windows patch applied")


if __name__ == "__main__":
    main()
