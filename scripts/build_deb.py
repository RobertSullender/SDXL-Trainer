#!/usr/bin/env python3
"""Build an offline desktop .deb with pinned Qt and llama.cpp CUDA runtimes.

Run prepare_llama.py once before this script. Building the package itself never
uses the network. Large training libraries and user model weights remain in the
separate user-selected ML runtime and are not silently downloaded at launch.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
QT_VERSION = "6.10.2"
TOKENIZERS_VERSION = "0.22.2"
DEBIAN_DEPENDS = (
    "python3 (>= 3.10), python3-pil, libpng16-16t64, libenchant-2-2, hunspell-en-us, "
    "libc6 (>= 2.35), libstdc++6, libgcc-s1, libgomp1, libgl1, libegl1, "
    "libglib2.0-0t64, libfontconfig1, libfreetype6, libdbus-1-3, "
    "libxkbcommon0, libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, "
    "libxcb-image0, libxcb-keysyms1, libxcb-randr0, libxcb-render-util0, "
    "libxcb-shm0, libxcb-sync1, libxcb-xfixes0, libxcb-xkb1, libx11-xcb1, "
    "libxcb1, libx11-6, libwayland-client0, libwayland-cursor0, libwayland-egl1, "
    "libgtk-3-0t64"
)


def application_version() -> str:
    """Read the source version without importing the app, Qt or any ML library."""
    module = ast.parse((ROOT / "src/sdxl_trainer/__init__.py").read_text())
    for statement in module.body:
        if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "__version__" for target in statement.targets):
            version = ast.literal_eval(statement.value)
            if isinstance(version, str) and re.fullmatch(r"[0-9][0-9A-Za-z.+~:-]*", version):
                return version
            break
    raise ValueError("Application source must define a literal, valid __version__ string.")


def normalize_package_permissions(stage: Path) -> None:
    """Set installed modes explicitly rather than preserving private build modes."""
    executables = {
        "DEBIAN/postinst",
        "usr/bin/sdxl-trainer",
        "opt/sdxl-trainer/runtime/llama/llama-server",
        "opt/sdxl-trainer/runtime/llama/libexec/llama-server",
    }
    root = stage.resolve()
    for path in [stage, *stage.rglob("*")]:
        if path.is_symlink():
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"Package symlink escapes the staged installation: {path}")
            continue
        if path.is_dir():
            path.chmod(0o755)
        elif path.is_file():
            path.chmod(0o755 if path.relative_to(stage).as_posix() in executables else 0o644)
        else:
            raise ValueError(f"Unsupported packaged file type: {path}")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def validate_llama(runtime: Path) -> dict:
    manifest = json.loads((runtime / "runtime.json").read_text())
    expected = json.loads((ROOT / "packaging/llama.lock.json").read_text())
    if manifest.get("lock") != expected:
        raise ValueError("llama.cpp runtime does not match the pinned release lock.")
    if not manifest.get("files"):
        raise ValueError("llama.cpp runtime has no integrity manifest.")
    for name, expected_hash in manifest["files"].items():
        path = runtime / name
        if path.resolve() != runtime.resolve() and runtime.resolve() not in path.resolve().parents:
            raise ValueError("Unsafe runtime manifest path.")
        if digest(path) != expected_hash:
            raise ValueError(f"Bundled llama.cpp runtime changed: {name}")
    if not os.access(runtime / "llama-server", os.X_OK):
        raise ValueError("Bundled llama-server is missing or not executable.")
    return manifest


def _copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def bundle_qt(site_packages: Path, destination: Path) -> int:
    """Bundle only desktop modules and the transitive Qt-library closure.

    No Qt WebEngine, QML runtime, development headers, pip or ML packages are
    copied. X11, Wayland and desktop portal native file dialogs are retained.
    """
    site_packages = site_packages.resolve()
    pyside = site_packages / "PySide6"
    init = (pyside / "__init__.py").read_text()
    if f'__version__ = "{QT_VERSION}"' not in init:
        raise ValueError(f"Build requires pinned PySide6=={QT_VERSION}.")
    sources: set[Path] = set()
    sources.update(pyside.glob("*.py"))
    sources.update(pyside.glob("libpyside6.abi3.so*"))
    for module in ("QtCore", "QtGui", "QtWidgets", "QtSvg", "QtDBus", "QtNetwork"):
        binding = pyside / f"{module}.abi3.so"
        if not binding.exists():
            raise ValueError(f"Missing pinned Qt binding: {binding}")
        sources.add(binding)
    sources.update(p for p in (site_packages / "shiboken6").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    sources.update(p for p in (pyside / "support").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    plugins = pyside / "Qt/plugins"
    folders = ("platformthemes", "iconengines", "xcbglintegrations", "wayland-shell-integration",
               "wayland-graphics-integration-client", "wayland-decoration-client")
    for folder in folders:
        sources.update((plugins / folder).glob("*.so"))
    for name in ("qxcb", "qwayland-generic", "qwayland-egl", "qoffscreen", "qminimal"):
        plugin = plugins / "platforms" / f"lib{name}.so"
        if plugin.exists():
            sources.add(plugin)
    for name in ("qjpeg", "qsvg", "qgif", "qwebp", "qico", "qtiff"):
        plugin = plugins / "imageformats" / f"lib{name}.so"
        if plugin.exists():
            sources.add(plugin)
    # ldd returns the complete transitive library closure for each dynamic module.
    for source in list(sources):
        if ".so" not in source.name:
            continue
        result = subprocess.run(["ldd", str(source)], text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, check=True)
        for dependency in re.findall(r"=>\s+(/[^\n ]+)", result.stdout):
            path = Path(dependency)
            if site_packages in path.resolve().parents:
                sources.add(path)
    for source in sorted(sources):
        _copy_file(source, destination / source.relative_to(site_packages))
    # Keep distribution metadata, version and dependency licenses available.
    for pattern in ("pyside6_essentials-*.dist-info", "shiboken6-*.dist-info"):
        for metadata in site_packages.glob(pattern):
            for source in metadata.rglob("*"):
                if source.is_file() and source.name != "RECORD":
                    _copy_file(source, destination / source.relative_to(site_packages))
    return sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())


def default_tokenizers_path() -> Path:
    """Find a local pinned tokenizer without importing any ML package."""
    choices = sorted((ROOT / ".venv/lib").glob("python*/site-packages"))
    spec = importlib.util.find_spec("tokenizers")
    if spec and spec.origin:
        choices.append(Path(spec.origin).parent.parent)
    # The application's existing separate ML runtime may supply the small Rust
    # tokenizer. Copy only that package, never its neighboring ML dependencies.
    choices.extend(sorted((Path.home() / ".local/share/sdxl-trainer/runtime/lib").glob("python*/site-packages")))
    for candidate in choices:
        if ((candidate / "tokenizers").is_dir()
                and (candidate / f"tokenizers-{TOKENIZERS_VERSION}.dist-info/METADATA").is_file()):
            return candidate
    raise ValueError(f"Pass --tokenizers-site-packages pointing to tokenizers=={TOKENIZERS_VERSION}.")


def bundle_tokenizers(site_packages: Path, destination: Path) -> int:
    """Bundle the pinned lightweight tokenizer and its upstream license.

    This adds roughly 10 MiB of native code, not Torch, Transformers, weights or
    a training runtime. The same engine enforces caption limits in the GUI.
    """
    root = site_packages.resolve()
    package = root / "tokenizers"
    metadata = root / f"tokenizers-{TOKENIZERS_VERSION}.dist-info"
    info = metadata / "METADATA"
    if not package.is_dir() or not info.is_file():
        raise ValueError(f"Build requires pinned tokenizers=={TOKENIZERS_VERSION} and its distribution metadata.")
    headers = info.read_text(encoding="utf-8")
    if not re.search(rf"^Version: {re.escape(TOKENIZERS_VERSION)}\s*$", headers, re.MULTILINE):
        raise ValueError("Tokenizer distribution does not match the pinned version.")
    if not list(package.glob("tokenizers*.so")):
        raise ValueError("Pinned tokenizers native extension is missing.")
    has_license = any(path.is_file() and path.name.upper().startswith(("LICENSE", "COPYING"))
                      for path in metadata.rglob("*"))
    fallback_license = ROOT / "packaging/licenses/Apache-2.0.txt"
    if not has_license and not fallback_license.is_file():
        raise ValueError("Pinned tokenizers distribution must include its license, or supply packaging/licenses/Apache-2.0.txt.")
    copied = 0
    for directory in (package, metadata):
        if not directory.resolve().is_relative_to(root):
            raise ValueError("Tokenizer package escapes its site-packages directory.")
        for source in sorted(directory.rglob("*")):
            if not source.is_file() or "__pycache__" in source.parts or source.suffix == ".pyc" or source.name == "RECORD":
                continue
            if not source.resolve().is_relative_to(root):
                raise ValueError("Tokenizer package file escapes its site-packages directory.")
            _copy_file(source, destination / source.relative_to(root))
            copied += source.stat().st_size
    if not has_license:
        # The upstream 0.22.2 wheel identifies Apache-2.0 in METADATA but does
        # not carry a license file. Include the standard upstream license from
        # the source package's notices without making the build use a network.
        _copy_file(fallback_license, destination / metadata.name / "licenses/LICENSE")
        copied += fallback_license.stat().st_size
    return copied


def build(llama_dir: Path, qt_site_packages: Path, output: Path, version: str | None = None,
          tokenizers_site_packages: Path | None = None) -> Path:
    version = application_version() if version is None else version
    if not re.fullmatch(r"[0-9][0-9A-Za-z.+~:-]*", version):
        raise ValueError("Invalid Debian package version.")
    if subprocess.check_output(["dpkg", "--print-architecture"], text=True).strip() != "amd64":
        raise ValueError("This pinned llama.cpp release targets Ubuntu amd64 only.")
    validate_llama(llama_dir)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "build").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sdxl-deb-", dir=ROOT / "build") as temporary:
        stage = Path(temporary)
        app = stage / "opt/sdxl-trainer"
        shutil.copytree(ROOT / "src/sdxl_trainer", app / "src/sdxl_trainer",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        qt_bytes = bundle_qt(qt_site_packages, app / "lib")
        tokenizers_bytes = bundle_tokenizers(tokenizers_site_packages or default_tokenizers_path(), app / "lib")
        shutil.copytree(llama_dir, app / "runtime/llama", symlinks=True)
        _copy_file(ROOT / "packaging/launcher", stage / "usr/bin/sdxl-trainer")
        (stage / "usr/bin/sdxl-trainer").chmod(0o755)
        _copy_file(ROOT / "packaging/sdxl-trainer.desktop", stage / "usr/share/applications/sdxl-trainer.desktop")
        _copy_file(ROOT / "src/sdxl_trainer/assets/sdxl-trainer.svg",
                   stage / "usr/share/icons/hicolor/scalable/apps/sdxl-trainer.svg")
        docs = stage / "usr/share/doc/sdxl-trainer"
        _copy_file(ROOT / "packaging/copyright", docs / "copyright")
        for filename in ("LICENSE", "README.md", "VALIDATION.md"):
            _copy_file(ROOT / filename, docs / filename)
        if (ROOT / "docs/images").is_dir():
            shutil.copytree(ROOT / "docs/images", docs / "docs/images")
        shutil.copytree(ROOT / "packaging/licenses", docs / "licenses")
        # Keep the README's repository-relative links usable in the installed copy.
        _copy_file(ROOT / "packaging/README.md", docs / "packaging/README.md")
        (docs / "packaging/copyright").symlink_to("../copyright")
        (docs / "packaging/licenses").symlink_to("../licenses", target_is_directory=True)
        wiki_link = docs / "src/sdxl_trainer/wiki"
        wiki_link.parent.mkdir(parents=True)
        wiki_link.symlink_to(os.path.relpath(app / "src/sdxl_trainer/wiki", wiki_link.parent), target_is_directory=True)
        shutil.copyfile(ROOT / "packaging/llama.lock.json", app / "llama.lock.json")
        installed_size = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()) // 1024
        control = stage / "DEBIAN/control"
        control.parent.mkdir()
        control.write_text(
            f"Package: sdxl-trainer\nVersion: {version}\nSection: graphics\nPriority: optional\n"
            f"Architecture: amd64\nMaintainer: SDXL-Trainer contributors\nInstalled-Size: {installed_size}\n"
            f"Depends: {DEBIAN_DEPENDS}\n"
            "Recommends: xdg-desktop-portal, xdg-desktop-portal-gnome\n"
            "Description: Private offline SDXL dataset preparation and training desktop\n"
            " Native Qt desktop with image preparation, caption review, offline wiki,\n"
            " local training controls, and a pinned bundled llama.cpp CUDA 12.8 engine.\n"
            " Model weights and a compatible ML Python runtime are supplied locally.\n")
        _copy_file(ROOT / "packaging/postinst", stage / "DEBIAN/postinst")
        (app / "build-info.json").write_text(json.dumps({"version": version, "qt": QT_VERSION,
              "llama": "0.8.0/b11960", "cuda": "12.8", "qt_bytes": qt_bytes,
              "tokenizers": TOKENIZERS_VERSION, "tokenizers_bytes": tokenizers_bytes,
              "training_runtime_bundled": False}, indent=2) + "\n")
        normalize_package_permissions(stage)
        subprocess.run(["dpkg-deb", "--root-owner-group", "-Zzstd", "-z6", "--build", str(stage), str(output)], check=True)
    (output.with_suffix(output.suffix + ".sha256")).write_text(f"{digest(output)}  {output.name}\n")
    return output


def default_qt_path() -> Path:
    choices = sorted((ROOT / ".venv/lib").glob("python*/site-packages"))
    if choices:
        return choices[0]
    spec = importlib.util.find_spec("PySide6")
    if spec and spec.origin:
        return Path(spec.origin).parent.parent
    raise ValueError("Pass --qt-site-packages pointing to PySide6==6.10.2 and Shiboken6==6.10.2.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-dir", type=Path, default=ROOT / "build/llama-runtime")
    parser.add_argument("--qt-site-packages", type=Path)
    parser.add_argument("--tokenizers-site-packages", type=Path,
                        help=f"Local site-packages containing tokenizers=={TOKENIZERS_VERSION}")
    parser.add_argument("--output", type=Path, help="Output .deb filename (defaults to dist/sdxl-trainer_VERSION_amd64.deb)")
    parser.add_argument("--version", help="Override the version read from the application source")
    args = parser.parse_args(argv)
    version = args.version if args.version is not None else application_version()
    output = args.output or ROOT / "dist" / f"sdxl-trainer_{version}_amd64.deb"
    kwargs = {"tokenizers_site_packages": args.tokenizers_site_packages} if args.tokenizers_site_packages else {}
    print(build(args.llama_dir.resolve(), args.qt_site_packages or default_qt_path(), output, version, **kwargs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
