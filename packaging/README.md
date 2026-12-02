# Offline installer build

The bundled caption engine does not download models at runtime. Model files can be
supplied locally or downloaded through the application's explicit model-library
actions. The separate training Python environment is supplied locally.
The installer includes a pinned native llama.cpp server, CPU backends, CUDA 12.8
backend, CUDA runtime, cuBLAS, the Qt desktop libraries, and the small pinned tokenizers 0.22.2 engine needed for immediate exact caption limits.
The installed NVIDIA driver remains a system prerequisite.

The desktop uses the system libpng 1.6 runtime to read PNG transparency keys at their original precision. The Debian package declares `libpng16-16t64` as a dependency. Source installs on Ubuntu use the same library.

After models and the training runtime are available locally, dataset preparation,
crop review, captioning, training, and the bundled wiki work offline.

Build prerequisites: Ubuntu amd64, Python 3.10+, `dpkg-deb`, `ldd`, Pillow,
a local PySide6/Shiboken6 6.10.2 installation, usually the project `.venv`, and tokenizers 0.22.2. The builder finds the tokenizer package in the project environment, its own environment, or SDXL-Trainer's default local ML runtime. For another location, pass `--tokenizers-site-packages /path/to/runtime/lib/python3.x/site-packages`. Only that package is copied; no neighboring ML libraries or weights are bundled.

```bash
python3 scripts/prepare_llama.py
python3 scripts/build_deb.py
```

`prepare_llama.py` is a **build-time download step**. It uses only the two URLs
and SHA-256 digests in `llama.lock.json`. After those archives are cached in
`build/downloads`, the entire build can run offline:

```bash
python3 scripts/prepare_llama.py --offline --output build/llama-runtime-new
python3 scripts/build_deb.py --llama-dir build/llama-runtime-new
```

The second command outputs `dist/sdxl-trainer_0.1.63_amd64.deb` and its SHA-256
checksum. The default package version and filename are read from
`src/sdxl_trainer/__init__.py`. The commands shown use version 0.1.63.
Package assembly never downloads anything. It refuses an engine with
a mismatched lock or changed files. Existing runtime output directories are
never replaced. The `.deb` itself may be rebuilt as source changes.

Installed application source is under `/opt/sdxl-trainer/src`, its Qt runtime
under `/opt/sdxl-trainer/lib`, and its engine launcher is
`/opt/sdxl-trainer/runtime/llama/llama-server`. It loads its shared libraries
from its private `libexec` folder. These files and relevant licenses are
included in the package. Tokenizer distribution metadata and the Apache-2.0 license are included alongside the package; the source package also carries the license under `packaging/licenses`. Build scripts explicitly set all installed directories
to mode 0755, runtime launchers and the server binary to 0755, and data/shared
libraries to 0644. Private temporary build-directory modes are never inherited
by the installed runtime. Models, projects, datasets and training environments
are not installed into `/opt` or removed with the application.

The initial 0.1.0 package was approximately 680 MiB (about 1.16 GiB installed); current builds add a roughly 10 MiB native tokenizer before compression. Most of the package size is CUDA/cuBLAS. Qt WebEngine, browser runtimes, QML, development
headers, unused executables, model weights and ML Python libraries are excluded.

To verify a package without installing or changing the computer:

```bash
dpkg-deb --info dist/sdxl-trainer_0.1.63_amd64.deb
dpkg-deb --extract dist/sdxl-trainer_0.1.63_amd64.deb build/package-smoke
build/package-smoke/opt/sdxl-trainer/runtime/llama/llama-server --version
```

Inspect `build-info.json` for the pinned tokenizer version and confirm `tokenizers` imports from the extracted `lib` directory using system Python with `-S`. This validates package structure and engine loading. Caption accuracy,
Qwen3.5 model compatibility and actual training must additionally be tested
with the user's real local model files and target GPU.
