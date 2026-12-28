# PyInstaller's onedir bundle is embedded in the native application.
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
datas = []
binaries = [(os.environ["EDAMA_MACOS_KERNEL"], "edama_studio/prebuilt")]
hiddenimports = []

for directory in ("static", "assets", "docs", "csrc"):
    datas.append((str(root / "src" / "edama_studio" / directory), f"edama_studio/{directory}"))
datas += collect_data_files("kernels")
datas += collect_data_files("huggingface_hub")

for package in ("coremltools",):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

for package in ("edama_ft", "edama_studio", "transformers.models.nemotron_h",
                "transformers.models.auto", "transformers.integrations", "peft.tuners.lora"):
    hiddenimports += collect_submodules(package)

for package in ("torch", "transformers", "tokenizers", "peft", "accelerate", "safetensors",
                "huggingface_hub", "einops", "numpy", "coremltools", "kernels", "edama-studio"):
    try:
        datas += copy_metadata(package)
    except Exception:
        pass

a = Analysis(
    [str(root / "macos" / "engine_entry.py")],
    pathex=[str(root / "src"), str(root / "build/llama.cpp-b13743/gguf-py")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tensorflow", "jax", "jaxlib", "scipy", "matplotlib", "pandas", "torchvision"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="edama-engine", debug=False,
          strip=False, upx=False, console=True, target_arch="arm64")
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="edama-engine")
