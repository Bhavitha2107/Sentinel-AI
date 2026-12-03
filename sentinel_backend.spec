
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "models"), "models"),
]

hiddenimports = [
    "backend.main",
    "motion_api",
    "history_api",
    "audio_features",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
]

for package in [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "librosa",
    "soundfile",
    "joblib",
    "uvicorn",
    "fastapi",
    "multipart",
]:
    package_datas, binaries, imports = collect_all(package)
    datas += package_datas
    hiddenimports += imports

a = Analysis(
    ["serve_api.py"],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "matplotlib",
        "seaborn",
        "notebook",
        "IPython",
        "pytest",
        "torch",
        "tensorflow",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="sentinel_backend",
    console=False,
    upx=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="sentinel_backend",
)
