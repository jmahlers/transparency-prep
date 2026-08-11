# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['/Users/jeff/coding/art_wafer_contrast/transparency_prep.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=['PIL._tkinter_finder'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'scipy', 'pandas', 'IPython', 'notebook', 'pytest', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'tornado', 'jedi', 'sphinx', 'setuptools._distutils'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='TransparencyPrep',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
app = BUNDLE(
    exe,
    name='TransparencyPrep.app',
    icon=None,
    bundle_identifier=None,
)
