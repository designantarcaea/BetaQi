# BetaQi.spec - builds BetaQi.exe, one file, with PyInstaller.
#
#     py -3.12 -m pip install pyinstaller          (once)
#     py -3.12 -m PyInstaller BetaQi.spec          (makes dist\BetaQi.exe)
#
# Kept small on purpose:
#   * no PyTorch: the CPU / GPU switch then only offers the CPU (AL-1S runs its
#     network with numpy), and PyTorch with CUDA would add gigabytes
#   * no endgame tablebases (7 GB): put the tablebases folder next to
#     BetaQi.exe and the AIs use it (tablebase.DEFAULT_DIR)
#   * no OpenSSL (nothing goes online) and no second copy of pygame's DLLs
import os

HERE = SPECPATH          # (set by PyInstaller: the folder of this file)

a = Analysis(
    [os.path.join(HERE, 'main.py')],
    pathex=[HERE],
    datas=[(os.path.join(HERE, 'img'), 'img'),
           (os.path.join(HERE, 'al1s_weights.npz'), '.')],
    excludes=['torch', 'torchvision', 'tkinter', 'PIL', 'matplotlib', 'scipy', 'pandas',
              'IPython', 'pytest', 'ssl', '_ssl', '_hashlib'],
)

# pygame's SDL DLLs are collected twice: in pygame\ and at the top level.
# pygame loads the ones in its own folder, so the top-level copies go.
def _folder(dest):
    return os.path.dirname(dest.replace('/', '\\')).lower()

in_pygame = {os.path.basename(dest).lower() for dest, _, _ in a.binaries
             if _folder(dest) == 'pygame'}
a.binaries = [b for b in a.binaries
              if not (_folder(b[0]) == '' and os.path.basename(b[0]).lower() in in_pygame)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='BetaQi',
    console=False,                                   # a window only, no black console
    icon=[os.path.join(HERE, 'img', 'wK.png')],      # the Red General (帥)
    upx=False,
)
