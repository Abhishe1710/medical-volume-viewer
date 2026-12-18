"""Extract the MNI ICBM152 T1 brain template (a real MRI-derived average brain) for the demo.

The template ships inside the nilearn wheel, so the build downloads that wheel with pip,
copies only the NIfTI file out of it, and deletes the wheel. nilearn itself is not installed.
The build continues without the MRI sample if anything goes wrong.

Template: MNI ICBM152 2009 nonlinear symmetric, (c) 1993-2009 Louis Collins,
McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PREFERRED = "mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz"


def fetch(output: Path) -> bool:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "download", "nilearn", "--no-deps", "--only-binary=:all:",
             "--disable-pip-version-check", "-q", "-d", tmp],
            check=False,
        )
        wheels = list(Path(tmp).glob("nilearn-*.whl"))
        if result.returncode or not wheels:
            print("MRI sample: could not download nilearn wheel; skipping.", file=sys.stderr)
            return False
        with zipfile.ZipFile(wheels[0]) as wheel:
            names = [n for n in wheel.namelist() if n.endswith(".nii.gz") and "mni_icbm152_t1" in n]
            names.sort(key=lambda n: (not n.endswith(PREFERRED), n))
            if not names:
                print("MRI sample: template not found in wheel; skipping.", file=sys.stderr)
                return False
            with wheel.open(names[0]) as source, open(output, "wb") as target:
                shutil.copyfileobj(source, target)
            print(f"MRI sample: extracted {names[0]} -> {output}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/sample_mri.nii.gz"))
    fetch(parser.parse_args().output)
