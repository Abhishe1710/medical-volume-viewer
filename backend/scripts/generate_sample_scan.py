import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter


PHANTOM_DESCRIPTION = b"Synthetic CT head phantom v2"
LESION_INDEX = (92, 67, 82)


def sample_focus(path: Path):
    if not path.name.lower().endswith((".nii", ".nii.gz")):
        return None
    description = nib.load(path).header["descrip"].tobytes().rstrip(b"\0")
    return LESION_INDEX if description == PHANTOM_DESCRIPTION else None


def generate_sample(path: Path) -> Path:
    rng = np.random.default_rng(42)
    shape = (144, 160, 128)
    spacing = np.array([1.2, 1.2, 1.5])
    x, y, z = np.ogrid[:shape[0], :shape[1], :shape[2]]
    axes = [(axis - (n - 1) / 2) * scale for axis, n, scale in zip((x, y, z), shape, spacing)]

    def ellipsoid(center, radii):
        return sum(((axis - origin) / radius) ** 2 for axis, origin, radius in zip(axes, center, radii))

    x, y, z = axes

    def tube(start, end, radius):
        direction = np.subtract(end, start)
        relative = [axis - origin for axis, origin in zip(axes, start)]
        fraction = np.clip(sum(axis * delta for axis, delta in zip(relative, direction))
                           / (direction @ direction), 0, 1)
        return sum((axis - fraction * delta) ** 2
                   for axis, delta in zip(relative, direction)) < radius**2

    vault = ellipsoid((0, -12, 22), (71, 75, 65))
    brain = ellipsoid((0, -13, 24), (64, 68, 59)) < 1
    face = ellipsoid((0, 33, -24), (57, 49, 41)) < 1
    neck = ellipsoid((0, -13, -76), (43, 45, 41)) < 1
    scalp = ellipsoid((0, -10, 20), (76, 81, 71)) < 1
    data = np.full(shape, -1000, dtype=np.float32)
    data[scalp | face | neck] = -65
    muscle = ellipsoid((0, 30, -24), (51, 45, 36)) < 1
    data[muscle | (ellipsoid((0, -14, -70), (37, 39, 40)) < 1)] = 49

    # Relative HU and geometry are synthetic, in RAS millimeters.
    shell = (vault < 1) & ~brain
    data[shell] = 610
    data[shell & (vault > 0.92)] = 1080
    skull_base = (ellipsoid((0, -7, -29), (58, 55, 12)) < 1) & ~brain
    data[skull_base] = 820

    texture = gaussian_filter(rng.standard_normal(shape, dtype=np.float32), 2.0)
    texture *= 2.8 / texture.std()
    data[brain] = (34 + texture)[brain]
    white_matter = (ellipsoid((0, -13, 25), (57, 61, 53)) < 1) & brain
    data[white_matter] -= 7
    fissure = (np.abs(x) < 1.15) & (z > 21) & brain
    data[fissure] = 10
    folds = (np.abs(np.sin(y / 6 + z / 8 + np.abs(x) / 11)) < 0.16) & brain & ~white_matter
    data[folds] = 20

    for side in (-1, 1):
        ventricle = ellipsoid((side * 9, -9, 29), (4.7, 23, 6)) < 1
        horn = ellipsoid((side * 16, -26, 25), (6.0, 14, 5)) < 1
        data[(ventricle | horn) & brain] = 8

        orbital_rim = ellipsoid((side * 30, 47, -12), (23, 28, 21)) < 1
        orbital_cavity = ellipsoid((side * 30, 53, -11), (17, 26, 15)) < 1
        data[orbital_rim & ~brain] = 930
        data[orbital_cavity & ~brain] = -88
        globe = ellipsoid((side * 29, 67, -11), (10, 10, 10)) < 1
        data[globe & orbital_cavity] = 31
        data[tube((side * 43, 51, -26), (side * 62, 1, -19), 4)] = 1060

        sinus_wall = ellipsoid((side * 24, 43, -35), (17, 22, 16)) < 1
        sinus = ellipsoid((side * 24, 44, -34), (13, 17, 12)) < 1
        data[sinus_wall] = 740
        data[sinus] = -940

        mandible = tube((side * 11, 61, -60), (side * 40, 29, -57), 7)
        mandible |= tube((side * 40, 29, -57), (side * 45, 2, -22), 6)
        data[mandible] = 1150
        for tooth in range(4):
            crown = ellipsoid((side * (7 + 8 * tooth), 65 - 3 * tooth, -49), (3.8, 4.5, 5.5))
            data[crown < 1] = 1420

    nasal_airway = (ellipsoid((0, 55, -27), (9, 28, 15)) < 1) & (np.abs(x) > 1.05)
    data[nasal_airway] = -970
    data[tube((-11, 61, -60), (11, 61, -60), 7)] = 1150
    for vertebra_z in (-55, -70, -85):
        body = ellipsoid((0, -12, vertebra_z), (17, 13, 6)) < 1
        arch = ellipsoid((0, -30, vertebra_z), (16, 13, 5)) < 1
        canal = ellipsoid((0, -23, vertebra_z), (8, 9, 8)) < 1
        data[(body | arch) & ~canal] = 740

    distance = ellipsoid((25, -15, 28), (11, 10, 11))
    edema = (ellipsoid((25, -15, 28), (20, 17, 18)) < 1) & brain
    lesion = (distance < 1 + 0.08 * np.sin(y / 3) * np.cos(z / 3)) & brain
    data[edema] = (19 + texture)[edema]
    data[lesion] = (125 + 3 * texture)[lesion]
    data[lesion & (distance < 0.18)] = 485
    data += rng.normal(0, 2.8, shape).astype(np.float32)
    affine = np.diag([*spacing, 1.0])
    affine[:3, 3] = -(np.array(shape) - 1) * spacing / 2
    image = nib.Nifti1Image(np.rint(data).astype(np.int16), affine)
    image.header.set_xyzt_units("mm")
    image.header["descrip"] = PHANTOM_DESCRIPTION
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a synthetic CT head phantom.")
    parser.add_argument("--output", type=Path, default=Path("data/sample_phantom.nii.gz"))
    print(generate_sample(parser.parse_args().output))
