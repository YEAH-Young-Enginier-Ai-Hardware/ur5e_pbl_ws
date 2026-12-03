"""Make the simulation meshes of the robot table from the full CAD STL.

    /home/taehyun/venvs/fr5_mujoco/bin/python src/pbl_cell/tools/table_meshes.py \
        Table_Plus_Front_D435i.stl src/pbl_cell/assets

Input: the CAD export of Table_Plus with the front D435i mast (binary STL, mm,
Z = 0 at the floor, 5.5 M triangles). Output, in world coordinates (m):

  Table_Plus_Front_D435i_frame.stl   table, legs and mast, decimated to 90 000
                                     triangles (RViz and MuJoCo cannot use 5.5 M)
  Table_Plus_Front_D435i_camera.stl  the D435i body and its bracket, full detail

The UR5e mounting plate is not included: Table_Plus_ur5e_plate.stl (holes kept)
is the same part and is used as before. This script checks that it still matches.

CAD (X, Y, Z) mm -> world ((Y + 415) / 1000, -X / 1000, (Z - 800.00016) / 1000).
(0, -415, 800.00016) is the centre of the four inner mounting holes on top of
the plate, where the UR5e base sits. The older Table_Plus.stl is the same table
770 mm lower (Z = 0 at the table top) and without the mast.
"""
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

STL = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
FRAME_TRIANGLES = 90_000
PLATE = 'Table_Plus_ur5e_plate.stl'


def read_stl(path):
    raw = np.memmap(path, dtype=np.uint8, mode='r')
    count = int(np.frombuffer(raw[80:84], '<u4')[0])
    if raw.size != 84 + 50 * count:
        raise ValueError(f'{path} is not a binary STL')
    return np.frombuffer(raw[84:84 + 50 * count], STL)['vertices'].astype(np.float64)


def write_stl(path, triangles):
    triangles = np.asarray(triangles, np.float64)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    data = np.zeros(len(triangles), STL)
    data['normal'], data['vertices'] = normals, triangles
    with open(path, 'wb') as f:
        f.write(f'{Path(path).stem} (world, m)'.encode().ljust(80, b' '))
        f.write(np.uint32(len(triangles)).tobytes())
        f.write(data.tobytes())


def to_world(cad_mm):
    x, y, z = cad_mm[..., 0], cad_mm[..., 1], cad_mm[..., 2]
    return np.stack(((y + 415) / 1000, -x / 1000, (z - 800.00016) / 1000), axis=-1)


def centroid_keys(triangles):
    """Triangles as hashable centroids on a 0.05 mm grid (world m)."""
    return [tuple(k) for k in np.round(triangles.mean(axis=1) * 2e4).astype(np.int64)]


def components(triangles):
    """Label triangles that share vertices."""
    _, index = np.unique(np.round(triangles.reshape(-1, 3) * 1e5).astype(np.int64), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    n = int(index.max()) + 1
    rows = np.concatenate((faces[:, 0], faces[:, 1]))
    cols = np.concatenate((faces[:, 1], faces[:, 2]))
    _, labels = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    return labels[faces[:, 0]]


def decimate(triangles, target):
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(triangles.reshape(-1, 3)),
        o3d.utility.Vector3iVector(np.arange(len(triangles) * 3).reshape(-1, 3)))
    mesh = mesh.merge_close_vertices(1e-6).remove_degenerate_triangles()
    mesh = mesh.simplify_quadric_decimation(target)
    mesh = mesh.remove_degenerate_triangles().remove_unreferenced_vertices()
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    return vertices[faces]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cad_stl', type=Path)
    parser.add_argument('assets', type=Path)
    parser.add_argument('--triangles', type=int, default=FRAME_TRIANGLES)
    args = parser.parse_args()

    world = to_world(read_stl(args.cad_stl))
    print(f'{len(world)} triangles, world bounds {world.reshape(-1, 3).min(0).round(3)} .. '
          f'{world.reshape(-1, 3).max(0).round(3)} m')

    plate_keys = set(centroid_keys(read_stl(args.assets / PLATE)))
    keys = centroid_keys(world)
    in_plate = np.array([k in plate_keys for k in keys])
    if in_plate.sum() != len(plate_keys):
        raise SystemExit(f'{PLATE} no longer matches the CAD ({in_plate.sum()}/{len(plate_keys)} triangles found)')

    # The D435i and its bracket sit on the mast top: separate parts above 0.45 m.
    top = np.flatnonzero(world.mean(axis=1)[:, 2] > .40)
    labels = components(world[top])
    camera = np.zeros(len(world), bool)
    for label in np.unique(labels):
        part = world[top[labels == label]]
        if part[..., 2].min() > .45:
            camera[top[labels == label]] = True
    camera_triangles = world[camera]
    print(f'camera + bracket: {camera.sum()} triangles, bounds '
          f'{camera_triangles.reshape(-1, 3).min(0).round(4)} .. {camera_triangles.reshape(-1, 3).max(0).round(4)} m')

    frame = decimate(world[~camera & ~in_plate], args.triangles)
    print(f'frame: {(~camera & ~in_plate).sum()} -> {len(frame)} triangles')
    stem = args.cad_stl.stem
    write_stl(args.assets / f'{stem}_frame.stl', frame)
    write_stl(args.assets / f'{stem}_camera.stl', camera_triangles)
    print(f'wrote {stem}_frame.stl and {stem}_camera.stl in {args.assets}')


if __name__ == '__main__':
    main()
