"""Canonical space of P3 NLF: template volume, Laplacian eigenfunctions, GPSNet.

NLF localizes any point by its position in a canonical template. The
template's "global point signature" (GPS) is the first 1024 non-constant
eigenfunctions of the Laplace operator on the template's volume, and a
small network (GPSNet) is fitted to reproduce them at any position. The
official files are not distributed, so they are rebuilt here following the
official steps (nlf/tf/canonical/{canonical_space,tetmesh_eig}.py,
nlf/pt/canonical/distill.py):

  1. ``--mesh`` (CPU): SMPL neutral, mean shape, in the official
     "stretched" canonical pose (legs 40 deg and arms 15 deg apart),
     vertices symmetrized left/right; tetrahedralized with TetGen
     ("VDqpa3e-8"); linear finite-element stiffness and mass matrices;
     1025 smallest generalized eigenpairs (shift -0.01, tol 0.1). The
     official run of this step takes about 1 h 20 min on a desktop CPU.
  2. ``--distill`` (GPU): GPSNet (Fourier 512, GELU 2048, out 1024) fitted
     by MSE to eigenvectors 1..1024 of the nodes: Adam 1e-2, cosine,
     200k steps, batch 1024, 10% held out.

For another category, replace the template mesh and the canonical pose; the
rest is unchanged.

Difference from the official steps: the canonical joint positions (the NLF
queries of the 24 points) are the posed model's joints, averaged with their
mirrored partners; the official fits body parameters to the symmetrized mesh
with ``smplfitter`` (not installed here) and reads the joints of that fit.

Usage (from the repository root):
    .venv/bin/python -u keypoint_detection/03_3d_keypoint_detection/exp03004_arch_comparison/prepare_nlf_canonical.py --mesh
    .venv/bin/python -u .../prepare_nlf_canonical.py --distill --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sparse
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib_common"))

from keypoints3d.joints import FLIP_INDEX  # noqa: E402

BODY_MODELS = HERE.parents[2] / "datasets" / "body_models"
OUT = HERE / "nlf_canonical"


def canonical_pose() -> np.ndarray:
    """(24, 3) axis-angle of the official stretched canonical pose.

    Rotations about the z axis: hips +-40 deg, collar bones and shoulders
    +-15 deg (left positive); everything else zero.
    """
    pose = np.zeros((24, 3))
    for left, right, degrees in ((1, 2, 40), (13, 14, 15), (16, 17, 15)):
        pose[left, 2], pose[right, 2] = np.deg2rad(degrees), -np.deg2rad(degrees)
    return pose


def symmetrize(vertices: np.ndarray) -> np.ndarray:
    """Average each vertex with its optimally matched mirror vertex.

    Args:
        vertices: (V, 3) mesh vertices.

    Returns:
        (V, 3) left/right-symmetric vertices.
    """
    mirrored = vertices * [-1.0, 1.0, 1.0]
    cost = np.linalg.norm(vertices[:, None] - mirrored[None], axis=-1)  # (V, V)
    rows, cols = linear_sum_assignment(cost)
    partner = np.empty(len(vertices), dtype=int)
    partner[rows] = cols
    return (vertices + mirrored[partner]) / 2


def fem_matrices(nodes: np.ndarray, tets: np.ndarray) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
    """Linear finite-element stiffness and mass matrices of a tetrahedral mesh.

    Per tetrahedron with volume V and hat-function gradients g_i:
    stiffness_ij = V g_i . g_j, mass_ij = V / 20 (V / 10 on the diagonal).

    Args:
        nodes: (N, 3) positions.
        tets: (T, 4) node indices.

    Returns:
        (stiffness, mass), both (N, N) sparse.
    """
    corners = nodes[tets]  # (T, 4, 3)
    edges = corners[:, 1:] - corners[:, :1]  # (T, 3, 3) rows = edge vectors from corner 0
    volume = np.abs(np.linalg.det(edges)) / 6
    volume = np.where(volume > 0, volume, 1e-4 * volume.mean())
    # Gradients of the barycentric coordinates 1..3 are the columns of inv(edges).
    inverse = np.linalg.inv(edges)  # (T, 3, 3)
    grads = np.concatenate((-inverse.sum(2, keepdims=True), inverse), 2).transpose(0, 2, 1)  # (T, 4, 3)
    local_k = volume[:, None, None] * grads @ grads.transpose(0, 2, 1)  # (T, 4, 4)
    local_m = volume[:, None, None] / 20 * (np.ones((4, 4)) + np.eye(4))
    rows = np.repeat(tets, 4, axis=1).reshape(-1)
    cols = np.tile(tets, (1, 4)).reshape(-1)
    n = len(nodes)
    stiffness = sparse.csc_matrix((local_k.reshape(-1), (rows, cols)), shape=(n, n))
    mass = sparse.csc_matrix((local_m.reshape(-1), (rows, cols)), shape=(n, n))
    return stiffness, mass


def build_mesh(num_eigen: int) -> None:
    """Step 1: canonical mesh, tetrahedra, eigenpairs (CPU).

    Args:
        num_eigen: Number of eigenpairs (official 1025).
    """
    import smplx
    import tetgen

    OUT.mkdir(exist_ok=True)
    started = time.monotonic()
    model = smplx.create(str(BODY_MODELS), "smpl", gender="neutral")
    pose = torch.tensor(canonical_pose(), dtype=torch.float32)
    with torch.no_grad():
        output = model(global_orient=pose[None, 0], body_pose=pose[None, 1:].reshape(1, -1))
    vertices = output.vertices[0].double().numpy()
    joints = output.joints[0, :24].double().numpy()
    vertices = symmetrize(vertices)
    joints = (joints + joints[list(FLIP_INDEX)] * [-1.0, 1.0, 1.0]) / 2
    print(f"canonical mesh {vertices.shape}, {time.monotonic() - started:.0f} s", flush=True)
    generator = tetgen.TetGen(vertices, model.faces.astype(np.int32))
    generator.make_manifold(verbose=True)
    nodes, tets, *_ = generator.tetrahedralize(switches="VDqpa3e-8")
    print(f"tetrahedra: {len(nodes)} nodes, {len(tets)} cells, {time.monotonic() - started:.0f} s", flush=True)
    stiffness, mass = fem_matrices(nodes, tets)
    eigenvalues, eigenvectors = eigsh(stiffness, num_eigen, mass, sigma=-0.01, tol=1e-1)
    print(f"eigenpairs: {num_eigen}, {time.monotonic() - started:.0f} s", flush=True)
    np.savez(OUT / "canonical.npz", nodes=nodes.astype(np.float32), eigenvalues=eigenvalues,
             eigenvectors=eigenvectors.astype(np.float32), queries=joints.astype(np.float32),
             vertices=vertices.astype(np.float32))


def distill(device: str, steps: int, batch_size: int) -> None:
    """Step 2: fit GPSNet to the eigenvectors (GPU).

    Args:
        device: torch device.
        steps: Optimizer steps (official 200k).
        batch_size: Nodes per step (official 1024).
    """
    from keypoints3d.models.nlf import GPSNet

    data = np.load(OUT / "canonical.npz")
    x = torch.tensor(data["nodes"])
    y = torch.tensor(data["eigenvectors"][:, 1:1025])
    generator = torch.Generator().manual_seed(0)
    order = torch.randperm(len(x), generator=generator)
    held = order[: len(x) // 10]
    train = order[len(x) // 10 :]
    model = GPSNet(data["nodes"], 512, 2048, y.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    x, y = x.to(device), y.to(device)
    for step in range(steps):
        index = train[torch.randint(len(train), (batch_size,), generator=generator)].to(device)
        loss = torch.nn.functional.mse_loss(model(x[index]), y[index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0 or step == steps - 1:
            with torch.no_grad():
                held_loss = torch.nn.functional.mse_loss(model(x[held.to(device)]), y[held.to(device)])
            print(f"step {step} loss {loss.item():.5f} held-out {held_loss.item():.5f}", flush=True)
    torch.save(model.state_dict(), OUT / "gps.pt")


def main() -> None:
    """Parse arguments and run the requested steps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", action="store_true")
    parser.add_argument("--distill", action="store_true")
    parser.add_argument("--num-eigen", type=int, default=1025)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.mesh:
        build_mesh(args.num_eigen)
    if args.distill:
        distill(args.device, args.steps, args.batch_size)


if __name__ == "__main__":
    main()
