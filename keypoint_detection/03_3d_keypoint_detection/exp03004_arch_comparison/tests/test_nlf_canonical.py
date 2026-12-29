"""P3 NLF canonical space: finite-element matrices and symmetrization."""

from __future__ import annotations

import sys
import unittest

import numpy as np
import scipy.sparse as sparse
from common import EXPERIMENT, vendor

sys.path.insert(0, str(EXPERIMENT))

from prepare_nlf_canonical import canonical_pose, fem_matrices, symmetrize  # noqa: E402

SOURCE = vendor("nlf") / "nlf" / "tf" / "canonical"


@unittest.skipUnless(SOURCE.exists(), "vendor/nlf missing")
class CanonicalTests(unittest.TestCase):
    """CPU checks against the official functions."""

    def test_fem_matches_official(self) -> None:
        """Stiffness and mass equal the official ``fem_tetra`` on random tetrahedra."""
        from reference_loader import load_definitions

        space = load_definitions(SOURCE / "tetmesh_eig.py", {"fem_tetra"}, {"np": np, "sparse": sparse})
        rng = np.random.default_rng(0)
        nodes = rng.normal(size=(30, 3))
        tets = np.stack([rng.choice(30, 4, replace=False) for _ in range(40)])
        k_ref, m_ref = space["fem_tetra"](nodes, tets)
        k, m = fem_matrices(nodes, tets)
        n = k_ref.shape[0]
        np.testing.assert_allclose(k[:n, :n].toarray(), k_ref.toarray(), atol=1e-9)
        np.testing.assert_allclose(m[:n, :n].toarray(), m_ref.toarray(), atol=1e-12)

    def test_symmetrize_matches_official(self) -> None:
        """Mirror matching equals the official ``symmetrize_verts``."""
        from reference_loader import load_definitions
        from scipy import optimize

        space = load_definitions(SOURCE / "canonical_space.py", {"symmetrize_verts", "get_canonical_pose"},
                                 {"np": np, "scipy": type("S", (), {"optimize": optimize})})
        rng = np.random.default_rng(1)
        verts = rng.normal(size=(50, 3))
        np.testing.assert_allclose(symmetrize(verts), space["symmetrize_verts"](verts), atol=1e-12)
        np.testing.assert_allclose(canonical_pose().reshape(-1), space["get_canonical_pose"](), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
