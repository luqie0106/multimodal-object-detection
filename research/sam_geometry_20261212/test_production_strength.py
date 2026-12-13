"""Synthetic, cache-to-bank regression. No model, real data, GT or scorer."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from production_strength import C, E, P, LEVELS, replay


def test_strength():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = [C.Box(1, (.5, .5, .4, .4), .9), C.Box(2, (.3, .5, .3, .4), .7)]
        size, stem, source = (200, 100), "synthetic", "toy"
        pred, dims = root / "bank.json.gz", root / "sizes.json"
        E.save_bank(pred, {stem: rows})
        C.write_json(dims, {stem: size})
        prompt = C.to_pixel(rows, size)
        ev = {k: np.zeros(2) for k in C.FIELDS}
        ev.update(prompt=prompt, area=np.array([12, 0]),
                  sam=prompt + np.array([[4, -2, 5, 10], [np.nan] * 4]))
        C.save_evidence(C.evidence_path(root, stem), size, {source: ev}, {})
        for level in LEVELS:
            out = root / str(level)
            replay(pred, dims, root, source, level, out)
            got = E.unpack(P.read(out / "predictions.json.gz"))[stem]
            assert [(b.category, b.confidence) for b in got] == [(1, .9), (2, .7)]
            assert got[1] == rows[1]
            if level == 0:
                assert got == rows
            # Final edge fails the S2 gate; scaling cannot bring it back.
            np.testing.assert_allclose(C.to_pixel(got, size)[0], prompt[0] +
                                       level / 100 * np.array([2., -1., 2.5, 0.]))
            assert P.read(out / "recipe.json")["percent"] == level
        E.save_bank(pred, {stem: list(reversed(rows))})
        with np.testing.assert_raises_regex(ValueError, "not aligned"):
            replay(pred, dims, root, source, 33, root / "wrong")


if __name__ == "__main__":
    test_strength()
    print("PASS: four uniform strengths and misaligned-cache rejection")
