"""Regenerate the projection verifier fixture using the locked NumPy 2.5.5."""
import argparse
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("nemo_fast") / "projection-verifier.bin"


def seeded_draws():
    """Preserve the original production draw sequence, unscaled."""
    import numpy as np

    if np.__version__ != "2.5.5":
        raise ValueError("Expected the Nemo Fast lock's NumPy 2.5.5")
    rng = np.random.default_rng(2718)
    experts, k, n = 8, 128, 64
    yield rng.integers(0, 8, (experts, n, k), dtype=np.uint8)
    scales = rng.integers(1, 5, (experts, n, 2))
    yield scales
    yield rng.integers(1, 8, scales.shape)
    for width in (3, 6):
        routes = np.array([rng.choice(experts, width, replace=False) for _ in range(41)])
        yield routes
        for gather in (True, False):
            rows = len(routes) if gather else routes.size
            yield rng.integers(-3, 4, (rows, k))


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the checked-in fixture")
    args = parser.parse_args()
    pieces = []
    for draw in seeded_draws():
        compact = draw if draw.dtype == np.uint8 else draw.astype(np.int8)
        np.testing.assert_array_equal(compact.astype(draw.dtype, copy=False), draw)
        pieces.append(compact.tobytes())
    expected = b"".join(pieces)
    if args.write:
        FIXTURE.write_bytes(expected)
    elif FIXTURE.read_bytes() != expected:
        raise ValueError("Projection verifier fixture does not match the pinned draws")
    print(f"{sha256(expected).hexdigest()}  {len(expected)} bytes")


if __name__ == "__main__":
    main()
