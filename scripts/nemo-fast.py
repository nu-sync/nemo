# /// script
# requires-python = "==3.12.*"
# dependencies = ["mlx==0.32.4", "mlx-audio[stt]==0.6.3", "numpy==2.5.5"]
# ///
"""Serve Nemo's preferred rolling engine from its locked environment."""

from nemo_fast.helper import main

if __name__ == "__main__":
    main()
