# /// script
# requires-python = "==3.12.*"
# dependencies = ["mlx==0.32.4", "mlx-audio[stt]==0.6.3", "numpy==2.5.5"]
# ///
"""Entrypoint for Nemo Twin Stage-1 Two-Speed UDS Engine."""

from twin_engine.server import main

if __name__ == "__main__":
    main()
