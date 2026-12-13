"""Run the spectral CVAE training command with one physical condition."""

from train_spectra import main

if __name__ == "__main__":
    main(require_condition=True)
