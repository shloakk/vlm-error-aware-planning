"""Launch legacy VAD training with its Python 3.8 compatibility imports."""

import distutils.version  # noqa: F401 -- required by torch 1.9 tensorboard shim
import runpy
import sys


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: vad_train_entrypoint.py TRAIN_SCRIPT [ARGS ...]")

    train_script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(train_script, run_name="__main__")


if __name__ == "__main__":
    main()
