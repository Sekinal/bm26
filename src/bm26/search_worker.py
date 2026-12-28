"""Run a PySR search in a fresh process.

Starting Julia after PyTorch in one process can crash (pytorch/pytorch#78829), and the
pipeline needs PyTorch for the teacher. This module must therefore never import it.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import TypeAdapter

from bm26.config import PairwiseLoss, PySRConfig
from bm26.evolve import DistillationData, RawEquation, run_symbolic_search

_EQUATIONS = TypeAdapter(list[RawEquation])


def run_isolated_search(
    data: DistillationData, config: PySRConfig, loss: PairwiseLoss, seed: int
) -> list[RawEquation]:
    """Do the same as `run_symbolic_search`, in a child process."""
    with tempfile.TemporaryDirectory(prefix="bm26-search-") as directory:
        request, response = Path(directory, "request.pkl"), Path(directory, "response.json")
        request.write_bytes(pickle.dumps((data, config, loss, seed)))
        command = [sys.executable, "-m", "bm26.search_worker", str(request), str(response)]
        # A failed search raises CalledProcessError; Julia's own output stays visible.
        subprocess.run(command, check=True)  # noqa: S603
        return _EQUATIONS.validate_json(response.read_bytes())


def main() -> None:
    """Serve one request written by `run_isolated_search`."""
    request, response = (Path(argument) for argument in sys.argv[1:])
    data, config, loss, seed = pickle.loads(request.read_bytes())  # noqa: S301
    response.write_bytes(_EQUATIONS.dump_json(run_symbolic_search(data, config, loss, seed)))


if __name__ == "__main__":
    main()
