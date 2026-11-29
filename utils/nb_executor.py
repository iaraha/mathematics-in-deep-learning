from pathlib import Path
import os
import sys
import nbclient
import nbformat
from traitlets.config import Config

def execute_notebook(
        nb_path: Path,
        version: object = 4,
        timeout: object = 600,
        kernel_name: object = 'python3') -> None:

    nb_path = nb_path.resolve()
    with nb_path.open("r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=version)

    env = os.environ.copy()
    env['CURRENT_NOTEBOOK'] = str(nb_path)
    root = Path(__file__).resolve().parents[1]
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(root), env.get('PYTHONPATH'))))
    env['PATH'] = os.pathsep.join(filter(None, (str(Path(sys.executable).parent), env.get('PATH'))))

    client = nbclient.NotebookClient(
        nb, timeout=timeout, kernel_name=kernel_name,
        config=Config({'KernelManager': {'transport': 'tcp'}}))
    client.execute(cwd=str(nb_path.parent), env=env)
