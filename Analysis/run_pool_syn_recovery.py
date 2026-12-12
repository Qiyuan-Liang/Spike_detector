"""Execute the recovered notebook, saving completed-cell checkpoints and progress."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient


if __name__ == '__main__':
    path = Path(__file__).resolve().with_name('Pool_syn.ipynb')
    notebook = nbformat.read(path, as_version=4)

    def completed(cell, cell_index, **kwargs):
        print(f'Completed cell {cell_index + 1}/{len(notebook.cells)}', flush=True)
        for item in cell.get('outputs', []):
            if item.output_type == 'stream':
                print(item.text[-2500:], flush=True)
        nbformat.write(notebook, path)

    client = NotebookClient(notebook, timeout=7200, kernel_name='python3',
                            resources={'metadata': {'path': str(path.parent)}},
                            on_cell_executed=completed)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, path)
