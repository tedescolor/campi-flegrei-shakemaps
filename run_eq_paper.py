# Executes eq_paper.ipynb in place, saving the notebook after EVERY cell, so outputs are kept
# in the file even if the run stops half way.
import sys, time, nbformat
from nbclient import NotebookClient

NB = 'eq_paper.ipynb'
nb = nbformat.read(NB, as_version=4)
t0 = time.time()

def saved(cell, cell_index, execute_reply, **kw):
    nbformat.write(nb, NB)
    print(f'[{time.strftime("%H:%M:%S")}] cell {cell_index:3d}/{len(nb.cells)-1} done '
          f'({(time.time()-t0)/60:6.1f} min)', flush=True)

client = NotebookClient(nb, timeout=None, kernel_name='python3', allow_errors=False,
                        resources={'metadata': {'path': '.'}}, on_cell_executed=saved)
try:
    client.execute()
    print('NOTEBOOK FINISHED', flush=True)
finally:
    nbformat.write(nb, NB)
