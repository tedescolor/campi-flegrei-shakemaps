"""
get_ingv_grid.py -- download the PGA grid of the INGV ShakeMap of one earthquake.

Used for panel c of the example figure (fig_example_comparison.pdf). The grid is read from
shakemap.ingv.it, cropped to the Campi Flegrei area and saved as
results_paper/tables/ingv_shakemap_grid_<event_id>.npz (lon, lat, PGA in % g, map version).

    python get_ingv_grid.py            # default: the earthquake of 21 May 2026 (45927482)
    python get_ingv_grid.py 45927482

Note: INGV may publish new versions of a ShakeMap; the version used is stored in the file.
The paper uses version 8 of event 45927482.
"""
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

EXTENT = (14.00, 14.28, 40.76, 40.92)            # lon0, lon1, lat0, lat1
OUT = Path(__file__).resolve().parent / 'results_paper' / 'tables'


def main(eid):
    url = f'https://shakemap.ingv.it/data/{eid}/current/products/grid.xml'
    txt = urllib.request.urlopen(url, timeout=120).read().decode()
    version = int(re.search(r'shakemap_version="(\d+)"', txt).group(1))
    fields = re.findall(r'<grid_field index="(\d+)" name="(\w+)"', txt)
    ipga = int(next(i for i, n in fields if n == 'PGA')) - 1
    body = txt.split('<grid_data>')[1].split('</grid_data>')[0]
    a = np.array(body.split(), float).reshape(-1, len(fields))
    lon, lat, pga = a[:, 0], a[:, 1], a[:, ipga]
    keep = (lon >= EXTENT[0]) & (lon <= EXTENT[1]) & (lat >= EXTENT[2]) & (lat <= EXTENT[3])
    path = OUT / f'ingv_shakemap_grid_{eid}.npz'
    np.savez_compressed(path, lon=lon[keep], lat=lat[keep], pga_pct_g=pga[keep], version=version)
    print(f'{path.name}: {keep.sum()} grid points, INGV ShakeMap version {version}')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 45927482)
