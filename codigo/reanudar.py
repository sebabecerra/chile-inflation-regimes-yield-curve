"""Mapa en paralelo que guarda cada tarea al terminarla y retoma después de un corte."""
import hashlib
import os
import pickle
from multiprocessing import Pool

import numpy as np


def huella(*objetos):
    """Identifica los insumos; si cambian, los parciales antiguos no se usan."""
    h = hashlib.sha256()
    for o in objetos:
        if isinstance(o, np.ndarray):
            h.update(str((o.shape, o.dtype)).encode() + np.ascontiguousarray(o).tobytes())
        else:
            h.update(repr(o).encode())
    return h.hexdigest()[:12]


def _leer(archivo):
    """Registros completos del archivo; recorta un último registro a medio escribir."""
    hechos, fin = {}, 0
    if archivo.exists():
        with open(archivo, "rb") as f:
            while True:
                try:
                    k, r = pickle.load(f)
                except (EOFError, pickle.UnpicklingError):
                    break
                hechos[k], fin = r, f.tell()
        if fin < archivo.stat().st_size:
            os.truncate(archivo, fin)
    return hechos


def _una(arg):
    f, clave, tarea = arg
    return clave, f(tarea)


def mapa(f, tareas, claves, archivo):
    """Como pool.map(f, tareas), en el mismo orden, sin repetir lo ya guardado en archivo."""
    archivo.parent.mkdir(parents=True, exist_ok=True)
    hechos = _leer(archivo)
    faltan = [(f, k, t) for k, t in zip(claves, tareas) if k not in hechos]
    print(f"{archivo.name}: {len(tareas) - len(faltan)} de {len(tareas)} ya guardadas", flush=True)
    if faltan:
        with Pool(os.cpu_count()) as pool, open(archivo, "ab") as g:
            for k, r in pool.imap_unordered(_una, faltan, chunksize=1):
                g.write(pickle.dumps((k, r)))
                g.flush()
                os.fsync(g.fileno())
                hechos[k] = r
                print(f"  {len(hechos)}/{len(tareas)}", flush=True)
    return [hechos[k] for k in claves]
