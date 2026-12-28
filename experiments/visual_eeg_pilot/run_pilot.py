"""Read the published image-feature tensors."""
from pathlib import Path
import collections, io, pickle, zipfile
import numpy as np
HERE = Path(__file__).resolve().parent


class FeatureLoader(pickle.Unpickler):
    """Read only known Torch tensor storage into NumPy; no Torch installation."""
    def __init__(self, blob, archive, prefix):
        super().__init__(io.BytesIO(blob)); self.archive=archive; self.prefix=prefix
    def find_class(self,module,name):
        if (module,name)==('torch._utils','_rebuild_tensor_v2'):
            return self.rebuild
        if module=='torch' and name=='FloatStorage': return np.dtype('<f4')
        if (module,name)==('collections','OrderedDict'): return collections.OrderedDict
        raise ValueError(f'Unexpected feature metadata global: {module}.{name}')
    def persistent_load(self,pid):
        kind,dtype,key,device,numel=pid
        assert kind=='storage'
        a=np.frombuffer(self.archive.read(self.prefix+'/data/'+key),dtype=dtype)
        assert len(a)==numel
        return a
    @staticmethod
    def rebuild(storage,offset,shape,strides,*unused):
        return np.ndarray(shape,dtype=storage.dtype,buffer=storage,
            offset=offset*storage.dtype.itemsize,
            strides=tuple(s*storage.dtype.itemsize for s in strides)).copy()


def load_features(name):
    p=HERE/'assets'/name
    with zipfile.ZipFile(p) as z:
        n=next(n for n in z.namelist() if n.endswith('/data.pkl'))
        d=FeatureLoader(z.read(n),z,n.rsplit('/',1)[0]).load()
    return np.asarray(d['img_features'],dtype=np.float64)
