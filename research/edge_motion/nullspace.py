"""Isolate horizontal detail orthogonal to a floating-point PIL-like RGB resize.
Independent of detector scores. Luma only. The historical RGB path stays intact.
"""
from io import BytesIO
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix, diags
from scipy.linalg import cholesky_banded, cho_solve_banded


def setup():
    # Sample the exact horizontal float operator, including Pillow's border handling.
    basis = Image.fromarray(np.eye(1920,dtype=np.float32))
    a = csr_matrix(np.asarray(basis.resize((1024,1920),Image.Resampling.BILINEAR)).T.copy())
    gram = a@a.T
    # Every column participates in at most two neighboring triangle kernels.
    assert abs(gram-diags([gram.diagonal(-1),gram.diagonal(),gram.diagonal(1)],[-1,0,1])).nnz==0
    chol = cholesky_banded(np.stack([gram.diagonal(),np.r_[gram.diagonal(-1),0]]),lower=True)
    return a,chol


def components(op,buf,check=False):
    a,chol = op
    with Image.open(BytesIO(buf)) as im:
        assert im.size==(1920,1080)
        lum = im.convert('L').convert('F')
        vertical = np.asarray(lum.resize((1920,1024),Image.Resampling.BILINEAR))
        if check:
            reference = np.asarray(lum.resize((1024,1024),Image.Resampling.BILINEAR))
    y = a@vertical.T
    low = (a.T@cho_solve_banded((chol,True),y)).T
    high = vertical-low
    audit = {}
    if check:
        audit = dict(max_abs_null=float(abs(a@high.T).max()),
                     max_abs_separable=float(abs(reference-y.T).max()),
                     rms_null=float(np.mean(high**2)**.5))
    return low,high,audit
