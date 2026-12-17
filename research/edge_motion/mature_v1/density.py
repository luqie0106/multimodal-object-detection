"""One separable, strictly increasing full-frame resampling from source RGB.
Map arrays index continuous pixel edges, not centers. Guides are detector xyxy,score.
"""
import cv2
import numpy as np


def axis_map(n, edges, scores, mode='edge'):
    if mode == 'uniform' or len(edges) == 0:
        return np.arange(n+1,dtype=float)
    length = edges[:,1]-edges[:,0]
    # Same total mass and uncertainty for center and boundary arms.
    sigma = np.maximum(12.,length/4)
    loc = edges.mean(1,keepdims=True) if mode == 'center' else edges
    x = np.arange(n)+.5
    k = np.exp(-.5*((x-loc[:,:,None])/sigma[:,None,None])**2)
    k /= k.sum(2,keepdims=True)
    risk = (scores/np.maximum(length,8.)) @ k.mean(1)
    # Positive floor = mean risk. Minimize sum((risk+floor)/density).
    r = np.sqrt(1+risk/risk.mean())
    lo,hi = 0.,1.75
    for _ in range(36):
        mid = (lo+hi)/2
        if np.clip(mid*r,.75,1.75).mean() < 1:
            lo = mid
        else:
            hi = mid
    density = np.clip(hi*r,.75,1.75)
    if mode == 'shift':
        density = np.roll(density,n//2)
    mapping = np.r_[0.,np.cumsum(density)]
    return mapping*(n/mapping[-1])


def maps(guides,width,height,mode):
    if mode not in ('uniform','center','shift','edge'):
        raise ValueError(mode)
    g = guides[guides[:,4]>=.10]
    return tuple(axis_map(n,g[:,[j,j+2]],g[:,4],mode) for j,n in enumerate([width,height]))


def source_view(rgb,axes):
    coords = []
    for f,size in zip(axes,rgb.shape[1::-1]):
        n = len(f)-1
        u = np.interp(np.arange(n)+.5,f,np.arange(n+1))
        coords.append((u*(size/n)-.5).astype(np.float32))
    return cv2.remap(rgb,*np.meshgrid(*coords),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def restore(boxes,axes):
    rows = boxes.astype(np.float64,copy=True)
    for j,f in enumerate(axes):
        rows[:,[j,j+2]] = np.interp(rows[:,[j,j+2]],f,np.arange(len(f)))
    return rows[ (rows[:,2]>rows[:,0]) & (rows[:,3]>rows[:,1]) ]

