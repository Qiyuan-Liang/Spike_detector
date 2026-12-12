"""Illustrative local XY footprints, never anatomical boundaries or fit inputs."""
import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from matplotlib.path import Path
from matplotlib.patches import PathPatch


def _filled_envelope(points,unique,padding):
    """Convex sampled-ROI envelope plus a rounded isotropic display margin."""
    if len(unique)==1:return np.linalg.norm(points-unique[0],axis=1)<=padding
    if len(unique)>=3 and np.linalg.matrix_rank(unique-unique.mean(axis=0))==2:
        hull=ConvexHull(unique);vertices=unique[hull.vertices]
        inside=np.all(points@hull.equations[:,:2].T+hull.equations[:,2]<=1e-9,axis=1)
        edges=list(zip(vertices,np.roll(vertices,-1,axis=0)))
    else:
        direction=unique[-1]-unique[0];projection=unique@direction
        edges=[(unique[projection.argmin()],unique[projection.argmax()])]
        inside=np.zeros(len(points),bool)
    distance2=np.full(len(points),np.inf)
    for a,b in edges:
        vector=b-a;fraction=np.clip((points-a)@vector/np.dot(vector,vector),0,1)
        delta=points-(a+fraction[:,None]*vector)
        distance2=np.minimum(distance2,np.einsum('ij,ij->i',delta,delta))
    return inside|(distance2<=padding**2)


def local_region_grid(coordinates,xlim,ylim,radius_um=None,resolution=360,fill_gaps=True):
    """Nearest-ROI coloring inside a common display envelope; outside transparent.

    The automatic radius is median nearest-neighbor spacing across distinct XY
    positions, not fitted separately to CS/Vm or chosen to improve separation.
    With fill_gaps=True the sampled convex envelope is painted continuously,
    including gaps between groups. Radius pads its outer boundary. False restores
    the older isolated local-radius footprints. This is a display interpolation,
    never an inferred anatomical boundary. Both partitions share the same grid.
    """
    xy=np.asarray(coordinates,float)[:,:2]
    if not len(xy) or not np.isfinite(xy).all():
        raise ValueError('Local cluster regions require finite XY coordinates')
    unique=np.unique(xy,axis=0)
    if radius_um is None:
        radius=float(np.median(cKDTree(unique).query(unique,k=2)[0][:,1])) if len(unique)>1 else 10.
    else:radius=float(radius_um)
    if not np.isfinite(radius) or radius<=0:raise ValueError('region_radius_um must be finite and positive, or None')
    x=np.linspace(*xlim,int(resolution));y=np.linspace(*ylim,int(resolution));xx,yy=np.meshgrid(x,y)
    points=np.column_stack([xx.ravel(),yy.ravel()])
    distance,nearest=cKDTree(xy).query(points)
    supported=_filled_envelope(points,unique,radius) if fill_gaps else distance<=radius
    return dict(x=x,y=y,nearest=nearest.reshape(xx.shape),supported=supported.reshape(xx.shape),radius_um=radius,fill_gaps=bool(fill_gaps))


def draw_local_regions(ax,grid,labels,palette,alpha=.18,outline=False):
    """Color the shared envelope by fixed nearest-ROI membership, not a new fit."""
    labels=np.asarray(labels,int);field=labels[grid['nearest']];artists=[]
    for group in np.unique(labels):
        if group<=0:continue
        mask=grid['supported']&(field==group)
        if not mask.any():continue
        color=palette[(group-1)%len(palette)]
        # Extract compound paths including holes, then replace contour collections
        # with vector patches so scatter collections continue to mean actual ROIs.
        contour=ax.contourf(grid['x'],grid['y'],mask.astype(float),levels=[.5,1.5])
        for vertices,codes in zip(contour.allsegs[0],contour.allkinds[0]):
            patch=PathPatch(Path(vertices,codes),facecolor='none' if outline else color,
                edgecolor=color if outline else 'none',alpha=.85 if outline else float(alpha),
                linewidth=1.5 if outline else 0.,linestyle='--' if outline else '-',
                zorder=1.2 if outline else .5)
            patch.set_gid(f'local-region-{group}')
            ax.add_patch(patch);artists.append(patch)
        contour.remove()
    return artists
