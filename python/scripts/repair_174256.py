"""Localized hair repair for the 17:42:56 scan in FacerFuse world coordinates."""
from pathlib import Path
import numpy as np
import trimesh
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from paint_scan import paint
from portrait_views import preview
from portrait_viewer import build


def mask(vertices):
    x,y,z = vertices.T*1000
    # Feather above the temple and over the part, stopping short of the brow.
    return (np.clip((x+68)/48,0,1)*np.clip((y+40)/28,0,1)
            *np.clip((x+.76*y-1)/14,0,1)*np.clip((465-z)/48,0,1))


def smooth(mesh, weight):
    v = np.array(mesh.vertices)
    ids = np.flatnonzero(weight>0)
    a,b = mesh.edges.T
    adj = coo_matrix((np.ones(len(a)),(a,b)),shape=(len(v),)*2).tocsr()
    adj = (adj+adj.T)[ids]
    # Implicit Laplacian smoothing with fixed boundary, only on the affected locks.
    degree = adj.sum(axis=1).A1
    pin = degree/(155*weight[ids]**2)
    mat = diags(pin+degree)-adj[:,ids]
    displacement = spsolve(mat,adj@v-degree[:,None]*v[ids])
    v[ids] += displacement
    print('region',len(ids),'movement mm',np.percentile(np.linalg.norm(displacement,axis=1)*1000,[50,95,100]))
    return trimesh.Trimesh(v,mesh.faces,process=False)


if __name__ == '__main__':
    fusion = Path('out/scan_174256_live')
    target = Path('out/scan_174256_repaired')
    target.mkdir(exist_ok=True)
    original = trimesh.load(fusion/'head.ply',process=False)
    # Protect the skin at the hairline using the first unrestricted color pass.
    reference = trimesh.load('out/scan_174256_color/portrait.ply',process=False)
    assert np.array_equal(original.vertices,reference.vertices)
    r,g,b = reference.visual.vertex_colors[:,:3].astype(float).T
    skin = np.clip((r-g-25)/14,0,1)*np.clip((r-108)/30,0,1)
    x,y,z = original.vertices.T*1000
    hair = mask(original.vertices)*np.clip((x+np.maximum(y-38,0)*1.25+6)/14,0,1)
    hair *= 1-skin
    # Avoid abrupt changes of displacement across the color boundary.
    adj = original.edges
    graph = coo_matrix((np.ones(len(adj)),adj.T),shape=(len(r),len(r))).tocsr()
    graph = graph+graph.T
    degree = np.maximum(1,graph.sum(axis=1).A1)
    weights = hair.copy()
    for _ in range(24):
        weights = (graph@weights)/degree
    mesh = smooth(original, weights)
    mesh.export(target/'head.ply',vertex_normal=True)
    paint(Path('data/scans/20261212-174256'),fusion,target,anchor=120,step=1,
          geometry=target/'head.ply',hair=hair)
    preview(target, Path('out/scan_174256_color'))
    build(target)
