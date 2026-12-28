"""Paint a FacerFuse reconstruction from the corresponding local RGB-D session.

Run from python/ with .venv/bin/python scripts/paint_scan.py SESSION FUSION OUTPUT
Use --anchor FRAME to favor one sharp portrait and avoid averaging expressions.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from numba import njit
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


@njit(cache=True)
def accumulate(points, normals, pose, intr, lut, depth, photo, sums, gain, hair):
    h, w = depth.shape
    ch, cw = photo.shape[:2]
    fx, fy, cx, cy, ox, oy = intr
    radius = np.hypot(max(ox, w-ox), max(oy, h-oy))
    for i in range(len(points)):
        x = points[i,0]-pose[0,3]
        y = points[i,1]-pose[1,3]
        z = points[i,2]-pose[2,3]
        nx, ny, nz = normals[i]
        facing = -(nx*x + ny*y + nz*z)
        if facing <= 0:
            continue
        facing /= max(1e-8, np.sqrt(x*x + y*y + z*z))
        d = x*pose[0,2] + y*pose[1,2] + z*pose[2,2]
        if d < .08 or facing < .13:
            continue
        a = fx*(x*pose[0,0] + y*pose[1,0] + z*pose[2,0])/d + cx-ox
        b = fy*(x*pose[0,1] + y*pose[1,1] + z*pose[2,1])/d + cy-oy
        t = min(1., np.hypot(a,b)/radius)*(len(lut)-1)
        k = min(int(t),len(lut)-2)
        mag = 1 + lut[k] + (t-k)*(lut[k+1]-lut[k])
        u, v = ox+a*mag, oy+b*mag
        edge = min(u,v,w-1-u,h-1-v)
        if edge < 1:
            continue
        # Reject occlusion and disagreement with measured depth. Widen for oblique views.
        delta = abs(depth[int(v+.5),int(u+.5)]-d)
        if delta > .012 + .012*(1-facing):
            continue
        # Reduce background bleed at silhouettes and hair boundaries.
        row,col = int(v+.5),int(u+.5)
        margin = 1.
        if edge > 3:
            for dj,di in ((0,-3),(0,3),(-3,0),(3,0)):
                if abs(depth[row+dj,col+di]-d) > .035:
                    margin *= .12
        if gain > 1:
            gain_here = 1 + (gain-1)*max(0.,min(1.,(facing-.45)/.35))**2
        else:
            gain_here = 1.
        weight = margin * gain_here * facing**4 * min(1.,edge/18)**2 / (d*d*(1+(delta/.006)**2))
        # TrueDepth and color share a field of view, with independent pixel grids.
        u = min(cw-1.00001,max(0.,(u+.5)*cw/w-.5))
        v = min(ch-1.00001,max(0.,(v+.5)*ch/h-.5))
        j, k = int(v), int(u)
        r, s = v-j, u-k
        if hair[i] > 0:
            row,col = int(v+.5),int(u+.5)
            # Prefer darker, hair-like observations to bright background through strands.
            brightness = (float(photo[row,col,0])+photo[row,col,1]+photo[row,col,2])/3
            if hair[i] > .08 and brightness > 102:
                continue
            weight /= 1+hair[i]*max(0.,(brightness-66)/24)**6
        for c in range(3):
            top = (1-s)*photo[j,k,c]+s*photo[j,k+1,c]
            bottom = (1-s)*photo[j+1,k,c]+s*photo[j+1,k+1,c]
            sums[i,c] += weight*((1-r)*top+r*bottom)
        sums[i,3] += weight


def complete(mesh, sums):
    seen = sums[:,3] > 0
    if not seen.any():
        raise ValueError("No RGB-D overlap. Check poses, mesh and session.")
    colors = sums[:,:3]/np.maximum(sums[:,3:],1e-20)
    # Initialize unseen islands from nearby observations, then diffuse along the mesh.
    missing = np.flatnonzero(~seen)
    if len(missing):
        known = np.flatnonzero(seen)
        _, idx = cKDTree(mesh.vertices[known]).query(mesh.vertices[missing])
        colors[missing] = colors[known[idx]]
        a,b = mesh.edges.T
        adj = coo_matrix((np.ones(len(a)), (a,b)), shape=(len(seen),)*2).tocsr()
        adj = (adj+adj.T)[missing]
        degree = np.maximum(1,adj.sum(axis=1).A)
        for _ in range(32):
            colors[missing] = (adj @ colors)/degree
    # Suppress isolated bright streaks where the camera saw the wall through hair.
    a,b = mesh.edges.T
    adj = coo_matrix((np.ones(len(a)), (a,b)), shape=(len(seen),)*2).tocsr()
    adj = adj+adj.T
    degree = np.maximum(1,adj.sum(axis=1).A)
    local = colors.copy()
    for _ in range(18):
        local = (adj @ local)/degree
    excess = colors.mean(axis=1)-local.mean(axis=1)
    colors -= np.maximum(0,excess-18)[:,None]*.85
    return np.uint8(np.clip(colors+.5,0,255)), seen


def paint(session, fusion, output, anchor=None, step=6, geometry=None, hair=None):
    meta = json.loads((session/'session.json').read_text())
    track = json.loads((fusion/'poses.json').read_text())
    mesh = trimesh.load(geometry or fusion/'head.ply', process=False)
    points = np.asarray(mesh.vertices)
    normals = np.ascontiguousarray(mesh.vertex_normals)
    if hair is None:
        hair = np.zeros(len(points))
    sums = np.zeros((len(points),4))
    lens = meta.get('lens_distortion', {})
    K = meta['intrinsics']
    intr = np.array([K[k] for k in ('fx','fy','cx','cy')] +
                    lens.get('center',[K['cx'],K['cy']]),float)
    lut = np.array(lens.get('lookup_table',[0,0]),float)
    D = meta['depth']
    shape = D['height'], D['width']
    used = []
    for n,(i,P,info) in enumerate(zip(track['frame_ids'], track['poses_world_from_camera'],
                                      track['info'], strict=True)):
        if not info['ok'] or (n%step and i != anchor):
            continue
        frame = meta['frames'][i]
        if not frame.get('color'):
            continue
        depth = np.fromfile(session/frame['depth'],'<u2').reshape(shape)*D['scale_m']
        with Image.open(session/frame['color']) as im:
            rgb = np.asarray(im.convert('RGB'))
        if rgb.shape[0]*shape[1] != rgb.shape[1]*shape[0]:
            raise ValueError("Expected aligned color and depth with the same aspect ratio")
        accumulate(points,normals,np.asarray(P,float),intr,lut,depth,rgb,sums,
                   2400.0/step if i == anchor else 1., hair)
        used.append(i)
    if anchor is not None and anchor not in used:
        raise ValueError("Anchor unavailable or tracking failed")
    colors, seen = complete(mesh,sums)
    print(len(used),'frames,',seen.sum(),'of',len(seen),'directly painted',seen.mean())
    output.mkdir(parents=True, exist_ok=True)
    mesh.visual.vertex_colors = colors
    mesh.export(output/'portrait.ply')
    # glTF expects linear vertex colors, while the PLY and previews use sRGB.
    srgb = colors.astype(float)/255
    linear = np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
    mesh.visual.vertex_colors = np.uint8(linear*255+.5)
    mesh.apply_transform(np.diag([-1.,1.,-1.,1.]))
    mesh.export(output/'portrait.glb')
    np.savez_compressed(output/'coverage.npz',seen=seen,frames=used)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('session','fusion','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--anchor',type=int)
    parser.add_argument('--step',type=int,default=6)
    paint(**vars(parser.parse_args()))
