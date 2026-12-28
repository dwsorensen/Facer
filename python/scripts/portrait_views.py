"""Render local previews from paint_scan.py output with an orthographic z-buffer."""
import sys
from pathlib import Path
import numpy as np
import trimesh
from numba import njit
from PIL import Image


@njit(cache=True)
def draw(p, faces, colors, w, h):
    pixels = np.full((h,w,3),24,np.uint8)
    depth = np.full((h,w),np.inf)
    for a,b,c in faces:
        x,y,z = p[a]
        u,v,d = p[b]
        r,s,e = p[c]
        det = (u-x)*(s-y)-(r-x)*(v-y)
        if abs(det)<1e-8:
            continue
        for j in range(max(0,int(min(y,v,s))), min(h,int(max(y,v,s))+1)):
            for i in range(max(0,int(min(x,u,r))), min(w,int(max(x,u,r))+1)):
                l = ((i-x)*(s-y)-(j-y)*(r-x))/det
                m = ((u-x)*(j-y)-(v-y)*(i-x))/det
                k = 1-l-m
                if min(k,l,m)<0:
                    continue
                t = k*z+l*d+m*e
                if t<depth[j,i]:
                    depth[j,i] = t
                    for q in range(3):
                        pixels[j,i,q] = min(255,k*colors[a,q]+l*colors[b,q]+m*colors[c,q])
    return pixels


def preview(folder, before=None):
    mesh = trimesh.load(folder/'portrait.ply',process=False)
    colors = mesh.visual.vertex_colors[:,:3].astype(float)
    seen = np.load(folder/'coverage.npz')['seen']
    center = np.array([-.055,-.069,.395])
    def view(angle, mode='rgb'):
        t = np.radians(angle)
        a,b = np.cos(t),np.sin(t)
        R = np.array([[-a,0,b],[0,-1,0],[b,0,a]])
        p = (mesh.vertices-center) @ R.T * 3000 + [480,600,0]
        n = mesh.vertex_normals @ R.T
        light = np.maximum(0,n @ [-.32,-.44,-.84])[:,None]
        rgb = colors*(.86+.16*light)
        if mode == 'clay':
            rgb = np.broadcast_to(65+161*light,colors.shape)
        elif mode == 'coverage':
            rgb = np.where(seen[:,None], [65,185,166],[255,135,61])*(.5+.5*light)
        return Image.fromarray(draw(p,mesh.faces,rgb,960,1200)).resize((480,600),Image.Resampling.LANCZOS)
    def row(name,images):
        result = Image.new('RGB',(480*len(images),600))
        for i,img in enumerate(images):
            result.paste(img,(480*i,0))
        result.save(folder/name)
    if before is not None:
        repaired = [view(0,'clay'),view(0)]
        old = trimesh.load(before/'portrait.ply',process=False)
        current = mesh, colors
        mesh, colors = old, old.visual.vertex_colors[:,:3].astype(float)
        panels = [view(0,'clay'),repaired[0],view(0),repaired[1]]
        result = Image.new('RGB',(960,820))
        for i,img in enumerate(panels):
            result.paste(img.crop((0,0,480,410)),(480*(i%2),410*(i//2)))
        result.save(folder/'repair.png')
        mesh, colors = current
    row('compare.png',[view(0,'clay'),view(0)])
    row('views.png',[view(i) for i in [-60,0,60,180]])
    row('coverage.png',[view(i,'coverage') for i in [-60,0,60,180]])


if __name__ == '__main__':
    preview(Path(sys.argv[1]))
