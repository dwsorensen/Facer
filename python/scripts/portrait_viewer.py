"""Build a self-contained offline WebGL viewer for a painted Facer portrait."""
from pathlib import Path
import base64
import sys
import numpy as np
import trimesh


def encode(array):
    return base64.b64encode(array.tobytes()).decode('ascii')


def build(folder):
    mesh = trimesh.load(folder/'portrait.ply', process=False)
    seen = np.load(folder/'coverage.npz')['seen']
    xyz = (mesh.vertices - [-.055,-.069,.395])*[-1,1,-1]
    normals = mesh.vertex_normals*[-1,1,-1]
    rgba = np.column_stack((mesh.visual.vertex_colors[:,:3],seen*255))
    html = TEMPLATE.replace('POSITIONS',encode(xyz.astype('<f4')))
    html = html.replace('NORMALS',encode(normals.astype('<f4')))
    html = html.replace('COLORS',encode(rgba.astype('u1')))
    html = html.replace('INDICES',encode(mesh.faces.astype('<u4')))
    (folder/'viewer.html').write_text(html)


TEMPLATE = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Facer · Portrait</title>
<style>
body{margin:0;background:#151619;color:#f3f4f6;font:14px system-ui;text-align:center}
canvas{display:block;width:100vw;height:calc(100dvh - 112px);touch-action:none;cursor:grab}
canvas:active{cursor:grabbing}
button{background:#303237;color:inherit;border:0;padding:9px 14px;border-radius:18px;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#d9eee8;color:#112921}
p{color:#b9bec6;margin:12px}
</style>
<canvas></canvas>
<button aria-pressed="true">Color</button> <button>Sculpt</button> <button>Coverage</button> <button>Reset</button>
<p></p>
<script>
const canvas=document.querySelector('canvas'), g=canvas.getContext('webgl2'),
note=document.querySelector('p'),buttons=document.querySelectorAll('button');
if(!g){note.textContent='Enable WebGL 2 to view this model.';throw Error('WebGL 2 required')}
const program=g.createProgram();
function shader(type,src){
 const s=g.createShader(type);g.shaderSource(s,src);g.compileShader(s);
 if(!g.getShaderParameter(s,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(s));
 g.attachShader(program,s);
}
shader(g.VERTEX_SHADER,`#version 300 es
layout(location=0) in vec3 pos;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 color;
uniform vec4 view;
uniform int mode;
out vec3 rgb;
vec3 turn(vec3 p){
 float c=cos(view.x),s=sin(view.x),a=cos(view.y),b=sin(view.y);
 float z=c*p.z-s*p.x;
 return vec3(c*p.x+s*p.z,a*p.y-b*z,b*p.y+a*z);
}
void main(){
 vec3 p=turn(pos);
 gl_Position=vec4(p.xy*view.zw,-p.z,1.);
 float l=max(0.,dot(turn(normal),vec3(-.32,.44,.84)));
 rgb=color.rgb*(.86+.16*l);
 if(mode==1)rgb=vec3(.25+.63*l);
 if(mode==2)rgb=mix(vec3(1.,.53,.24),vec3(.25,.73,.65),color.a)*(.5+.5*l);
}`);
shader(g.FRAGMENT_SHADER,`#version 300 es
precision highp float;
in vec3 rgb;
out vec4 pixel;
void main(){pixel=vec4(rgb,1.);}`);
g.linkProgram(program);
if(!g.getProgramParameter(program,g.LINK_STATUS))throw Error(g.getProgramInfoLog(program));
g.useProgram(program);g.enable(g.DEPTH_TEST);g.clearColor(.082,.086,.098,1);
function upload(data,idx){
 const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));
 const target=idx===3?g.ELEMENT_ARRAY_BUFFER:g.ARRAY_BUFFER;
 g.bindBuffer(target,g.createBuffer());g.bufferData(target,bytes,g.STATIC_DRAW);
 if(idx===3)return bytes.length/4;
 g.enableVertexAttribArray(idx);
 g.vertexAttribPointer(idx,idx===2?4:3,idx===2?g.UNSIGNED_BYTE:g.FLOAT,true,0,0);
}
upload('POSITIONS',0);upload('NORMALS',1);upload('COLORS',2);
const count=upload('INDICES',3);
let yaw=0,pitch=0,zoom=1,mode=0,last=null;
function draw(){
 const w=canvas.width,h=canvas.height,k=zoom*Math.min(w/.155,h/.205);
 g.viewport(0,0,w,h);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);
 g.uniform4f(g.getUniformLocation(program,'view'),yaw,pitch,k/w,k/h);
 g.uniform1i(g.getUniformLocation(program,'mode'),mode);
 g.drawElements(g.TRIANGLES,count,g.UNSIGNED_INT,0);
}
buttons.forEach((btn,i)=>btn.onclick=()=>{
 if(i===3){yaw=pitch=0;zoom=1}else mode=i;
 buttons.forEach((b,j)=>b.setAttribute('aria-pressed',j===mode));
 note.textContent=mode===2?'Teal · photographed     /     Orange · inferred':'Drag to rotate  ·  Scroll to zoom';
 draw();
});
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);last=e};
canvas.onlostpointercapture=()=>last=null;
canvas.onpointermove=e=>{if(last){yaw+=(e.clientX-last.clientX)*.009;pitch=Math.max(-1.57,Math.min(1.57,pitch+(e.clientY-last.clientY)*.009));last=e;draw()}};
canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(5,Math.max(.55,zoom*Math.exp(-.001*e.deltaY)));draw()};
window.onresize=()=>{canvas.width=canvas.clientWidth*devicePixelRatio;canvas.height=canvas.clientHeight*devicePixelRatio;draw()};
window.onresize();buttons[0].click();
</script>"""

if __name__ == '__main__':
    build(Path(sys.argv[1]))
