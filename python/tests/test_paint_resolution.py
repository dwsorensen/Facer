"""Depth checks stay on the depth grid while photo sampling uses the color grid."""
import numpy as np
import pytest
from scripts.paint_scan import accumulate


@pytest.mark.parametrize("width,height", [(640,480),(1920,1080),(3840,2160)])
def test_resolutions(width, height):
    dw,dh = 640,height*640//width
    depth = np.ones((dh,dw))
    points = np.array([[.00025,0,1.],[0,0,2.]])
    normals = np.array([[0.,0,-1],[0.,0,-1]])
    intr = np.array([400.,400.,dw/2-.5,dh/2-.5,dw/2,dh/2])
    rgb = np.zeros((height,width,3),np.uint8)
    rgb[:,width//2:,:] = 200
    sums = np.zeros((2,4))
    accumulate(points,normals,np.eye(4),intr,np.zeros(2),depth,rgb,sums,1.,np.zeros(2))
    assert sums[0,0]/sums[0,3] == pytest.approx(min(200,100+20*width/dw))
    assert sums[1,3] == 0
