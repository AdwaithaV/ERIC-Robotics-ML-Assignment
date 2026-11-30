import cv2
import numpy as np
HEIGHTS={'cone':0.7,'barrier':1.0,'stop sign':0.75}
def distance(name,height_px,fy):
    return fy*HEIGHTS[name]/height_px if name in HEIGHTS and height_px>0 else None
def stereo_depth(fx,baseline,disparity):
    return fx*baseline/disparity if disparity>0 else float('inf')
def birdseye(frame,source):
    h,w=frame.shape[:2]; target=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    return cv2.warpPerspective(frame,cv2.getPerspectiveTransform(np.float32(source),target),(w,h))
def track(prev,cur,points):
    if points is None or len(points)==0: return None,None
    nxt,status,_=cv2.calcOpticalFlowPyrLK(prev,cur,points,None)
    if nxt is None: return None,None
    good=status.ravel()==1
    return points[good],nxt[good]
