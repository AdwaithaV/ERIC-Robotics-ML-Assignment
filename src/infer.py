import argparse,cv2,numpy as np
from ultralytics import YOLO
from geometry import distance,birdseye,track
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--source',required=True); p.add_argument('--fy',type=float,required=True,help='Calibrated focal length in pixels at source resolution'); p.add_argument('--output',default='annotated.mp4'); p.add_argument('--device',default='cpu'); p.add_argument('--bev',action='store_true'); a=p.parse_args()
    model=YOLO(a.weights); cap=cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source); writer=None; prev=None; points=None
    while True:
        ok,frame=cap.read()
        if not ok: break
        h,w=frame.shape[:2]; gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); centers=[]
        if prev is not None:
            old,new=track(prev,gray,points)
            if old is not None:
                for x,y in zip(old,new): cv2.arrowedLine(frame,tuple(x.ravel().astype(int)),tuple(y.ravel().astype(int)),(255,0,0),2)
        for b in model.predict(frame,device=a.device,verbose=False)[0].boxes:
            x1,y1,x2,y2=map(int,b.xyxy[0].tolist()); name=model.names[int(b.cls.item())]; d=distance(name,y2-y1,a.fy); label=f'{name}, {d:.2f}m' if d is not None else name
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2); cv2.putText(frame,label,(x1,max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
            if name=='cone': centers.append([(x1+x2)/2,(y1+y2)/2])
        points=np.float32(centers).reshape(-1,1,2) if centers else None; prev=gray
        if a.bev: frame=np.hstack([frame,birdseye(frame,[(.4*w,.6*h),(.6*w,.6*h),(.95*w,.95*h),(.05*w,.95*h)])])
        if writer is None: writer=cv2.VideoWriter(a.output,cv2.VideoWriter_fourcc(*'mp4v'),cap.get(cv2.CAP_PROP_FPS) or 30,(frame.shape[1],h))
        writer.write(frame)
    cap.release()
    if writer is None: raise SystemExit('No readable frames')
    writer.release()
