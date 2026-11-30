import argparse,torch
from torch.nn.utils import prune
from ultralytics import YOLO
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--data',required=True); a=p.parse_args()
    YOLO(a.weights).export(format='onnx',imgsz=640)
    if torch.cuda.is_available():
        YOLO(a.weights).export(format='engine',half=True,device=0)
        YOLO(a.weights).export(format='engine',int8=True,data=a.data,device=0)
    m=YOLO(a.weights)
    for layer in m.model.modules():
        if isinstance(layer,torch.nn.Conv2d):
            prune.l1_unstructured(layer,name='weight',amount=.2); prune.remove(layer,'weight')
    m.save('pruned.pt')
