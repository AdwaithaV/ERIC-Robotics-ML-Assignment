import argparse
from ultralytics import YOLO
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='dataset/data.yaml'); p.add_argument('--model',default='yolov8n.pt'); p.add_argument('--epochs',type=int,default=50); p.add_argument('--device',default='0'); a=p.parse_args()
    YOLO(a.model).train(data=a.data,epochs=a.epochs,imgsz=640,device=a.device,project='runs',name='detector',seed=42)
