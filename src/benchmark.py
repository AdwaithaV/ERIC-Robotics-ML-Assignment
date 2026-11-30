import argparse,time,json,torch,cv2
from ultralytics import YOLO
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--weights',nargs='+',required=True); p.add_argument('--image',required=True); p.add_argument('--data'); a=p.parse_args(); im=cv2.imread(a.image); results=[]
    if im is None: raise SystemExit('Invalid image')
    for weights in a.weights:
        for device in ['cpu']+(['0'] if torch.cuda.is_available() else []):
            try:
                m=YOLO(weights)
                for _ in range(5): m.predict(im,device=device,verbose=False)
                if device=='0': torch.cuda.synchronize()
                start=time.perf_counter()
                for _ in range(50): m.predict(im,device=device,verbose=False)
                if device=='0': torch.cuda.synchronize()
                row={'weights':weights,'device':device,'fps':50/(time.perf_counter()-start)}
                if a.data: row['map50_95']=float(m.val(data=a.data,device=device).box.map)
                results.append(row)
            except Exception as e: results.append({'weights':weights,'device':device,'error':str(e)})
    print(json.dumps(results,indent=2)); open('benchmark_results.json','w').write(json.dumps(results,indent=2))
