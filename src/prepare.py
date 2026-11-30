"""Convert BDD100K detection JSON and optional YOLO-format supplementary data."""
import argparse,json,shutil
from pathlib import Path
import cv2
CLASSES=['cone','barrier','stop sign']
ALIASES={'cone':0,'traffic cone':0,'barrier':1,'traffic barrier':1,'stop sign':2}
def convert(root,labels,out,split):
    for entry in json.loads(labels.read_text()):
        src=root/entry['name']; im=cv2.imread(str(src))
        if im is None: continue
        h,w=im.shape[:2]; rows=[]
        for obj in entry.get('labels',[]):
            cat=obj.get('category','').lower(); attrs=obj.get('attributes',{})
            if cat=='traffic sign' and str(attrs.get('type','')).lower()=='stop': cat='stop sign'
            if cat not in ALIASES or 'box2d' not in obj: continue
            b=obj['box2d']; x1,x2=sorted([max(0,min(w,b[k])) for k in ('x1','x2')]); y1,y2=sorted([max(0,min(h,b[k])) for k in ('y1','y2')]);
            if x2>x1 and y2>y1: rows.append(f'{ALIASES[cat]} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}')
        if rows:
            name='bdd_'+src.stem; shutil.copy2(src,out/'images'/split/(name+src.suffix)); (out/'labels'/split/(name+'.txt')).write_text('\n'.join(rows))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--bdd',type=Path,required=True); p.add_argument('--extra',type=Path); p.add_argument('--out',type=Path,default=Path('dataset')); a=p.parse_args(); out=a.out.resolve()
    for s in ('train','val'):
        for d in ('images','labels'): (out/d/s).mkdir(parents=True,exist_ok=True)
        convert(a.bdd/'images'/'100k'/s,a.bdd/'labels'/f'bdd100k_labels_images_{s}.json',out,s)
        if a.extra:
            for src in (a.extra/'images'/s).glob('*'):
                lab=a.extra/'labels'/s/(src.stem+'.txt')
                if not lab.exists(): continue
                shutil.copy2(src,out/'images'/s/('extra_'+src.name)); shutil.copy2(lab,out/'labels'/s/('extra_'+lab.name))
        counts=[0]*3
        for lab in (out/'labels'/s).glob('*.txt'):
            for line in lab.read_text().splitlines():
                if line.strip(): counts[int(line.split()[0])]+=1
        print(s,counts)
        if not all(counts): raise SystemExit('Missing classes: manually annotate BDD images and/or supply supplementary YOLO labels for all classes.')
    (out/'data.yaml').write_text(f'path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames: [cone, barrier, stop sign]\n')
if __name__=='__main__': main()
