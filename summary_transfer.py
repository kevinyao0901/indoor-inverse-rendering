from fetch_transfer import scenes,Path,csv
import numpy as np,cv2
out=Path('transfer')
records=list(csv.reader(open(out/'frames.csv')))
keys=records[0]
a=np.array([x[3:] for x in records[1:]],float)
assert len(a)==18 and np.isfinite(a).all()
def panel(scene,i):
    j=scenes.index(scene)*3+i
    id=records[j+1][1]
    row=cv2.imread(f'transfer/{scene}/frame.{int(id):04}.row.png')
    header=np.full((44,1920,3),36,np.uint8)
    for k,t in enumerate([f'{scene} / {int(id):04}',f'Original  {a[j,1]:.2f} deg',f'Refined  {a[j,9]:.2f} deg','Ground truth','Error / original','Error / refined']):
        cv2.putText(header,t,(320*k+12,30),0,.74,(250,250,250),1,cv2.LINE_AA)
    return np.vstack([header,row])
with open(out/'scenes.csv','w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['scene',*keys[3:],'relative_drop_pct'])
    for i,s in enumerate(scenes+['mean']):
        m=(a[i*3:i*3+3] if i<6 else a).mean(0)
        wr.writerow([s,*m,100*(1-m[9]/m[1])])
        print(s,*np.round(m[[1,5,9]],3),round(100*(1-m[9]/m[1]),2))
        if i<6:cv2.imwrite(str(out/(s+'.jpg')),np.vstack([panel(s,j) for j in range(3)]))
print(a.mean(0))
cv2.imwrite('transfer/overview.jpg',cv2.resize(np.vstack([panel(s,1) for s in scenes]),(1440,1278),interpolation=cv2.INTER_AREA))
cv2.imwrite('transfer/exceptions.jpg',np.vstack([panel(scenes[0],0),panel(scenes[4],2)]))
