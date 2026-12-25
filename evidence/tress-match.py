"""Measure the six pictured Tress 418 illustration pages against all 20 illustrated
pages of RV-1353-256. Reads photographs and emits numbers only.
Run with OpenCV 4.12.0.88 and NumPy 2.0.2 in a scratch directory.
Place the six unaltered JPEGs listed in tress.csv (local sources.csv) in that
directory with their source names. Create tmp/pdfs. Source PDF for Leiden:
https://collectie.wereldmuseum.nl/api/collection/documents/obj_696509/obj_696509-1
Name the file arc_rv-1353-256.pdf. Example command follows.
Results: comparisons.csv (published as tress-comparisons.csv), matches.json.
A side is a photographic side, e.g., 12R is the right side of PDF page 12.
A count of zero also includes pairs with fewer than six candidates.
Minor differences are possible between PDF renderers or OpenCV versions.
Re-render the museum PDF using pdftoppm -f 2 -l 12 -scale-to 1500 -jpeg
-jpegopt quality=95 arc_rv-1353-256.pdf tmp/pdfs/rv if needed.
"""
import csv,json,cv2 as cv,numpy as np
from pathlib import Path
cv.setNumThreads(1)
pages=[('1r','image_1404.jpg','L',(194,184,656,837)),('2v','0418-42.12b.jpg','R',(695,132,1255,856)),('3r','0418-42.12b.jpg','L',(45,119,660,853)),('5v','0418-42.12c.jpg','R',(712,145,1220,829)),('6r','0418-42.12c.jpg','L',(117,148,669,829)),('10v','image_1405.jpg','R',(642,277,1068,845))]
sift=cv.SIFT_create(contrastThreshold=0.026)
def detect(name,rect=None,side=None):
 im=cv.imread(name,0)
 h,w=im.shape
 x,y,X,Y=rect or ((18,int(.18*h),w//2-20,int(.92*h)) if side=='L' else (w//2+22,int(.18*h),w-16,int(.92*h)))
 mask=np.zeros((h,w),np.uint8)
 mask[y:Y,x:X]=255
 key,desc=sift.detectAndCompute(im,mask)
 desc=desc/(desc.sum(axis=1,keepdims=True)+1e-10)
 return np.array([k.pt for k in key]),np.sqrt(desc)
def match(a,b):
 x,fa=a;y,fb=b
 pairs=cv.BFMatcher(cv.NORM_L2).knnMatch(fa,fb,k=2)
 keep=[(u.queryIdx,u.trainIdx) for u,v in pairs if u.distance < .73*v.distance]
 keep=sorted(set(keep))
 if len(keep)<6:return 0,None,0
 xx=x[[i for i,j in keep]]
 yy=y[[j for i,j in keep]]
 # A single forward projective mapping. Distinct rounded source AND target locations.
 H,_=cv.findHomography(xx,yy,cv.RANSAC,4.0,maxIters=4000,confidence=.999)
 if H is None:return 0,None,0
 err=np.linalg.norm(cv.perspectiveTransform(xx[:,None,:],H)[:,0,:]-yy,axis=1)
 u=set();v=set();ee=[]
 for j in np.argsort(err):
  ia=tuple(np.rint(xx[j]));ib=tuple(np.rint(yy[j]))
  if err[j]<=4.0 and ia not in u and ib not in v:
   u.add(ia);v.add(ib);ee.append(err[j])
 return len(u),H.tolist(),round(float(np.median(ee)),2) if ee else 0
if __name__=='__main__':
 vals={}
 for i in range(2,13):
  for s in ('R','L'):
   if (i,s) in [(2,'R'),(12,'L')]:continue
   vals[f'{i:02}{s}']=detect('tmp/pdfs/rv-%02d.jpg'%i,side=s)
 output=[];detail=[]
 for leaf,f,side,rect in pages:
  feats=detect(f,rect); results={}
  for key,data in vals.items():
   n,H,e=match(feats,data)
   results[key]=(n,H,e)
   output.append([leaf,f,side,key,n,e if n else ''])
  keys=sorted(results,key=lambda k:-results[k][0])
  k=keys[0];n,H,e=results[k]
  print(leaf,k,n,keys[1],results[keys[1]][0],e,flush=True)
  detail.append(dict(leaf=leaf,photo=f,rv=k,n=n,H=H,second=results[keys[1]][0],median_px=e))
 with open('comparisons.csv','w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(['Tress reference','Tress file','Tress image side','Leiden PDF page and side','distinct inliers','median error (Leiden px)']);w.writerows(output)
 Path('matches.json').write_text(json.dumps(detail,indent=1)+'\n')
