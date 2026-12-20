"""Local monochrome rendering. Coordinates follow EXIF orientation."""
import argparse, json
from pathlib import Path
import numpy as np
import cv2 as cv
from PIL import Image, ImageOps, ImageCms, ImageDraw

cv.setNumThreads(4)
def sat(a):return np.clip(a,0,1)
def sm(a,b,t):
 v=sat((t-a)/(b-a));return v*v*(3-2*v)
def mix(a,b,f):return a+(b-a)*f
def blur(ar,s,t=None):
 if t is None:t=s
 if max(s,t)>6 and min(s,t)>4:
  scale=max(1,min(s,t)/3.5)
  return cv.resize(blur(cv.resize(ar,(round(ar.shape[1]/scale),round(ar.shape[0]/scale)),interpolation=cv.INTER_AREA),s/scale,t/scale),(ar.shape[1],ar.shape[0]),interpolation=cv.INTER_CUBIC)
 return cv.GaussianBlur(ar,(0,0),sigmaX=s,sigmaY=t)
def box(a,r):return cv.blur(a,(2*r+1,2*r+1))
def refine(a,m,rad,eps):
 u=box(a,rad); v=box(m,rad)
 k=(box(a*m,rad)-u*v)/(np.maximum(box(a*a,rad)-u*u,0)+eps)
 return sat(box(k,rad)*a+box(v-u*k,rad))
def G(xc,yc,rx,ry):return np.exp(-.5*(((X-xc)/rx)**2+((Y-yc)/ry)**2))
def cloud(vx,vy,hor,power=1,light=145,center=.5,width=.46,base=7):
 # perspective streaks with multiple angular scales
 u=(X-vx)*(w/h);v=np.maximum(.005,vy-Y)
 angle=np.arctan2(u,v); dist=np.hypot(u,v)
 noise=np.zeros_like(L)
 for freq,amp in [(9,1.),(24,.62),(70,.35),(190,.19),(560,.105),(1240,.05)]:
  tx=rng.normal(size=(6,freq*4+4)).astype('f')
  noise+=amp*cv.remap(tx,(angle+2)*freq,dist*2,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT)
 fade=sat(Y/hor)
 p=np.exp(-.5*((X-center)/width)**2)
 glow=light*p*fade**1.48
 sh=power*sm(0,.33,dist)*sm(.995,.48,fade)*(.4+.6*p)
 return np.maximum(3,base+glow+sh*(np.maximum(-7,noise*12+8)+2.6*np.maximum(0,noise)**2))
 
def develop():
    fine = L - blur(L, 1.8*S)
    mid = L - fine - blur(L, 11*S)
    lo, hi = np.percentile(L, [1, 99.6])
    value = sat((L-lo)/max(hi-lo, 10))
    light = 8 + 231*value**cfg.get("gamma", 1.45) + .68*fine + .36*mid
    gain = np.full_like(L, 1.35)
    for x, y, rx, ry, amount in cfg.get("spots", []):
        light += amount*G(x,y,rx,ry)
    for key in ("sky", "water"):
        if key not in cfg:
            continue
        mask = Image.open(plan.parent/cfg[key]).convert("L")
        if mask.size != (w,h):
            raise ValueError(f"{key} mask requires {w} x {h}")
        alpha = np.asarray(mask, dtype="f")/255
        if key == "sky":
            alpha = sm(.055,.85,refine(L,alpha,max(1,round(2*S)),12))
            layer = cloud(*cfg["cloud"])
        else:
            horizon = cfg["waterline"]
            layer = blur(light, 10*S, 2*S)*(1-.83*sm(horizon,1,Y))
        light = mix(light,layer,alpha)
        gain = mix(gain,.12,alpha)
    light *= 1 - cfg.get("vignette",.82)*((X-.5)**2+(Y-.48)**2)
    return light, gain

icc=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

def render(path, cfg_item, folder):
    global cfg, w,h,X,Y,S,L,rng
    cfg = cfg_item
    src = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    W,H = src.size
    scale = min(1,2310/max(W,H))
    w,h = round(W*scale),round(H*scale)
    X = (np.arange(w,dtype="f")[None,:]+.5)/w
    Y = (np.arange(h,dtype="f")[:,None]+.5)/h
    S = max(w,h)/1000
    rng = np.random.default_rng(cfg.get("seed",207))
    small = src.resize((w,h),Image.Resampling.LANCZOS)
    L = np.asarray(small.convert("L"),dtype="f")
    if args.proof:
        small.save(folder/(path.name+".guide.png"))
    light,gain = develop()
    if args.proof:
        im = Image.fromarray(np.clip(light,0,255).astype("uint8"))
    else:
        orig=np.array(src.convert('L'));del src
        # local slope recovers fine architecture in original-resolution pixels
        u=box(L,2);v=box(light,2);var=np.maximum(0,box(L*L,2)-u*u)
        k=(box(light*L,2)-u*v+gain*75)/(var+75)
        k=box(np.clip(k,-1.6,3.2),1)
        out=np.empty((H,W),'uint8')
        def up(a):return cv.remap(a,mx,my,cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
        for off in range(0,H,320):
         end=min(H,off+320);mx,my=np.meshgrid((np.arange(W,dtype='f')+.5)*(w/W)-.5,(np.arange(off,end,dtype='f')+.5)*(h/H)-.5)
         hi=orig[off:end].astype('f')
         z=up(light)+(hi-up(L))*up(k)
         z=np.where(z>226,226+29*np.tanh((z-226)/29),z)
         z=np.where(z<9,9*np.exp(np.minimum(0,(z-9)/9)),z)
         z+=rng.standard_normal(z.shape,dtype='f')*.71
         out[off:end]=np.clip(z+.5,0,255)

        im = Image.fromarray(out)
    bounds = cfg.get("crop",[0,0,1,1])
    result = im.crop(tuple(round(a*b) for a,b in zip(bounds,im.size*2)))
    outpath = folder/(path.name+".mono.jpg")
    result.convert("RGB").save(outpath,quality=96,subsampling=0,icc_profile=icc)
    with Image.open(outpath) as check:
        check.load()
        assert check.size == result.size
    return small,result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--proof",action="store_true")
    args = parser.parse_args()
    plan = args.plan
    jobs = json.loads(plan.read_text(encoding="utf-8-sig"))
    if not 1 <= len(jobs) <= 9:
        parser.error("Use 1 to 9 images per plan")
    args.folder.mkdir(parents=True,exist_ok=False)
    sheet = Image.new("RGB",(960,224*((len(jobs)+1)//2)), "#191919")
    for j,(filename,item) in enumerate(jobs.items()):
        path = plan.parent/filename
        if not path.name or (args.folder/(path.name+".mono.jpg")).exists():
            raise ValueError("Expected unique filenames")
        pair = render(path,item,args.folder)
        x,y = j%2*480,j//2*224
        for k,im in enumerate(pair):
            im.thumbnail((232,204))
            sheet.paste(im,(x+240*k+(240-im.width)//2,y+(224-im.height)//2))
        ImageDraw.Draw(sheet).text((x+3,y+2),str(j+1),fill="white")
        print(j+1,path.name)
    sheet.save(args.folder/"compare.jpg",quality=91)
