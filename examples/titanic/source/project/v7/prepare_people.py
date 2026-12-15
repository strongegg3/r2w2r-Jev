"""Fit the CC0 MakeHuman body, eye, hair and brow assets to two period characters."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
P=Path(__file__).resolve().parent/'actors'
def obj(name):
    v=[];uv=[];f=[];ft=[];groups=defaultdict(list);g='mesh'
    for line in (P/(name+'.obj')).read_text(encoding='utf-8',errors='ignore').splitlines():
        tok=line.split()
        if not tok:continue
        if tok[0]=='v':v.append([float(n) for n in tok[1:4]])
        elif tok[0]=='vt':uv.append([float(n) for n in tok[1:3]])
        elif tok[0]=='g':g=tok[1]
        elif tok[0]=='f':
            pts=[tuple(map(int,s.split('/')[:2])) if '/' in s else (int(s),1) for s in tok[1:]]
            for k in range(1,len(pts)-1):
                poly=[pts[0],pts[k],pts[k+1]]
                groups[g].append(len(f));f.append([p[0]-1 for p in poly]);ft.append([p[1]-1 for p in poly])
    return np.array(v),np.array(uv),np.array(f),np.array(ft),groups
def fit_proxy(name,v):
    lines=(P/(name+'.mhclo')).read_text(encoding='utf-8',errors='replace').splitlines();scale=np.ones(3);stage=False;data=[]
    for l in lines:
        tok=l.split()
        if not tok:continue
        if tok[0] in ('x_scale','y_scale','z_scale'):
            k='xyz'.index(tok[0][0]);a,b=map(int,tok[1:3]);scale[k]=abs(v[a,k]-v[b,k])/float(tok[3])
        if tok[0]=='verts':stage=True;continue
        if stage and tok[0]=='delete_verts':break
        if stage and tok[0].isdigit():
            if len(tok)==1:data.append(v[int(tok[0])])
            elif len(tok)==9:data.append(np.array(tok[3:6],float)@v[list(map(int,tok[:3]))]+np.array(tok[6:],float)*scale)
    return np.array(data)
def build(who):
    vi,uv,fs,fuv,groups=obj('base')
    m=np.loadtxt(P/(who+'.target'));v=vi.copy();v[m[:,0].astype(int)]+=m[:,1:]
    bodyfaces=fs[groups['body']]; ids=np.unique(bodyfaces)
    scale=(1.69 if who=='Rose' else 1.79)/np.ptp(v[ids,1]);floor=v[ids,1].min()
    def co(a):return np.c_[a[:,0],-a[:,2],a[:,1]-floor]*scale
    world=co(v);joints={k[6:]:world[np.unique(fs[i])].mean(0) for k,i in groups.items() if k.startswith('joint-')}
    result={}
    def piece(key,coords,tri,uvs,uvtri):
        idx,remap=np.unique(tri.ravel(),return_inverse=True)
        result[key+'_v']=coords[idx].astype('f4');result[key+'_f']=remap.reshape(-1,3).astype('i4')
        result[key+'_uv']=uvs[uvtri].astype('f4')
    cent=world[bodyfaces].mean(1)
    h=cent[:,2]-joints['neck'][2]
    rad=np.clip(.056+1.4*(h-.016),.056,.16)
    head=(h>-.056)&(abs(cent[:,0])<rad)
    piece('face',world,bodyfaces[head],uv,fuv[groups['body']][head])
    face_ids=np.unique(bodyfaces[head]);sm=np.loadtxt(P/'smile.target')
    delta=np.zeros_like(world);delta[sm[:,0].astype(int)]=sm[:,1:][:,[0,2,1]]*[scale,-scale,scale]
    result['face_smile']=delta[face_ids].astype('f4')
    weights=json.loads((P/'default_weights.mhw').read_text())['weights'];blink=np.zeros_like(world)
    for side in ('l','r'):
        center=joints[side+'-eye']
        for bone,ang in [('orbicularis03.',.59),('orbicularis04.',-.21)]:
            arr=np.array(weights[bone+side.upper()]);inds=arr[:,0].astype(int);rel=world[inds]-center
            theta=ang*arr[:,1]**.75;c,s=np.cos(theta),np.sin(theta)
            blink[inds,1]+=rel[:,1]*(c-1)-rel[:,2]*s
            blink[inds,2]+=rel[:,1]*s+rel[:,2]*(c-1)
    result['face_blink']=blink[face_ids].astype('f4')
    chest=(h<=.018)&(h>-.13)&(abs(cent[:,0])<np.clip(.064+(.04+h)*.29,.025,.075))&~head
    piece('neckline',world,bodyfaces[chest],uv,fuv[groups['body']][chest])
    suit='female_elegantsuit01' if who=='Rose' else 'male_elegantsuit01'
    vv,uvp,fp,fup,_=obj(suit);cl=co(fit_proxy(suit,v))
    piece('suit',cl,fp,uvp,fup)
    total=np.zeros((len(world),4))
    for iside,letter in enumerate(('R','L')):
        for name,sl,fac in [('upperarm01',0,1.),('upperarm02',0,1.),('shoulder01',0,.75),('clavicle',0,.15),('lowerarm01',1,1.),('lowerarm02',1,1.),('wrist',1,1.)]:
            table=np.array(weights[name+'.'+letter]);total[table[:,0].astype(int),2*iside+sl]+=fac*table[:,1]
    # MakeHuman leaves proxy helpers at mixed total weights (commonly 0.5).
    # Normalize against all native bone influences before projecting them onto garments.
    sums=np.zeros(len(world))
    for table in weights.values():
        arr=np.asarray(table);sums[arr[:,0].astype(int)]+=arr[:,1]
    total/=np.maximum(sums[:,None],1e-8)
    proxy=[]
    parse=False
    for ln in (P/(suit+'.mhclo')).read_text(encoding='utf-8',errors='replace').splitlines():
        tok=ln.split()
        if tok and tok[0]=='verts':parse=True;continue
        if tok and tok[0]=='delete_verts':break
        if not(parse and tok and tok[0].isdigit()):continue
        if len(tok)==9:proxy.append(np.array(tok[3:6],float)@total[list(map(int,tok[:3]))])
        elif len(tok)==1:proxy.append(total[int(tok[0])])
    w=np.clip(np.array(proxy)[np.unique(fp)],0,1)
    result['suit_weights']=(w/np.maximum(1.,w.sum(1,keepdims=True))).astype('f4')
    w=total[np.unique(bodyfaces[chest])]
    result['neckline_weights']=(w/np.maximum(1.,w.sum(1,keepdims=True))).astype('f4')
    for side in ('l','r'):
        wrist=joints[side+'-hand'];direct=joints[side+'-finger-3-3']-wrist
        direct/=np.linalg.norm(direct)
        hand=((cent-wrist)@direct>-.037)&(np.linalg.norm(cent-wrist,axis=1)<.235)&(cent[:,0]*(1 if side=='l' else -1)>.16)
        piece(side+'hand',world,bodyfaces[hand],uv,fuv[groups['body']][hand])
    for key,name in [('eye','eye'),('brow','eyebrow001'),('lash','eyelashes01'),('hair','ponytail01' if who=='Rose' else 'short02')]:
        vv,uvp,fp,fup,_=obj(name);fitted=fit_proxy(name,v)
        assert len(vv)==len(fitted),(name,len(vv),len(fitted))
        fitted=co(fitted)
        if name=='short02':
            # Keep a period side part and sweep the curtain off the visible eye.
            dz=np.clip((joints['r-eye'][2]+.074-fitted[:,2])/.072,0,1)
            front=np.clip((-.044-fitted[:,1])/.068,0,1)
            visible=np.clip((.064-fitted[:,0])/.058,0,1)
            w=dz*front*visible
            fitted[:,2]+=.020*w
            fitted[:,0]+=.010*w
            fitted[:,1]+=.010*w
        if name=='ponytail01':
            # Roll the hanging tail into an Edwardian loose chignon, leaving the hairline intact.
            neck=joints['neck'];cut=neck[2]+.10
            behind=np.maximum(0.,fitted[:,1]-(neck[1]+.01))
            w=np.clip(behind/.035,0,1)*np.clip((cut+.025-fitted[:,2])/.045,0,1)
            d=np.maximum(0,cut-fitted[:,2]);curl=1-np.exp(-d/.064)
            fitted[:,2]+=w*(d+.032*curl*np.sin(d*18))
            fitted[:,1]+=w*.008*curl
            fitted[:,1]-=.036*w*curl
        piece(key,fitted,fp,uvp,fup)
    np.savez_compressed(P/(who+'.npz'),**result)
    (P/(who+'-joints.json')).write_text(json.dumps({k:list(pt) for k,pt in joints.items()}))
    print(who,{k:len(v) for k,v in result.items() if k.endswith('_v')},'neck',joints['neck'])
if __name__=='__main__':
    for who in ('Rose','Jack'):build(who)
