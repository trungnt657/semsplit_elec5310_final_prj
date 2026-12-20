"""Real BrackishMOT splits, source clocks, image files and baseline PHY settings."""
from pathlib import Path
from functools import lru_cache
from zipfile import ZipFile
from io import BytesIO
import configparser
import csv
import hashlib
import json
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
OUT = ROOT/'results/brackish-video'
CACHE = OUT/'cache'
SPLIT_SHA256 = "acaaa70ac70200aabe37c087883e508d195bd3171028e80d2261abeb15a2a4ed"
ARCHIVE_SHA256 = "e717dc1438aab65eaccb59b135b58f50ca7af09043ef7effbf9fd2825410c3ff"
ARCHIVE = Path('/home/icclab/brackishmot.zip')
SITES = {'blue': ['blue_5','blue_10','blue_15','blue_20'], 'yellow': ['yellow_2','yellow_4']}
MAPS = {s:ROOT/'results/link-map'/f/'link_map.npz' for s,f in [('blue','blue-v2-scale0.2'),('yellow','yellow-y2-scale0.2')]}
MODES={'128-1k':(128,1024),'256-1k':(256,1024),'256-4k':(256,4096)}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save_json(name,obj):
    path=OUT/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def csv_out(name,rows):
    from p4_waveform import write_csv
    write_csv(OUT/name,rows)


@lru_cache(maxsize=1)
def _check_source(archive, size, modified_ns):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected BrackishMOT archive")


def verify_source():
    stat = ARCHIVE.stat()
    _check_source(ARCHIVE, stat.st_size, stat.st_mtime_ns)


def prep():
    verify_source()
    CACHE.mkdir(parents=True,exist_ok=True)
    sequences=[]
    seen={}
    duplicates=[]
    with ZipFile(ARCHIVE) as z:
        for member in sorted(n for n in z.namelist() if n.startswith('BrackishMOT/') and n.endswith('/seqinfo.ini')):
            _,split,seq,_=member.split('/')
            role=split if split=='test' else 'training'
            cp=configparser.ConfigParser()
            cp.read_string(z.read(member).decode())
            conf=cp['Sequence']
            declared=int(conf['seqLength'])
            assert int(conf['frameRate'])==15
            base=member.rsplit('/',1)[0]
            ids=sorted(int(Path(n).stem) for n in z.namelist() if n.startswith(base+'/img1/') and n.endswith('.jpg'))
            length=len(ids)
            assert ids==list(range(1,length+1))
            data=np.empty((length,256,256,3),np.uint8)
            for i in range(length):
                encoded=z.read(f'{base}/img1/{i+1:06}.jpg')
                key=hashlib.sha256(encoded).hexdigest()
                if key in seen and seen[key][0]!=seq:
                    duplicates.append([*seen[key],seq,i+1])
                seen[key]=(seq,i+1)
                im=Image.open(BytesIO(encoded)).convert('RGB')
                assert im.size==(int(conf['imWidth']),int(conf['imHeight']))==(1920,1080)
                data[i]=im.crop((420,0,1500,1080)).resize((256,256),Image.Resampling.BOX)
            np.save(CACHE/f'{seq}.npy',data)
            gt=z.read(f'{base}/gt/gt.txt')
            (CACHE/f'{seq}.txt').write_bytes(gt)
            sequences.append(dict(seq=seq,role=role,length=length,declared_length=declared,native_fps=15,member=base))
    # Keep sequences sharing exact source JPEGs together, give the official test set priority.
    parent={s['seq']:s['seq'] for s in sequences}
    def root(k):
        while parent[k]!=k:
            k=parent[k]
        return k
    for a,_,b,_ in duplicates:
        parent[root(a)]=root(b)
    test_groups={root(s['seq']) for s in sequences if s['role']=='test'}
    dev=sorted({root(s['seq']) for s in sequences if root(s['seq']) not in test_groups},
               key=lambda k:hashlib.sha256(k.encode()).hexdigest())
    for s in sequences:
        if s['role']!='test':
            g=root(s['seq'])
            s['role']='excluded' if g in test_groups else 'validation' if g in dev[:12] else 'training'
    assert len(sequences)==98
    save_json('splits.json',dict(archive=str(ARCHIVE),archive_sha256=digest(ARCHIVE),sequences=sequences,
                                 exact_cross_sequence_jpeg_matches=duplicates,view='fixed center 1080-square, BOX to 256, area to 128'))
    print('Prepared',len(sequences),'real sequences',flush=True)


def seqs(role):
    raw = (OUT / 'splits.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLIT_SHA256:
        raise ValueError('BrackishMOT split differs from the verified train/validation/test assignment')
    return [s for s in json.loads(raw)['sequences'] if s['role'] == role]


def side128(x):
    return ((x.astype(np.uint16).reshape(-1,128,2,128,2,3).sum((2,4))+2)//4).astype(np.uint8)


def bounds_image(x,fmt,cap):
    image=Image.fromarray(x)
    size=image.width
    sides=[size] + [s for s in (192,160,128,112,96,80,64,48,32,24,16,8,4,1) if s<size]
    for side in sides:
        thumb=image if side==size else image.resize((side,side),Image.Resampling.LANCZOS)
        lo,hi,best=0,100,None
        while lo<=hi:
            q=(lo+hi)//2
            buf=BytesIO()
            opts={'method':4} if fmt=='WEBP' else {'optimize':True,'subsampling':2,'progressive':False}
            thumb.save(buf,format=fmt,quality=q,**opts)
            if buf.tell()<=cap:
                best=(buf.getvalue(),q,side)
                lo=q+1
            else:
                hi=q-1
        if best:
            return best
    return None


def restore_image(blob,size):
    with Image.open(BytesIO(blob)) as f:
        return np.asarray(f.convert('RGB').resize((size,size),Image.Resampling.LANCZOS)).copy()


if __name__=='__main__':
    prep()


def frame_times(seq,site,mode,policy):
    link=np.load(MAPS[site])
    slot=float(link['fragment_s'])
    unit_slots=MODES[mode][1]//128
    stride=1 if policy=='latest-one' else unit_slots
    # Only start new captures during the recorded clip. Drain last codeword for CRC and delay.
    for start_slot in range(0,int(np.ceil((seq['length']/15)/slot)),stride):
        start=start_slot*slot
        frame=int(np.floor(start*15+1e-9))
        if frame<seq['length']:
            yield start_slot,frame


def channel_case(seq,site):
    index=int(seq['seq'].split('-')[-1])
    i=next(n for n,s in enumerate(seqs('test')) if s['seq']==seq['seq'])
    return SITES[site][i%len(SITES[site])],2026+i%3,i%2


def h264_image(x,cap):
    import subprocess
    image=Image.fromarray(x)
    for side in [image.width]+[s for s in (128,96,64,32,16) if s<image.width]:
        thumb=image.resize((side,side),Image.Resampling.LANCZOS)
        for crf in (18,26,34,42,51):
            cmd=['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{side}x{side}','-i','pipe:0','-frames:v','1',
                 '-c:v','libx264','-threads','1','-pix_fmt','yuv420p','-preset','veryfast','-crf',str(crf),
                 '-x264-params','keyint=1:repeat-headers=1','-bsf:v','filter_units=remove_types=6','-f','h264','pipe:1']
            blob=subprocess.run(cmd,input=thumb.tobytes(),stdout=subprocess.PIPE,check=True).stdout
            if len(blob)<=cap: return blob,crf,side
    return None


def restore_h264(blob,size):
    import subprocess
    cmd=['ffmpeg','-v','error','-threads','1','-f','h264','-i','pipe:0','-frames:v','1','-vf',f'scale={size}:{size}:flags=lanczos',
         '-threads','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    raw=subprocess.run(cmd,input=blob,stdout=subprocess.PIPE,check=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(size,size,3)


def encoded_source(seq,frame,mode,fmt):
    size,cap=MODES[mode]
    source=np.load(CACHE/f"{seq['seq']}.npy",mmap_mode='r')[frame]
    x=side128(source[None])[0] if size==128 else source
    fn=CACHE/f"{seq['seq']}-{frame}-{mode}-{fmt}.npz"
    if fn.exists():
        with np.load(fn) as z:return z['blob'].tobytes(),int(z['q']),int(z['side']),z['decoded']
    blob,q,side=h264_image(x,cap) if fmt=='H264-I' else bounds_image(x,fmt,cap)
    decoded=restore_h264(blob,size) if fmt=='H264-I' else restore_image(blob,size)
    # Atomic replacement allows identical cross-channel captures to be encoded concurrently.
    import os
    tmp=fn.with_suffix(f'.{os.getpid()}.npz')
    np.savez(tmp,blob=np.frombuffer(blob,np.uint8),q=q,side=side,decoded=decoded)
    tmp.replace(fn)
    return blob,q,side,decoded
