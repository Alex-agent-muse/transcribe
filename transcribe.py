#!/usr/bin/env python3
"""transcribe - local speech-to-text via faster-whisper. Usage: transcribe <audio> [-o out.txt] [--lang zh] [--model small]"""
import argparse,subprocess,sys,tempfile,wave,os
def main():
 p=argparse.ArgumentParser();p.add_argument("audio");p.add_argument("-o","--output");p.add_argument("--lang",default=None);p.add_argument("--model",default="small");p.add_argument("--speakers",action="store_true",help="diarize speakers (MFCC cluster + pitch gender): 女1/男1")
 a=p.parse_args()
 with tempfile.NamedTemporaryFile(suffix=".wav",delete=False) as f: wav=f.name
 subprocess.run(["ffmpeg","-y","-v","error","-i",a.audio,"-ar","16000","-ac","1",wav],check=True)
 import numpy as np
 from faster_whisper import WhisperModel
 w=wave.open(wav);data=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(np.float32)/32768;os.unlink(wav)
 m=WhisperModel(a.model,device="cpu",compute_type="int8")
 segs,info=m.transcribe(data,language=a.lang,vad_filter=True)
 segs=list(segs)
 lines=[]
 if a.speakers:
  import numpy as np, librosa, torch
  from pyannote.audio import Model, Inference
  from sklearn.cluster import AgglomerativeClustering
  model=Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
  inf=Inference(model,window="whole")
  feats=[];pitches=[]
  for s in segs:
   seg=data[int(s.start*16000):int(s.end*16000)]
   if len(seg)<8000: seg=np.pad(seg,(0,8000-len(seg)))
   emb=inf({"waveform":torch.tensor(seg).unsqueeze(0),"sample_rate":16000})
   feats.append(np.array(emb).flatten())
   f0=librosa.yin(seg,fmin=60,fmax=400,sr=16000)
   pitches.append(float(np.median(f0[f0>0])) if (f0>0).any() else 0)
  feats=np.array(feats);feats=feats/np.linalg.norm(feats,axis=1,keepdims=True)
  labels=AgglomerativeClustering(n_clusters=None,distance_threshold=0.7,metric="cosine",linkage="average").fit_predict(feats) if len(segs)>1 else [0]
  from collections import defaultdict
  cp=defaultdict(list)
  for lab,pit in zip(labels,pitches): cp[lab].append(pit)
  names={};fc=mc=0
  for lab in sorted(cp,key=lambda l:min(i for i,x in enumerate(labels) if x==l)):
   med=float(np.median([x for x in cp[lab] if x>0] or [0]))
   if med>165: fc+=1;names[lab]=f"女{fc}"
   else: mc+=1;names[lab]=f"男{mc}"
  lines=[f"[{s.start:06.1f}-{s.end:06.1f}] {names[lab]}: {s.text.strip()}" for s,lab in zip(segs,labels)]
 else:
  lines=[f"[{s.start:06.1f}-{s.end:06.1f}] {s.text.strip()}" for s in segs]
 out="\n".join(lines)
 if a.output: open(a.output,"w").write(out)
 else: print(out)
if __name__=="__main__": main()
