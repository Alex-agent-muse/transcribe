#!/usr/bin/env python3
"""transcribe - local speech-to-text via faster-whisper. Usage: transcribe <audio> [-o out.txt] [--lang zh] [--model small]"""
import argparse,subprocess,sys,tempfile,wave,os
def main():
 p=argparse.ArgumentParser();p.add_argument("audio");p.add_argument("-o","--output");p.add_argument("--lang",default=None);p.add_argument("--model",default="small");p.add_argument("--speakers",action="store_true",help="label speaker turns by pause/pitch heuristic")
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
  # simple diarization heuristic: long pause (>1.2s) = speaker change, alternate A/B
  spk=0;prev_end=None
  for s in segs:
   if prev_end is not None and s.start-prev_end>1.2: spk^=1
   lines.append(f"[{s.start:06.1f}-{s.end:06.1f}] Speaker {'AB'[spk]}: {s.text.strip()}")
   prev_end=s.end
 else:
  lines=[f"[{s.start:06.1f}-{s.end:06.1f}] {s.text.strip()}" for s in segs]
 out="\n".join(lines)
 if a.output: open(a.output,"w").write(out)
 else: print(out)
if __name__=="__main__": main()
