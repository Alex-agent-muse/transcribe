# transcribe
Local speech-to-text for Muse agents. Uses faster-whisper (small model, int8 CPU) + ffmpeg.
No cloud, no token cost. Model downloads once (~500MB), then offline.

Usage: `transcribe <audio.m4a|mp3|wav> [-o out.txt] [--lang zh] [--model small]`
Output: timestamped lines `[start-end] text`.

Limits: CPU only, ~0.4x realtime on small model; accuracy drops with noise/overlap; first run needs network for model.
Recommended: call recordings, voice notes, video subtitles.
MIT License.

`--speakers`: label turns Speaker A/B by pause heuristic (>1.2s gap = switch).
Heuristic only — good for 2-person calls, not a substitute for real diarization.
