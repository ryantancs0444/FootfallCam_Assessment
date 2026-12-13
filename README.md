# FootfallCam technical assessment: staff name-tag detection

| file | what it is | instruction |
|---|---|---|
| `results/staff_frames_xy.csv` | Tasks 1 and 2: every frame with staff present and the staff (x, y), one row per staff member per frame (138 rows, 137 frames) | 1, 2 |
| `results/frame_summary_all_frames.csv` | all 1341 frames: staff present 0/1, count, track IDs, x, y | 1, 2 |
| `results/staff_segments.csv` | the 15 continuous staff segments (start/end frame and time) | 1 |
| `results/annotated_sample.mp4` | sample video with staff boxes (green), tag boxes (yellow) and a staff counter | 3 |
| `results/timeline.png`, `results/trajectory.png` | staff presence over time; staff paths | 3 |
| `Code/` | full source code: detection pipeline, training scripts, tests, docs and the trained weights | 5 |
| `extended/Technical_Assessment_Results_full.docx` | the long write-up (8 pages) for background reading | - |

## Run on another video (instruction 6)

Windows, Python 3.11 and an NVIDIA GPU with CUDA 12.8 drivers (tested on an RTX 5060). In PowerShell, in the `Code` folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\detect_staff.py --video "D:\path\test.mp4" --profile gpu
```

Results go to `outputs\<video name>_gpu\` (staff frames and (x, y) as CSV, segments, annotated video, timeline, path plot). It runs at about 24 ms per frame, faster than real time.
