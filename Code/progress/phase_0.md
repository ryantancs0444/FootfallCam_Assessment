# Phase P0: setup and exemplars (9 Dec 2026)

**Status:** stopped at Gate 0. Two items wait on the user: the GitHub `origin` and SAM 3 access. Nothing pushed.

## Done

| Item | Result |
|---|---|
| `git init -b main`, `.gitignore`, `README.md` stub | done |
| `.venv` with `py -3.11` | Python 3.11.9 |
| PyTorch cu128 | torch 2.11.0+cu128, torchvision 0.26.0+cu128, from download.pytorch.org/whl/cu128 |
| CUDA check | `sm_120` is in `get_arch_list()` (`sm_75, sm_80, sm_86, sm_90, sm_100, sm_120`); CUDA 12.8; a 2×2 CUDA matmul ran on **NVIDIA GeForce RTX 5060** (driver 617.42). Nightly fallback not needed. No third-party builds. |
| Remaining packages | ultralytics 8.4.231, transformers 5.27.0, opencv-python 5.1.0.95, numpy 2.4.6, pandas 3.1.2, matplotlib 3.11.2, pyyaml 6.0.4, tqdm 4.70.1, pymupdf 2.2, pytest 9.2.0 |
| `requirements.txt` | pinned direct dependencies for the GPU profile, with the cu128 index line |
| `scripts/extract_exemplars.py` | 3 embedded PDF images extracted in PDF order. Sizes match the spec, with no warnings. |
| `scripts/video_info.py` | header 1341 frames, decoded 1341, 25.0 fps, 960×720, H.264, 53.64 s |
| `scripts/check_sam3_access.py` | **NOT GRANTED** (exit 2): `facebook/sam3` is gated and the user has not accepted the licence yet |

### Exemplars (`data/exemplars/`, gitignored)

| Image | Size (w×h) | Tag box xyxy | Box size | Crop | Boxed check |
|---|---|---|---|---|---|
| `pdf_img_0.png` (green polo, front) | 218×233 | 111, 73, 151, 100 | 40×27 | `tag_crop_0.png`, `tag_crop_0_x6.png` | `pdf_img_0_boxed.png`: box on tag ✔ |
| `pdf_img_1.png` (black hoodie, overhead) | 157×205 | 88, 96, 109, 111 | 21×15 | `tag_crop_1.png`, `tag_crop_1_x6.png` | `pdf_img_1_boxed.png`: box on tag ✔ |
| `pdf_img_2.png` (white shirt, upside down) | 130×183 | 52, 110, 73, 122 | 21×12 | `tag_crop_2.png`, `tag_crop_2_x6.png` | `pdf_img_2_boxed.png`: box on tag ✔ |

Boxes are from the playbook §2 (checked visually in the spec, not hand labels). Full record: `data/exemplars/boxes.json`.

### Video (`runs/video_info/`, gitignored)

- `video_info.json`: metadata plus the decoded frame count
- `contact_sheet.jpg`: 16 evenly spaced frames (0 to 1340), frame numbers labelled. Shows a ceiling fisheye view of an office with many seated people.

## Exact commands

```powershell
git init -b main
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install --default-timeout=120 --retries 10 ultralytics transformers opencv-python numpy pandas matplotlib pyyaml tqdm pymupdf pytest
.\.venv\Scripts\python.exe scripts\extract_exemplars.py --pdf "D:\3. Learning AI\Specifications\AI Evaluation Test.pdf"
.\.venv\Scripts\python.exe scripts\video_info.py --video "D:\3. Learning AI\Specifications\sample.mp4"
.\.venv\Scripts\python.exe scripts\check_sam3_access.py
```

## Problems

1. **Slow download (fixed).** The first install of the remaining packages stalled at about 20 kB/s on a large wheel (log idle from 12:25). I stopped it and re-ran with `--default-timeout=120 --retries 10`. It completed, and the versions are the ones listed above.
2. **Deprecation warning (fixed).** `extract_exemplars.py` first used `import fitz`, which printed a FutureWarning. It now uses `import pymupdf`. The output is unchanged.
3. **SAM 3 gated.** Access not granted yet (see questions).

## Gate 0 checklist

- [x] CUDA status reported: sm_120 present, CUDA matmul on RTX 5060 ran
- [x] Exemplar crops and boxes saved (`data/exemplars/`)
- [x] `video_info` prints 1341 / 25 / 960×720
- [ ] `origin` set: **waiting on the user**
- [ ] SAM 3 access verified: **waiting on the user** (currently NOT GRANTED)

## Questions for the user

1. Create an **empty private** GitHub repository and paste its URL here. I will add it as `origin` and will not push.
2. Accept the licence at https://huggingface.co/facebook/sam3. Then run `hf auth login` yourself in a terminal with the venv active:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   hf auth login
   ```
   Tell me when it is done. I will re-run `scripts\check_sam3_access.py`. I will never ask for, read, print or store the token.

## Update (start of P1, 9 Dec)

- **origin:** set to `https://github.com/ryantancs0444/Cam_Tracker.git` (user-supplied). **Not pushed.** I have not verified that the repo is private or empty; the user stated it is private. Check with `git remote -v`.
- **SAM 3 access: GRANTED.** The user asked how to check. `scripts/check_sam3_access.py` downloaded `config.json` (exit 0). The earlier NOT GRANTED result is superseded. The user should not expect the model weights (P2) to download without further checks.
- Gate 0 items are now resolved: origin set, SAM 3 access verified. Gate 0 was approved by the user ("go").
