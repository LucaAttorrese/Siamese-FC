# Datasets manifest

Contents of this folder are gitignored (except this file). Downloaded 2026-10-06 / 2026-10-07.
The zip archives were deleted after extraction; sizes and hashes below refer to the original
downloads, so a new download can be checked against them (`sha256sum <file>`).

## Download links

| Dataset | Google Drive | Baidu mirror | Size |
|---|---|---|---|
| DUT-Anti-UAV detection `train.zip` | [1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj](https://drive.google.com/open?id=1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj) | [link](https://pan.baidu.com/s/1-ogC7P_K6lwYAqIS8bgIUQ), code `u955` | 710 MB |
| DUT-Anti-UAV detection `val.zip` | [1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n](https://drive.google.com/open?id=1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n) | [link](https://pan.baidu.com/s/15sekmPn0hYNQS05Makbmtw), code `wkzs` | 355 MB |
| DUT-Anti-UAV detection `test.zip` | [1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0](https://drive.google.com/open?id=1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0) | [link](https://pan.baidu.com/s/1GiA-bKlvMSBkzUwYvo-RiA), code `ik4d` | 259 MB |
| DUT-Anti-UAV tracking images `Anti-UAV-Tracking-V0.zip` | [1dlSPDggg6TRFMcC1jlYIJxxzUQS1mIh9](https://drive.google.com/open?id=1dlSPDggg6TRFMcC1jlYIJxxzUQS1mIh9) | [link](https://pan.baidu.com/s/1OTExqKgvUnqpENtTDu_gGQ), code `oine` | 3.4 GB |
| DUT-Anti-UAV tracking groundtruth | [16PE3tBhT0lUGZLA8-zIRYvNUvxfhFZJq](https://drive.google.com/open?id=16PE3tBhT0lUGZLA8-zIRYvNUvxfhFZJq) | [link](https://pan.baidu.com/s/1nkGNERDVgmYIAiwFTdj2xA), code `e8mr` | 90 KB |
| Anti-UAV300 RGB+IR `Anti-UAV-RGBT.zip` | [1NPYaop35ocVTYWHOYQQHn8YHsM9jmLGr](https://drive.google.com/file/d/1NPYaop35ocVTYWHOYQQHn8YHsM9jmLGr/view) | [link](https://pan.baidu.com/s/1dJR0VKyLyiXBNB_qfa2ZrA), password `sagx` | 5.6 GB |

Sources: the dataset READMEs, <https://github.com/wangdongdut/DUT-Anti-UAV> and
<https://github.com/ZhaoJ9014/Anti-UAV>.

Pretrained SiamFC weights (not a dataset, but needed on every machine): CFNet
`cfnet-networks.zip`, `ftp://ftp.robots.ox.ac.uk/pub/outgoing/tvg/cfnet/cfnet-networks.zip`
(62.8 MB, SHA256 `440e9125a0c377c29523954cf61d07342cd5384ceb13792b3dcdb342a2743579`),
unzipped into `../pretrained/` (see `cuasp_siamfc/README.md`).

### Rebuilding this folder on another machine

Large Google Drive files show a virus-scan confirmation page. The command-line download
below skips it. If Drive answers with a ~2 KB HTML page saying "Quota exceeded", the file
has been downloaded too often: retry later (up to 24 h), or use the Baidu mirror.

```bash
# from Siamese-FC/datasets
dl() { curl -L --fail --retry 3 -C - -o "$1" "https://drive.usercontent.google.com/download?id=$2&export=download&confirm=t"; }
mkdir -p DUT-Anti-UAV/detection DUT-Anti-UAV/tracking Anti-UAV300
dl DUT-Anti-UAV/detection/train.zip 1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj
dl DUT-Anti-UAV/detection/val.zip   1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n
dl DUT-Anti-UAV/detection/test.zip  1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0
dl DUT-Anti-UAV/tracking/gt.zip     16PE3tBhT0lUGZLA8-zIRYvNUvxfhFZJq
dl DUT-Anti-UAV/tracking/Anti-UAV-Tracking-V0.zip 1dlSPDggg6TRFMcC1jlYIJxxzUQS1mIh9
dl Anti-UAV300/Anti-UAV-RGBT.zip    1NPYaop35ocVTYWHOYQQHn8YHsM9jmLGr
sha256sum DUT-Anti-UAV/*/*.zip Anti-UAV300/*.zip   # compare with the tables below
```

Extraction (Python, so it works the same on Windows and Linux):

```python
import zipfile
for z in ["train", "val", "test"]:
    zipfile.ZipFile(f"DUT-Anti-UAV/detection/{z}.zip").extractall("DUT-Anti-UAV/detection")
for z in ["gt", "Anti-UAV-Tracking-V0"]:
    zipfile.ZipFile(f"DUT-Anti-UAV/tracking/{z}.zip").extractall("DUT-Anti-UAV/tracking")
# Anti-UAV300: visible-light part only (the infrared videos are not used)
zf = zipfile.ZipFile("Anti-UAV300/Anti-UAV-RGBT.zip")
zf.extractall("Anti-UAV300/Anti-UAV-RGBT",
              [n for n in zf.namelist() if not n.endswith("/") and ("/visible." in n or n.startswith("label_new/") or n == "framecut.py")])
```

Then rebuild the detector training set (from `cuasp_siamfc/`, about 1 h on the development
laptop, 20 min on the training PC):

```bash
.venv/Scripts/python tools/prepare_yolo_dataset.py --out ../datasets/yolo_uav_gray --anti-uav300 --anti-uav-stride 20
```

Expected result (`yolo_uav_gray/counts.json`): dut 5200/2600/2200 and anti_uav300
7499/3109/4280 images (train/val/test).

Rebuilt on the training PC (RTX 5060 Laptop) on 2026-11-06 with this procedure: all six
archives matched the sizes and SHA256 below (Google Drive at ~6–10 MB/s, about 20 min
for 10.4 GB, no quota errors), and `counts.json` and the negatives per split matched
the tables below exactly. The zip archives were kept on that machine.

## DUT-Anti-UAV

Visible-light (RGB) drone images. Used for the Phase 2 detector training (detection
split) and for SiamFC validation on drones (V4, tracking split). Extracted size ~4.9 GB.

| File | Bytes | SHA256 | Content |
|---|---|---|---|
| `DUT-Anti-UAV/detection/train.zip` | 744616230 | `14f927290556df60e23cedfa80dffc10dc21e4a3b6843e150cfc49644376eece` | 5200 jpg + VOC xml |
| `DUT-Anti-UAV/detection/val.zip` | 372283691 | `238be0ceb3e7c5be6711ee3247e49df2750d52f91f54f5366c68bebac112ebf8` | 2600 jpg + VOC xml |
| `DUT-Anti-UAV/detection/test.zip` | 271153425 | `a671989a01cff98c684aeb084e59b86f4152c50499d86152eb970a9fc7fb1cbe` | 2200 jpg + VOC xml |
| `DUT-Anti-UAV/tracking/Anti-UAV-Tracking-V0.zip` | 3637903273 | `5f3bb7150d38e613243397555405258674776b795b90b1e8c98c5259fe1bd72f` | 20 videos, 24804 jpg |
| `DUT-Anti-UAV/tracking/gt.zip` | 90836 | `8722a642e2f0e0981faf728efff4bd19e0e0e1b65df723e0a4ed1f11c972648f` | 20 `videoNN_gt.txt` (x y w h) |

Detection statistics: 10000 images; 79 % 1920x1080 and 18 % 1280x720; 99 % have a single
object (class `UAV`). Box size (sqrt(area) relative to sqrt(image area)): 5th / 50th / 95th
percentile = 0.011 / 0.023 / 0.244, so most targets are small.

## Anti-UAV300 (RGB + IR)

`Anti-UAV-RGBT.zip`, 6037566331 bytes, SHA256
`ed7d80bbd8ca8e01ea784c64eb0782eae8b3a1572177535c0fada9beb53fdca8` (the first download
attempt on 2026-10-06 hit the Google Drive quota; it worked on 2026-10-07).

Only the **visible-light** part was extracted, into `Anti-UAV300/Anti-UAV-RGBT/` (5.3 GB):
- `<split>/<video>/visible.mp4` + `visible.json` (`exist[i]` flag, `gt_rect[i] = [x, y, w, h]`);
- 318 videos: train 160, val 67, test 91. 296901 frames at 1920x1080 and 20 fps; target
  present in 94.4 % of frames;
- `label_new/<split>.json`: per-video attribute tags only (for example `TC`, `TC-EASY`), no boxes;
- `framecut.py`: the authors' frame-extraction helper (not used).
- The videos contain camera overlay graphics (white/black reticle lines), which the IDS
  camera does not have.

Excluded on purpose: Anti-UAV410 (Baidu only, password `wfds`) and Anti-UAV600
(ModelScope): infrared only, not useful for the visible-light IDS camera.

## Derived: `yolo_uav_gray/` (detector training set)

Built by `cuasp_siamfc/tools/prepare_yolo_dataset.py --anti-uav300 --anti-uav-stride 20`:
grayscale JPEGs (quality 95) with YOLO labels (single class `UAV`); 3.6 GB. Image name
prefixes `dut_*` and `auav_*` identify the source, so metrics can be computed per source.
Anti-UAV300 is sampled at 1 frame every 20 (1 frame/s); frames with the target absent are
kept as negatives (empty label file).

| Split | DUT | Anti-UAV300 | Total | Negatives |
|---|---|---|---|---|
| train | 5200 | 7499 | 12699 | 374 |
| val | 2600 | 3109 | 5709 | 190 |
| test | 2200 | 4280 | 6480 | 276 |

## Simulated: `sim_phantom3_1km/` (optical simulation tool, 2026-11-27)

Output of the in-house optical simulation tool, to be validated with the SiamFC pipeline. Not a
download: copied read-only from another account of the training PC
(`SunCubes-LAP-03_user`, `Desktop\Fede V\optical simulations`); the originals were not modified.

- `frames/`: the 1800 PNG frames of "Drone traiettoria random 1km jagger 60s 1800frame no turb"
  (960x540, colour, 30 fps, 60 s; 1 449 515 334 B). Per-file SHA256 in `frames_sha256.txt`
  (SHA256 of that list `c54e28a7600c9c85ca217e8867f857c94e2ef8974fb4846bfb26b1edea80869e`).
  The H.264 mp4 of the same frames (999 MB) was not copied.
- Scene: DJI Phantom 3 mesh at 1 km on a cloudy-sky background; camera Silent Sentinel Jaegar MK4
  (1/1.8" 1920x1080 Bayer, 4 um pixels) behind an ideal 800 mm F7.4 lens; random XY trajectory
  of +-1 m in 60 s; no turbulence.

| File | Size (B) | SHA256 |
|---|---|---|
| `drone_1km_laser_Jaegar_metodoB.yaml` (project file) | 1 368 959 | `fc5813b0990514cbdef42635a542d0d62269e21f01124da16bd6b18a2b117dfd` |
| `traiettoria_random_drone_60s.csv` (trajectory, mm) | 47 788 | `421dea8345b0dd412a1ab385e128bf8059a79e513675b3ec0358e6596904b061` |
| `traiettoria_random_drone_60s.png` | 80 314 | `75bdc46ba351f791c40d6476d15aec07b54d0928824cfae00729ff7ddfca8034` |
| `cielo nuvoloso background.png` | 7 121 | `6a93caf16e70d4e5b2623022d9a37dc53b44ff9e40fdf384b67113952d338a34` |
| `GUIDA-PROGETTO.md` (tool guide, from `.voptics_agente/`) | 28 049 | `d05a8668bf4b8284ce55ac216054f864c4d61dcfe71b2a97c4023e53f23525a5` |

The YAML was saved 50 min after the video and does not match it in every field (see PLAN,
"Validazione del simulatore ottico"). Ground truth and replay results: `runs/sim_phantom3_1km/`.

## Simulated: `sim_phantom3_1km_cdyn/` (moving camera, 2026-11-27)

Same source and tool as above. Camera on the simulated C-dynamics gimbal, following the drone.

- `frames/`: the 100 PNG frames of "Drone traiettoria c-dinamics Ale 1km jagger 50s 100frame no turb"
  (960x540, colour; 50 s per the name, so 0.5 s between frames, not confirmed; 75 409 508 B).
  Per-file SHA256 in `frames_sha256.txt` (SHA256 of that list
  `864bb69edceeb79453deaeb9d520b81cd14ce796362b1435fafa3585b685b56a`). No mp4 and no project
  file for this sequence in the source folder.
- `traiettoria_random_drone_60s_cdynamics.csv` (drone trajectory t, x, y, z in mm; 63 918 B,
  SHA256 `8b8905f1a971ef12bf4fb94860fde73a34c221408ea938ca2d3f9213d56d5ff6`).

Ground truth and replay results: `runs/sim_phantom3_1km_cdyn/`.

## Simulated: `sim_phantom3_1km_cdyn_turb/` (moving camera, light turbulence, 2026-11-30)

Same tool; copied read-only from `D:\Fede V\V-optics Systems software\simulazioni\`
(folder `movimento_drone_1km_c_dynamics_Ale_laser_on_sistema_B2`); the originals were not modified.

- `frames/`: 4178 PNG frames `simulazione_immagine_00001..04178.png` (960x540, colour;
  3 456 191 982 B). Frame rate not stated (about 30 fps estimated from the camera motion).
  Per-file SHA256 in `frames_sha256.txt` (SHA256 of that list
  `990b7cb93ba6af04d95e10b76e432f519575aa95769dbb312b4105082c11a118`). Two other aircraft enter
  the view from about frame 3785.
- `movimento_drone_1km_c_dynamics_Ale_laser_on_sistema_B2.csv`: scene parameters at t = 0, 0.01,
  0.02 s only (no trajectory); 4 977 B, SHA256 `50f9559c0fb4427d6bcdd0cdcc85fee796563d31af882cad9a1bc42fbe855cf7`.
- `drone_1km_laser_Jaegar_metodoB_20261127_1644.yaml`: the project file found next to it, saved
  2026-11-27 16:44, before this simulation (not its exact configuration); 1 368 953 B, SHA256
  `8dc944373bb03e4a6ebe317f7c0edf1c702b2280021f6ec85ad232cd3fcfe558`.

Ground truth and replay results: `runs/sim_phantom3_1km_cdyn_turb/`.

## Simulated: `sim_mavic_21m_ids/` (real-vs-simulated comparison, 2026-11-30)

Same tool; copied read-only from `D:\Fede V\V-optics Systems software\simulazioni\`
(folder `dji_mavic_3_21.5m_quasi_statico_10s_30fps_iDS_fotogrammi`). Mavic Mini mesh at 21.48 m
inserted on a frame of an empty-scene IDS recording; IDS sensor model, 47.9 mm lens.

- `frames/`: 300 PNG frames (1280x962, grey stored as 3 equal channels, 30 fps, 10 s;
  272 297 705 B). Per-file SHA256 in `frames_sha256.txt` (SHA256 of that list
  `a7b52175937abd21e1658a2c5232b970f26a3346bc83edcf53330def3c5c1cd4`).
- `validazione_too_imaging_dji_mavic_3_iDS_21.5m.yaml` (project file, saved 2026-11-30 16:12;
  2 987 275 B, SHA256 `de6e44e43bdb0f22215f1b19d535ab19e4bd6381c9db812d8436bd5bc45e7d25`).

`sim_mavic_21m_ids_v2/` (second iteration, "realistico", 2026-11-30 17:21): contrast adjusted and
drone placed with the trajectory CSV of the stationary recording; from the folder
`dji_mavic_3_21.5m_quasi_statico_5s_30fps_iDS_realistico_fotogrammi_fotogrammi`. `frames/`: 150 PNG
(1280x962, 30 fps, 5 s; 96 625 712 B), list SHA256 `a0ddb9f121c97c38f564eec847c17b6e9b627539e91822ddf9fee6a58e54d07b`
(`frames_sha256.txt`). `frames_export_parziale_32/`: 32 frames of an earlier, interrupted export
of the same simulation (folder renamed by the author afterwards), kept but not used.

`sim_mavic_21m_stazionario_v3/` and `sim_mavic_21m_movimento_v3/` (third iteration, 2026-11-30
evening): 60 s replicas of the two recordings with drone, built from the trajectory CSVs; copied
read-only from `C:\Users\SunCubes-LAP-03_user\Documents\V-optics video drone\` (subfolders
`drone_stazionario_valido_1_60s_30fps\drone_stazionario_valido_1_fotogrammi` and
`drone_movimento_60s_30fps\drone_movimento_fotogrammi`). 1800 PNG each (1280x962, 30 fps;
1 159 495 441 B and 1 159 877 319 B). Frame-list SHA256 (`frames_sha256.txt`):
`b3a5c6064ad04a1667bcdb3b3cf5203addd707fbb9d970185faea838d41c6f20` (stazionario) and
`190045f9ebc2c6f3a88bbd3520397983b79f7c7af01613267de6725e305d1f77` (movimento). No project file.

Real counterpart: `recordings/20261130_133118_drone_in_volo_ground_truth_valido_1` (Mavic Mini
hovering at 21.31 m, 0 dB) and the empty scene `recordings/20261130_132954_sfondo_vuoto_6_finale__0db`.
Results: `runs/sim_vs_real_mavic_21m/`.

## Simulated: `sim_drone_1km_10ms/` (drone at 10 m/s, 2026-12-03)

Same tool; copied read-only from `SunCubes-LAP-03_user`, `Desktop\Fede V\optical simulations\Video e fotogrammi`
(the originals were not modified; copy checked file by file against the source hashes).

- `frames/`: the 300 PNG frames `video_drone_1km_10ms_30fps_00001..00300.png` (1280x962, colour,
  30 fps per the name, 10 s; 158 419 041 B). Static camera, cloudy-sky background, multirotor at 1 km.
  Per-file SHA256 in `frames_sha256.txt` (SHA256 of that list
  `3ecd99b03d76329fe833af46698a995f513613d74802f6ff7e4957a1ad91b069`).
- `traiettoria_drone_10ms.csv`: drone trajectory t, x, y, z in mm (301 rows, t = 0..10 s, z = -1 000 000,
  speed 10 m/s); 12 400 B, SHA256 `63a5fae2b8a70923e40999fad75176e07e210e0ca361fddc816960a9d558a5dd`.
  No project file in the source folder.

Ground truth and replay results: `runs/sim_drone_1km_10ms/`.
