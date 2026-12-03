# Piano: SiamFC in Python come sorgente di tracking per C-UASP (camera IDS)

Piano approvato il 2026-10-06 e aggiornato fino al 2026-11-06. Legenda: ✅ fatto · 🟡 in corso · ⏳ da fare.

## Contesto

`C-UASP/control/cuasp.py` riceve da `suncubes.camera.CameraAPI` una `CameraCorrection` (errore di puntamento az/po in rad) prodotta dalla pipeline
`IDS -> KLT -> ArUco async -> PnP -> target point -> frame laser -> angoli`. Questo richiede marker ArUco montati sul drone.
Obiettivo: sostituire la parte ArUco/PnP con il tracker **SiamFC**, lasciando invariati il contratto `CameraCorrection`, il supervisore PBVS e il dispatcher motori (`MotorCommandDispatcher`, `abs_rotate`, stop su perdita del target).

## Decisioni prese con l'utente

| Tema | Decisione |
|---|---|
| Camera | Resta la **IDS**: U3-33DxXCP-M, Sony IMX900 global shutter, 2064x1552, pixel da 2,25 µm, teleobiettivo, Mono8. Niente OAK. Dalla prova del 2026-11-16: frame **2040x1536** (ROI di `UserSet1`; il 2592x1944 ereditato veniva rifiutato, ora `settings.py` chiede 2040x1536). Con esposizione a 15 ms e banda della camera a 300 MB/s: **62,6 fps**. |
| Calcolo | Tutto sull'host. Sviluppo: portatile con RTX 4060 (8 GB). **Training ed esercizio: portatile con RTX 5060 Laptop (8 GB)**, Ryzen 7 260, 31 GB di RAM. Sostituisce il PC con RTX 5090 previsto il 2026-11-04 (decisione del 2026-11-06). Stessa memoria video del portatile di sviluppo: batch 3 a 1280 px, training più lunghi che sulla 5090. |
| Python | **3.13 o successivo.** Su Windows, con 3.12, `time.monotonic()` avanza a scatti di 16 ms, più di un frame a 70 Hz (vedi Rischi). |
| Pesi SiamFC | L'originale `2016-08-17.net.mat` non è più scaricabile. Si usa **CFNet "Baseline-conv5"**, variante addestrata in grigio `baseline-conv5_gray_e100.mat` (Valmadre et al., CVPR 2017). La RGB `baseline-conv5_e55.mat` serve solo per i confronti. |
| Inizializzazione e recupero | **Detector YOLO** (Ultralytics YOLO11) addestrato su droni, asincrono a bassa frequenza, come oggi l'ArUco. |
| Licenza Ultralytics | AGPL-3.0, **accettata** perché il sistema serve per ora solo a validare l'approccio (2026-11-06). Per un prodotto non open source servirebbe una licenza Enterprise o un detector con licenza permissiva. |
| Ambiente operativo | **Al coperto e illuminato** (2026-11-09). Per ora non è previsto l'uso all'esterno di notte con luci urbane: il punto debole notturno del detector (Fase 2, punto 2) non è prioritario. |
| Bersaglio e distanza | **DJI Mavic Mini o simile** (circa 245 × 290 × 56 mm aperto con eliche) a **20–22 m** (2026-11-09). Dimensione attesa nel frame IDS da 2040x1536, con fx ≈ 21 060 / 24 120 px (le due calibrazioni): lato √(w·h) circa 130–145 px visto di lato, circa 265–305 px visto da sotto. Campo visivo a 21 m: circa 2,0 / 1,8 m in larghezza e 1,5 / 1,3 m in altezza. |
| Distanza Z (parallasse camera→laser, `t_lc` ≈ −18 cm) | **Z fissa configurabile** in `settings.py`; valore proposto `CV_SIAMFC_TARGET_RANGE_M = 21` (centro dell'intervallo 20–22 m), con errore di parallasse massimo circa 0,43 mrad (circa 9–11 px) per Z vera tra 20 e 22 m. **Correzione del 2026-11-23 (V7):** la calibrazione in uso (`_x_test`) ha `t_lc` = (−0,16, −0,20, 0) m, cioè 25,6 cm e non 18 (valore ritoccato a mano, come dice il file), quindi tra 20 e 22 m l'errore arriva a 0,38 mrad in azimut e 0,48 in elevazione. |
| Punto di mira (2026-11-19) | **Centro del box di SiamFC** (`CV_SIAMFC_BBOX_OFFSET_PX = (0, 0)`), che rappresenta il centro del drone. Secondo l'utente il laser dovrebbe andare leggermente più in basso: lo scarto va misurato sperimentalmente al banco (V7/V8), poi si imposta `(0, +dy)` in px (y verso il basso; 1 cm a 21 m ≈ 11,5 px). Il box del drone è alto solo 76–91 px (7–8 cm), quindi `dy` oltre circa metà altezza mirerebbe sotto il drone. Il punto di mira ArUco di C-UASP aggiunge al punto medio dei marker 5 cm lungo Y del marker 1 (`CV_CUAS_TARGET_MIDPOINT_OFFSET_CM`, valore provvisorio): in V7 il riferimento è il punto medio semplice dei due marker, che per l'utente indica il centro del drone. |
| Repository | **C-UASP non si modifica mai.** I file sono copiati in `Siamese-FC/cuasp_siamfc/` (provenienza e hash in `cuasp_siamfc/PROVENANCE.md`) e modificati solo lì. |
| Git | **Nessuna operazione git senza permesso esplicito dell'utente**: commit e push li fa lui. |

## Architettura (obiettivo)

```
ids-latest-frame (invariato)  ->  camera-api-worker: SiamFC.update() su ogni nuovo frame (GPU, 3 scale in batch)
                                    |  centro del bbox in px -> undistort -> raggio * Z_fissa -> R_lc, t_lc -> (d_az, d_po)
                                    |  confidenza = f(picco, APCE)  -> CorrectionCandidate
                                  drone-detector (executor a 1 thread): YOLO, asincrono
                                    - SEARCHING: scansione del frame intero a missing_hz -> init di SiamFC
                                    - TRACKING: verifica in una ROI attorno al bbox a redetect_hz -> re-init se c'è deriva
```
Macchina a stati dell'adapter: `SEARCHING -> TRACKING -> LOST (score basso per N frame o oltre max_lost_s) -> SEARCHING`.
In LOST/SEARCHING l'adapter emette `reliable=False` (reason `siamfc_searching` / `siamfc_lost`). `cuasp.py` invia già `stop[0]=1` sulla transizione da tracciato a perso.

## Fase 0 — Copia della baseline ✅

File C-UASP copiati in `cuasp_siamfc/` (commit `474450c`). Baseline dei test: tutto verde tranne
`test_multi_marker_fusion.py::test_settings_default_target_offsets_match_restored_rig_values`, che fallisce già in C-UASP (offset del marker 21 contro 18 cm).

## Fase 1 — Port SiamFC ✅ (`cuasp_siamfc/control/suncubes/siamfc/`)

- `convert_matconvnet.py`: DagNN MatConvNet → `.pth`. Layout `H×W×Cin×Cout` → `Cout×Cin×H×W`; conv2/4/5 con group 2; BN fusa nelle conv, con `moments = [mean, sigma]` (sigma è una deviazione standard); `fin_adjust_bn` scalare conservata.
- `net.py`: backbone con stride totale 4 e conv5 a 32 canali. Exemplar 127 → 17×17, instance 255 → 49×49, score 33×33. Un ingresso a un canale equivale esattamente a 3 canali replicati.
- `tracker.py`: port 1:1 di CFNet `tracker.m`, `tracker_step.m` e `make_scale_pyramid.m`. Include `s_x = 255/127·s_z`, la piramide di scala a due stadi, l'aggiornamento del template (`zLR`) e gli iperparametri della Tab. 2 del paper. Riproduce i dettagli del riferimento: crop centrato 1 px prima, `imresize` bicubica esatta di MATLAB (`imresize.py`), ricerca del picco in ordine column-major.
- Crop copiati sulla GPU in uint8 (`_crop_to_device`), con valori identici al riferimento NumPy.
- Risultati: V1, V2 e V5 nella tabella di validazione.

## Fase 2 — Detector YOLO 🟡

Fatto:
- dataset scaricati, con link, SHA256 e procedura di ricostruzione in `datasets/MANIFEST.md`: DUT-Anti-UAV (detection e tracking) e Anti-UAV300 (solo la parte visibile);
- dataset YOLO in grigio `datasets/yolo_uav_gray` (train 12699 / val 5709 / test 6480), costruito con `tools/prepare_yolo_dataset.py`;
- script di training `tools/train_detector.py` (YOLO11s, imgsz 1280, augmentation di colore disattivata, seed fisso), con stop pulito a fine epoca (`--request-stop`) e ripresa (`--resume`), verificati end-to-end (2026-11-06).

Da fare sul PC di training (RTX 5060 Laptop):
1. ✅ Primo training, run `yolo11s_uav_gray_1280_e40`: 40 epoche a 1280 px, batch 3, `--workers 2`, eseguito a tappe con stop e ripresa dal 2026-11-06 al 2026-11-09. Comando e avvertenze in `cuasp_siamfc/README.md` §7. Circa 10 minuti per epoca, costanti per tutto il run. `best.pt` = epoca 36 (val: mAP50 0,954, mAP50-95 0,649, P 0,947, R 0,907), SHA256 `3a7c1732…8040d5`. Nelle epoche 38–40 il val scende leggermente (mAP50-95 0,636 all'epoca 40), mentre il recall sale a 0,916. **Test complessivo** su `best.pt` (6480 immagini): **mAP50 0,949, mAP50-95 0,593, P 0,962, R 0,869**.
2. ✅ Valutazione sul test, separata per sorgente (prefissi `dut_*` e `auav_*`) e per dimensione del drone: `tools/eval_detector.py` (2026-11-09), con output in `runs/detector/yolo11s_uav_gray_1280_e40_test_breakdown/breakdown.json`.
   - Per sorgente (validazione di Ultralytics): DUT mAP50 0,941, mAP50-95 0,670, P 0,958, R 0,876; Anti-UAV300 mAP50 0,959, mAP50-95 0,546, P 0,937, R 0,925.
   - Recall a IoU 0,5 con soglia 0,25, per lato del box in px originali. DUT è uniforme: 0,90–0,95 in tutte le fasce, anche sotto i 32 px. **Anti-UAV300 cala sui box medio-piccoli: 16–32 px 0,17 (46 box), 32–64 px 0,76 (797 box)**, contro 0,93–0,99 sopra i 64 px. Il punto debole è il dominio Anti-UAV300 sotto i 64 px, non i droni piccoli in generale.
   - **Diagnosi (2026-11-09).** Dei 229 box Anti-UAV300 tra 16 e 64 px non rilevati con soglia 0,25:
     - **191 sono detezioni corrette ma con confidenza bassa** (IoU ≥ 0,5, confidenza mediana 0,11);
     - 18 sono box disallineati (0,1 ≤ IoU < 0,5);
     - 20 sono veri mancati.

     Il recall a IoU 0,3 è quasi uguale a quello a IoU 0,5, quindi l'imprecisione delle annotazioni non spiega il calo (solo pochi casi dubbi, come un box sopra il testo dell'overlay). Nella fascia 16–64 px, abbassando la soglia il recall passa da 0,73 (soglia 0,25) a 0,81 (0,15), 0,86 (0,10) e 0,90 (0,05).
   - **Causa.** I casi sono concentrati in 2 sessioni notturne (`20190925_193610`, `20190925_200805`): il drone è visibile solo come punti luminosi (i LED) su cielo scuro, e viene perso o rilevato con confidenza bassa quando si trova vicino a lampioni o strutture illuminate. Le sessioni notturne non sono sottorappresentate nel training (43 % delle immagini Anti-UAV300 di train contro il 19 % del test): è il caso "notte con luci urbane" a essere intrinsecamente difficile.
   - **Implicazioni.** L'ambiente operativo è al coperto e illuminato, quindi il caso notturno non è prioritario. In scene illuminate il detector è uniforme a tutte le dimensioni (DUT: recall 0,90–0,95). Resta valida per `detector.py` una soglia configurabile con conferma temporale. Lo script di diagnosi è stato eseguito una tantum (non è in repo).
   - **Divario di dominio.** I dataset di training sono tutti all'aperto, con droni su sfondo di cielo, mentre l'ambiente reale è al coperto: pareti, strutture, lampade e riflessi, con droni vicini e quindi grandi in pixel (con il teleobiettivo, fx ≈ 21 000–27 000 px, un drone di 35 cm a 10–20 m occupa circa 370–950 px). Le prestazioni misurate sul test non garantiscono quelle al coperto: i **frame IDS registrati ed etichettati nell'ambiente reale (punto 4) diventano la priorità** per valutare il detector e, se serve, per il fine-tuning.
   - Falsi allarmi sulle immagini senza drone (276, tutte Anti-UAV300): 14 con soglia 0,25, 6 con soglia 0,517.
3. ✅ (2026-11-10) `control/suncubes/siamfc/detector.py`, con test in `tests/test_siamfc_detector.py` (31 test, uno con i pesi veri, saltato se i pesi mancano). Contiene:
   - `Detection` e il protocollo `DroneDetector`;
   - `UltralyticsDroneDetector`: frame intero o ROI, ridimensionamento del singolo canale Mono8 con `INTER_AREA` prima della replica su 3 canali, verifica SHA256 dei pesi, fp16 tramite `quantize=16`;
   - `DetectionConfirmer`: conferma dopo N detezioni consecutive coerenti, misurate come spostamento del centro relativo alla dimensione del box, rapporto tra le dimensioni e intervallo di tempo massimo.

   Coordinate in convenzione pixel-centro (come SiamFC e `cv2.undistortPoints`), convertite da quelle a bordi di Ultralytics. Latenza sul PC di training con frame da 2592x1944: **29 ms** sul frame intero (erano 55 ms replicando prima i canali sul frame da 5 MP) e 22 ms su una ROI 800x800; circa 8 ms sono overhead di `predict` di Ultralytics, eliminabile chiamando il modello direttamente se V5 mostrasse contesa sulla GPU con SiamFC.

   Specifica originale: interfaccia `DroneDetector` (Protocol) `detect(gray, roi_xywh | None) -> list[Detection(bbox_xywh, score)]`, sostituibile e simulabile nei test. Implementazione Ultralytics in PyTorch (niente ONNX per ora). Con il bersaglio previsto (Mavic Mini a 20–22 m, lato circa 130–340 px nel frame da 2592 px, quindi circa 65–170 px a imgsz 1280) basta l'inferenza sul frame intero ridimensionato. L'inferenza a tasselli (tile 640 con sovrapposizione, ispirata a `MultiMarkerTiledPreprocessor` / `_next_scout_roi` in `camera.py`) non serve, salvo bersagli molto più lontani o piccoli. Soglia di confidenza configurabile e conferma su N frame prima dell'inizializzazione di SiamFC (vedi diagnosi al punto 2).
4. **Prioritario** (vedi divario di dominio al punto 2): frame IDS registrati ed etichettati nell'ambiente operativo al coperto, prima come test set del detector e di SiamFC, poi eventualmente per il fine-tuning.

## Fase 3 — Adapter camera ✅ (`control/suncubes/siamfc_source.py`, 2026-11-10)

**Fatto.** `siamfc_source.py` con tre parti testabili separatamente:
- `pixel_to_laser_angles`: geometria con Z fissa;
- `SiamFCTrackingSession`: macchina a stati senza thread;
- `IdsSiamFCCorrectionSourceAdapter`: producer IDS, thread `drone-detector`, gating e debug.

Routing `ids_siamfc` in `camera.py::_build_source` (unica modifica a `camera.py`, più il commento sui modi in `CameraConfig`). Test in `tests/test_siamfc_source_adapter.py` (37 test, solo componenti simulati): un pixel sull'asse laser dà angoli nulli anche con rotazione, braccio di leva e distorsione; tutte le transizioni di stato; adapter end-to-end; routing e validazione della configurazione. Suite completa: 209 passati + 1 fallimento noto.

Scelte rispetto alla specifica sotto, motivate da prove con i modelli veri:
- **Confidenza**: media geometrica di `picco/picco_rif` e `APCE/APCE_rif`, ciascuno limitato a [0, 1]. I riferimenti sono le mediane dei primi 5 frame dopo ogni (re)inizializzazione, non il solo primo frame, che è gonfiato. Il picco grezzo può essere negativo fuori dal bersaglio. Sulla demo: circa 0,7 sul bersaglio, circa 0,07 fuori.
- **Detection ritardate**: il tracker si inizializza sul frame su cui ha girato il detector e poi si aggiorna sul frame corrente.
- **Verifica sul frame intero**, non su una ROI ritagliata. Una ROI di circa 300 px ingrandita a 1280 produceva falsi positivi enormi; reinizializzare su di essi faceva crescere box e ROI fino a seguire lo sfondo con confidenza alta. Ora la "ROI" è un raggio di ricerca, con controllo della dimensione (rapporto ≤ 1,5) e reinizializzazione solo dopo 2 verifiche concordi (`reinit_confirm`).
- **Perdita non recuperabile dal tracker** se causata da verifica fallita o bersaglio fuori dal frame: in quel caso riparte solo un'acquisizione confermata. Il recupero autonomo resta solo per i cali di confidenza.
- **Filtri anti-falsi positivi**: `acquire_min_score` 0,5 (da tarare in V4) e, nel detector, box scartati se più grandi di 0,3 del lato del frame (`max_box_frac`) o più piccoli di 4 px.
- **Verifica a 5 Hz con 2 mancate** (`redetect_hz`, `verify_miss_limit`): un tracker scivolato sullo sfondo resta "affidabile" al massimo circa 0,4 s, contro 1,5 s con 2 Hz e 3 mancate.

**Riproduzione con modelli veri** (SiamFC + YOLO, frame a 50 fps in tempo reale, sequenze DUT-Anti-UAV tracking). Frame affidabili sul drone giusto, su quelli con drone presente:

| Video | Drone | Corretti | Bersaglio sbagliato | Drone assente |
|---|---|---|---|---|
| video01 | ~95 × 41 px | 81 % | 20 | 0 |
| video05 | ~51 × 37 px | 91 % | 0 | 0 |
| video10 | ~112 × 44 px | 94 % | 12 | 22 |
| video15 | ~58 × 47 px | 73–76 % | 0–46 | 6–56 |

Aggancio in 0,24–0,5 s. `read_candidate`: mediana circa 7,4 ms, p99 15,6–17,5 ms con il detector attivo, quindi oltre i 14,3 ms del budget a 70 Hz ma entro i 20 ms a 50 fps (da approfondire in V5). Il ritardo residuo, circa 0,4 s di frame sbagliati per ogni deriva, è il tempo della rete di sicurezza.

**Strumento di riproduzione** `tools/replay_siamfc_source.py`. Fa girare l'intera sorgente `ids_siamfc` su una sequenza registrata (cartella di immagini o video, ground truth opzionale, calibrazione vera opzionale) a ritmo reale, e produce:
- le metriche di sicurezza: frame affidabili corretti, sul bersaglio sbagliato e con drone assente, segmento pericoloso più lungo;
- la copertura, l'errore del centro e i tempi di `read_candidate`;
- un CSV per frame e un riepilogo JSON.

L'opzione `--empty-scene` misura i falsi allarmi di una ripresa senza drone. Sarà lo strumento di V4 sulle registrazioni IDS.

**Limite noto**: un falso positivo *persistente* del detector è indistinguibile, per la logica di tracking, da un drone in volo stazionario. In video15 un oggetto fisso con score 0,39–0,57 viene agganciato quando il drone è fuori inquadratura, a seconda che lo score superi 0,5. Si risolve al livello del detector: frame IDS dell'ambiente reale (anche a scena vuota, per misurarne i falsi positivi), soglia tarata su quei dati ed eventualmente zone da ignorare configurabili.

Specifica originale (2026-10-06):

Nuova classe `IdsSiamFCCorrectionSourceAdapter` che implementa `CorrectionSourcePort` (`start/stop/read_candidate/get_debug_snapshot/fast_stats`, `mode="ids_siamfc"`). **Riusa** da `suncubes/camera.py`, senza duplicarli:
- `_IdsLatestFrameProducer`, `_load_vs_calibration_for_camera`, `_scale_intrinsics_to_runtime`;
- `_point_c_to_laser`, `_angles_from_point_laser`, `_laser_axis_point_in_camera`, `_project_camera_point_to_pixel`;
- `_clone_debug_payload`, `_setting`, `GatingConfig`.

Geometria: centro del bbox (più un offset px opzionale) → `cv2.undistortPoints` con K scalata al runtime → `p_C = [x_n·Z, y_n·Z, Z]` con `Z = CV_SIAMFC_TARGET_RANGE_M` → `p_L = R_lc p_C + t_lc` → angoli. Il `z_m` riportato è la Z fissa e il debug segnala `z_mode=fixed`. `PbvsZResolver` in modalità "fixed" non va usato così com'è, perché richiede uno `z_raw` misurato valido.

Confidenza: `peak_t / peak_init` combinato con APCE, con soglie in `settings.py` tarate in V4. Vedi anche la proposta P4 più sotto.

Debug snapshot: stesse chiavi già lette da `cuasp._draw_debug_frame` (`frame_gray`, `principal_point_px`, `laser_axis_pixel_px`, `laser_axis_range_m/_source`, `pbvs_target_pixel_px`, `markers=[]`, `expected_marker_ids=()`, `tile_state`, `tracking_backend`, `target_point=None`) più le nuove `siamfc_bbox_xywh`, `siamfc_score`, `tracker_state`, `detections`.

Thread: SiamFC nel `camera-api-worker`, YOLO solo nel thread `drone-detector`; i risultati passano tramite `Future`, come per `_detect_job` dell'ArUco. Nessuno stato mutabile condiviso nuovo.

Routing: in `camera.py::_build_source` aggiungere il ramo `cfg.mode == "ids_siamfc"`, con import lazy. È l'unica modifica a `camera.py`.

## Fase 4 — Integrazione in `cuasp.py` e `settings.py` ✅ (2026-11-10 / 11)

**Fatto.**
- **`settings.py`**:
  - `CV_TARGET_TRACKER = "siamfc"` di default (decisione del 2026-11-10);
  - tutti i parametri `CV_SIAMFC_*` e `CV_DETECTOR_*`: pesi con SHA256, Z fissa 21 m, `CV_SIAMFC_CONF_MIN` 0,15 come soglia di gating dedicata (quella ArUco, 0,0005, è tarata sull'area del marker), macchina a stati, filtri del detector;
  - controlli di tipo e intervallo in `validate()`;
  - **`CV_CUAS_ENABLE_MOTOR_COMMANDS = 0`** di default (era 1 in C-UASP; decisione del 2026-11-10).
- **`cuasp.py`**:
  - `_build_camera_config()` sceglie `ids_siamfc` e passa i dict `siamfc`/`detector`, con i percorsi risolti rispetto a `cuasp_siamfc/`;
  - `_validate_configuration()` salta i controlli ArUco e valida la configurazione completa della sorgente, inclusi i controlli incrociati;
  - nel banner: modalità, Z fissa, percorsi dei pesi e SHA256 effettivamente caricati;
  - nel debug: box SiamFC colorato per stato, detezioni, riga di stato al posto di "PBVS target camera: N/A", laser "fixed @21 m";
  - messaggio `target lost`;
  - **nessuna modifica** a PBVS, segni, clamp e dispatcher.
- `pyproject.toml`: extra `siamfc` con torchvision e ultralytics.
- Test: routing e configurazione SiamFC, controllo che ogni parametro `CV_SIAMFC_*`/`CV_DETECTOR_*` arrivi alla sorgente, validazione, frame di debug, nuovi controlli di `settings.validate()`. Test end-to-end `tests/test_cuasp_siamfc_e2e.py`: sorgente SiamFC con componenti simulati → `CameraAPI` → `cuasp.main()` → dispatcher → `FakePCMMServer`, con comandi `abs[0,1]` di segno e valore attesi e stop su perdita.
- Avvio reale della sorgente dai settings con i pesi veri: percorsi risolti e SHA256 corrispondenti.

**Risolto (2026-11-11): corsa nel dispatcher ereditato da C-UASP.**
- **Problema** (trovato dal test end-to-end, 2 esecuzioni su 10): quando la perdita arrivava mentre un `abs_rotate` era già in corso, lo stop partiva da un task separato (`asyncio.create_task(self.motors.stop)` in `MotorCommandDispatcher.submit`). Se vinceva la corsa sul lock TCP, sul cavo passava `stop[0]=1` seguito dall'`abs[0,1]` già in volo, calcolato dall'ultimo campione valido, e lo stop veniva annullato. Valeva anche in modalità ArUco.
- **Decisione dell'utente**: opzione A, cioè modificare il dispatcher della copia `cuasp_siamfc` e documentare la differenza dal funzionamento originale.
- **Modifica**:
  - `submit()` segna solo `_stop_pending`;
  - il worker `_run()` invia lo stop (`_send_stop_on_loss()`) all'inizio del giro successivo, prima di ogni altro invio, quindi sempre dopo un comando già in volo;
  - `_send()` scarta il comando se la perdita arriva durante la lettura degli encoder;
  - uno stop fallito viene registrato come un invio fallito.
- **Verifica**:
  - ordine riprodotto in modo deterministico: originale `enc, abs_begin, stop, abs_end`, ora `enc, abs_begin, abs_end, stop`;
  - nuovo `tests/test_motor_dispatcher_stop_order.py` (6 test);
  - i test originali del dispatcher passano invariati;
  - test end-to-end 30 esecuzioni su 30;
  - suite completa 251 passati + 1 fallimento noto.
- **Documentazione**: `cuasp_siamfc/PROVENANCE.md` ("Local changes to the copied files", tra i cambiamenti di comportamento rispetto a C-UASP) e README ("Behaviour changes with respect to C-UASP"). In C-UASP la corsa resta, perché quel repository non si modifica.

Specifica originale:

- `settings.py`:
  - `CV_TARGET_TRACKER = "aruco" | "siamfc"`;
  - `CV_SIAMFC_WEIGHTS_PATH`, `CV_SIAMFC_WEIGHTS_SHA256`;
  - `CV_SIAMFC_PARAMS` (`paper` oppure il JSON tarato in V4b);
  - `CV_SIAMFC_DEVICE`, `CV_SIAMFC_TARGET_RANGE_M`, `CV_SIAMFC_CONF_MIN`, `CV_SIAMFC_LOST_FRAMES`, `CV_SIAMFC_MAX_LOST_S`;
  - `CV_DETECTOR_*`: path dei pesi, sha, score minimo, tile, redetect_hz, missing_hz, IoU di re-init;
  - estendere `settings.validate()`.
- `cuasp.py`:
  - `_build_camera_config()` sceglie `mode="ids_siamfc"` e passa i dict `siamfc`/`detector`;
  - `_validate_configuration()` salta i controlli ArUco in modalità siamfc;
  - il banner di avvio riporta gli hash dei pesi;
  - `_draw_debug_frame` disegna il bbox SiamFC e le detezioni;
  - il messaggio `[MOTOR] marker lost` diventa `target lost`;
  - **nessuna modifica** a PBVS, segni, clamp e dispatcher.
- `pyproject.toml`: dipendenze opzionali aggiornate (torch cu130 sulle GPU Blackwell, ultralytics).
- Documentazione: README e note sulla nuova pipeline, i thread e il limite della Z fissa.

## Fase 5 — Validazione (livelli di evidenza separati)

| Livello | Cosa | Criterio | Stato |
|---|---|---|---|
| V1 conversione | Rete fusa contro semantica MatConvNet non fusa (DagNN sintetico); grigio uguale a RGB replicato | Errore entro la precisione float32 | ✅ Manca un confronto tensoriale con MatConvNet vero: non c'è MATLAB |
| V2 sequenza demo | `tools/eval_sequence.py` su `demo-sequences/vot15_bag` | Nessuna deriva | ✅ IoU 0.796, errore medio 5.9 px. Non indipendente: `bag` è nel validation set su cui il paper ha tarato gli iperparametri (vedi P2) |
| V3 benchmark | OTB-2013/OTB-100 (toolkit `got10k`), rete RGB su RGB e rete grigia su OTB convertito in grigio | Vedi P1 | ⏳ |
| V4 dominio drone | DUT tracking, Anti-UAV300 test e sequenze IDS registrate (registratore Mono8 con `ts_capture_ns`) | Success/precision, errore del centro in px **e in mrad** (÷fx), tempo di riaggancio, falsi riagganci | ⏳ |
| V4b ricerca iperparametri | Random search, procedura del paper App. F (sezione sotto) | I parametri tarati devono battere quelli della Tab. 2 sul test held-out, altrimenti restano quelli del paper | ⏳ Da fare sul PC di training |
| V5 latenza | `tools/bench_siamfc.py` su frame 2592x1944 | Entro il budget del frame con il detector attivo: 16,0 ms a 62,6 fps (camera dal 2026-11-16) | 🟡 **Al limite** (2026-11-16, 5060 Laptop, frame 2040x1536 a 62,6 fps):<br>• SiamFC da solo: 6,0–7,8 ms medi, p99 ≤ 8,6;<br>• sorgente completa con il detector: mediana 6,3 ms, p95 12,4, **p99 17,6**, max 33.<br>Il 2,3 % dei frame sfora i 16 ms, mai due di fila, a circa 5 Hz: è la contesa con la verifica del detector. Nessun effetto pratico: comandi motore a 50 Hz al massimo, campioni validi 250 ms. Rimedio noto, non applicato: chiamare YOLO senza `predict` di Ultralytics. Dettagli nel README |
| V6 pytest | Suite in `cuasp_siamfc/tests` | Tutto verde; senza torch i test SiamFC vengono saltati, non falliscono | 🟡 Verde, a parte il test ArUco già rotto in C-UASP (2026-11-11: 251 passati + 1; e2e `cuasp.main()` → server motori simulato stabile, 30/30) |
| V7 banco, motori spenti | IDS dal vivo con `CV_CUAS_ENABLE_MOTOR_COMMANDS=0`. Drone **con ArUco montati**: la pipeline ArUco registrata fa da riferimento offline per SiamFC sugli stessi frame | Limite deciso il 2026-11-19 (da rivedere con la dimensione dello spot laser): scarto medio ≤ 0,5 mrad per asse e 95 % dei frame entro 1,5 mrad; segni az/po corretti | 🟡 Strumento `tools/v7_compare.py` pronto e provato sul blocco C (2026-11-23, sezione "V7" sotto); manca la sessione al banco |
| V8 banco, motori accesi | Gain ridotto, poi nominale; prova di perdita e riaggancio → `stop[0]=1`. **Promemoria (richiesto dall'utente il 2026-11-10): i comandi motore sono disabilitati di default (`CV_CUAS_ENABLE_MOTOR_COMMANDS = 0`); vanno abilitati esplicitamente solo per questa prova, ricordandolo all'utente prima di iniziare.** La corsa stop/`abs` del dispatcher è risolta (Fase 4, 2026-11-11): in V8 verificare sul banco che dopo lo stop su perdita non arrivino altri comandi | Nessuna oscillazione nuova, stop su perdita verificato | 🟡 **In corso, in pausa dal 2026-12-03** (dettagli in "V8 — Banco con motori accesi"):<br>• stop su perdita verificato: nessun comando accodato in nessuna perdita;<br>• aggancio e inseguimento funzionano a 0,3–1,0;<br>• oscillazione a circa 1 Hz: sul solo asse polare a guadagno 1,0 prima del cambio dei driver KAS, su entrambi gli assi e più ampia dopo;<br>• guadagno e limite definitivi da decidere |

### V7 — Confronto con il riferimento ArUco

**Strumento** (`cuasp_siamfc/tools/v7_compare.py`, 2026-11-23; test `tests/test_v7_compare.py` su frame sintetici con i marker resi in una posizione 3D nota, 5 test).
- Riferimento ArUco su ogni frame con il codice di C-UASP non modificato: preprocessing CLAHE e parametri del detector da `settings.py`, posa, controlli di riproiezione e confidenza (`_make_observation`), poi il **punto medio semplice dei due marker** (decisione del 2026-11-19), portato nel riferimento del laser. I frame con un solo marker non si usano. Il punto di mira C-UASP (con i 5 cm) è riportato solo per informazione.
- Angoli di SiamFC dal CSV di `tools/replay_siamfc_source.py` sugli stessi frame.
- Uscite: scarto medio e dispersione per asse; quota entro i limiti; separazione in **parte del tracker** (SiamFC contro il pixel del punto medio ArUco con la stessa geometria a Z fissa) e **parte geometrica** (Z fissa contro la distanza misurata dai marker, attraverso il braccio camera→laser); pendenza e correlazione SiamFC contro ArUco per i segni.

**Anteprima sul blocco C** (registrazioni del 2026-11-17, replay con le impostazioni attuali da `runs/v4_acq_t050_k2`; risultati in `runs/v7/`, log `blockC.log`):

| Registrazione | entrambi i marker | scarto medio az / po | 95 % entro | parte del tracker az / po (p95) | parte geometrica az / po | distanza ArUco | esito |
|---|---|---|---|---|---|---|---|
| C1 stazionario r1 | 99,8 % | −0,13 / +0,33 mrad | 0,55 mrad | +0,42 / −0,36 (0,70) | −0,55 / +0,69 | 22,7 m | superato |
| C1 stazionario r2 | 75,0 % | −0,90 / +1,04 | 2,49 | −0,16 / +0,10 (1,21) | −0,75 / +0,93 | 23,5 m | non superato |
| C1 lento r2 (C2) | 50,8 % | −0,31 / +0,83 | 1,18 | +0,46 / −0,13 (0,79) | −0,77 / +0,96 | 23,4 m | non superato |
| C1 lento r1 (C2) | 73,7 % | −0,62 / +0,77 | 2,07 | +0,10 / −0,13 (0,90) | −0,72 / +0,90 | 23,2 m | non superato |

- **Segni e scala corretti**: nei due spezzoni in movimento (escursione 47–65 mrad) pendenza 0,98–1,00 e correlazione 1,000 su entrambi gli assi.
- **La parte del tracker è entro i limiti in tutti e 4**: il centro del box SiamFC sta sul punto medio dei marker con scarto medio ≤ 0,46 mrad per asse (2–11 px) e 95 % entro 0,70–1,21 mrad.
- **I mancati superamenti vengono tutti dalla parte geometrica**: i marker danno una distanza di 22,7–23,5 m, SiamFC usa 21 m; con il braccio di 25,6 cm della calibrazione in uso fanno circa −0,75 mrad in azimut e +0,93 in elevazione.
- **Chi ha ragione non si può dire da queste registrazioni**: in `meta.json` la distanza è il valore predefinito 21,0, non misurato. Il lato dei marker è 50–52 px, contro i 57 attesi per 5 cm a 21 m. O il drone era a circa 23 m (e allora la Z fissa sbaglia per quella posizione), oppure i marker sono più piccoli di 5 cm (circa 4,4 cm, e allora sbaglia il riferimento ArUco). La focale è coerente con B7, dove le distanze erano misurate: larghezza del box × distanza costante entro il 6 %, circa 0,25 m come il Mavic Mini.
- Per deciderlo bastano due misure sul supporto, anche prima del banco: il lato del quadrato nero dei marker e la distanza tra i centri dei due marker sull'asta (nelle immagini 390–405 px).
- Il punto di mira C-UASP (punto medio + 5 cm) cade 2,1 mrad sopra il punto medio.
- Nei due spezzoni in movimento entrambi i marker sono letti solo nel 51–74 % dei frame: il riferimento manca in parte.

### Validazione del simulatore ottico (richiesta dell'utente del 2026-11-27)

**Scopo.** Validare uno strumento interno di simulazione ottica, che genera immagini e video per dataset, facendo girare sui suoi video la pipeline SiamFC come sulle registrazioni IDS.

**Dati.** Primo video: Phantom 3 a 1 km su cielo nuvoloso, camera Silent Sentinel Jaegar MK4 (1/1,8", 1920x1080 Bayer, pixel 4 µm, obiettivo ideale 800 mm F7,4), traiettoria casuale di ±1 m in 60 s, senza turbolenza; 1800 frame 960x540 a 30 fps. Copiati in `datasets/sim_phantom3_1km/` (provenienza e hash in `datasets/MANIFEST.md`).

**Ground truth.** Camera e sfondo sono fermi, quindi il box del drone si ricava per differenza con lo sfondo mediano, in tutti i 1800 frame. Script `runs/sim_phantom3_1km/sim_gt.py`, uscite `gt.txt` e `gt_check.json`.
- Box di 41x21 px (larghezza 31–44): circa 41x21 cm a 1 km, coerente con un Phantom 3.
- Contro la traiettoria del simulatore: scala 0,0997 / 0,0999 px/mm contro 0,1001 attesi (800 mm, pixel 8 µm a 960 px), residui RMS 0,8 / 0,3 px, nessuno sfasamento tra frame e traiettoria.
- Velocità del drone: mediana 0,4 px/frame, massimo 1,1. Rumore temporale circa 1 livello di grigio (3 nelle zone più scure), correlazione tra pixel adiacenti 0,24.

**Risultato** (`tools/replay_siamfc_source.py --fx 100000 --target-range 1000 --fps 30`, impostazioni attuali; `runs/sim_phantom3_1km/replay.*`):
- aggancio al frame 4, poi tracking al 100 %, copertura 99,8 %, nessun frame pericoloso, nessuna perdita;
- errore del centro mediana 2,1 px (21 µrad, cioè 2 cm a 1 km), p90 3,6 px, massimo 4,9; IoU mediana 0,79;
- detector sul drone in tutte le 276 verifiche, score 0,75–0,87 (mediana 0,82); confidenza del tracker mediana 0,87.

**Lettura.** La pipeline funziona sui dati del simulatore, ma lo scenario è facile: camera e sfondo fermi, drone lento, nessuna turbolenza, buon contrasto, poco rumore. Gli score del detector sono più alti che sulle registrazioni IDS reali ben illuminate (0,70–0,76). Questo video dice che i dati simulati sono utilizzabili, non che sono realistici: per questo serve un confronto con una ripresa reale della stessa scena.

**Incoerenze tra il YAML e il video** (il YAML è stato salvato 50 minuti dopo il video):
- nel YAML la mesh del drone e lo sfondo sono disattivati;
- la turbolenza è attiva, mentre il video è "no turb";
- il sensore ha 480x270 pixel di calcolo, mentre i frame sono 960x540;
- il video è a 20 fps, mentre l'mp4 e la traiettoria sono a 30 Hz.

Da chiarire con l'autore del simulatore.

**Prossimo passo deciso dall'utente (2026-11-27): confronto reale contro simulato nella sala delle registrazioni IDS.**
- Si registrano la scena vuota (prima e dopo) e il Mavic fermo su un supporto, più un oggetto di dimensione nota nello stesso punto.
- Il simulatore inserisce il modello del Mavic nel video vuoto. Per il video reale la ground truth si ricava per differenza con la scena vuota.
- Rimandato perché la camera ha problemi. Comandi e accorgimenti nella risposta del 2026-11-27: PNG, distanza misurata, foto della scena.

**Secondo video: camera in movimento** (`datasets/sim_phantom3_1km_cdyn/`). Camera sul gimbal C-dynamics simulato, che segue il drone. Stessa traiettoria del drone, Phantom 3 a 1 km, 100 frame 960x540.
- **Durata.** Dal nome sono 50 s, quindi un frame ogni 0,5 s (2 fps); non è confermato e manca il file di progetto.
- **Moto della camera.** Traslazione pura nell'immagine, misurata con SIFT sullo sfondo: scala 1,000 ± 0,001, rotazione ≤ 0,03°, fino a 22 px per frame (mediana 8).
- **Drone nell'immagine.** Resta vicino al centro (474–524, 257–274 px) e cambia assetto. È illuminato dallo spot verde del laser, e accanto c'è un alone verde.
- **Fascia nera a destra** dal frame 60 circa, fino a 229 colonne: lo sfondo del simulatore finisce.
- **La luminosità del cielo cambia lungo la sequenza** (livello medio 122–149): lo stesso tratto di cielo ripreso in momenti diversi non combacia nemmeno con guadagno e offset (residuo 6,5 livelli di grigio).
- **Il moto del drone rispetto al cielo non torna con la traiettoria del CSV.** È di circa 545 px orizzontali, contro ±100 px attesi per ±1 m a 1 km; il fit con tempi incogniti dà un residuo di 130 px. Possibili cause: la camera trasla (parallasse tra drone a 1 km e sfondo a 1,5 km), oppure la traiettoria o i tempi sono diversi. Servono dal simulatore il moto della camera e gli istanti dei frame.

**Ground truth del secondo video.** La differenza con lo sfondo non funziona qui:
- la camera segue il drone, che per 25 frame resta sullo stesso tratto di cielo;
- il cielo preso da altri frame ha una luminosità diversa.

Si usa invece un filtro passa-alto (frame meno sfocatura gaussiana, σ 4 px) intorno alla posizione approssimata data dal detector, escludendo i pixel verdi del laser. Il box viene dal filtro, non dal detector.
- **Accordo.** Nella seconda metà della sequenza, dove la differenza con il mosaico dello sfondo funziona, i due metodi concordano entro 1,1 px di mediana (massimo 2,1). Il box del passa-alto è più largo di circa 1–1,5 px.
- **Frame da verificare in `review_labels`:** 0 (bordo di nuvola, box troppo alto), 21–23 e 41–42 (box più larghi della mediana).
- Script `sim_gt_moving.py` (registrazione e mosaico) e `sim_gt_highpass.py` in `runs/sim_phantom3_1km_cdyn/`; ground truth usata `gt_hp.txt`.

**Risultato** (impostazioni attuali; `replay_fps2.*` a 2 fps, il tempo dichiarato dal nome, e `replay_fps30.*` a 30 fps, cioè moto 15 volte più rapido):
- copertura 97 % e 96 % (tutti i frame tranne quelli prima dell'aggancio, al frame 3 e 4), nessun frame pericoloso, nessuna perdita;
- errore del centro mediana 1,8 e 1,6 px, massimo 6 px; IoU mediana 0,79 e 0,84;
- detector sul drone in tutte le verifiche, score 0,80–0,86;
- **confidenza del tracker più bassa che nel primo video**: mediana 0,51 contro 0,87, minimo 0,29, vicino alla soglia di perdita di 0,25. Il cambio di assetto del drone allontana l'aspetto dal modello iniziale; le verifiche del detector tengono il tracking.

**Limite.** A 2 fps la sequenza non rappresenta il funzionamento reale a 62,6 fps. Per un confronto significativo il simulatore dovrebbe generare almeno 30 fps, meglio 62,6.

**Terzo video: camera in movimento e turbolenza leggera** (2026-11-30, `datasets/sim_phantom3_1km_cdyn_turb/`). 4178 frame 960x540; nessun file di progetto né traiettoria, solo un CSV dei parametri in 3 istanti.
- **Frame rate non dichiarato.** Stimato intorno a 30 fps: la camera si sposta di 0,55 px per frame, contro 8,4 px ogni 0,5 s nel secondo video. Quindi circa 139 s.
- **Camera.** Spostamento di mediana 0,55 px per frame, massimo 2,1.
- **Drone.** Resta al centro (477–513, 260–275 px), si sposta di mediana 0,5 px per frame e cambia assetto; spot del laser sul drone.
- **Altri due aerei**, di circa 42x23 px come il drone, visibili dal frame 3785 circa alla fine.
- **Ground truth.** Filtro passa-alto con continuità, trovato in tutti i frame. Box di 43x31 px di mediana: un po' largo, ma centrato (controllo visivo). Script `sim_analyse_turb.py` in `runs/sim_phantom3_1km_cdyn_turb/`.
- **Detector su tutti i frame.** Score sul drone 0,79–0,86, mai mancato; **nessuna rilevazione sugli aerei, nemmeno a 0,10**.

**Risultato** (impostazioni attuali, 30 fps, `replay_fps30.*`):
- aggancio al frame 4, poi tracking al 100 %, copertura 99,9 %, nessun frame pericoloso (anche con gli aerei), nessuna perdita;
- errore del centro mediana 3,2 px (32 µrad, 3 cm a 1 km), p90 6,1, massimo 10; IoU mediana 0,60, più bassa anche perché il box vero è largo;
- confidenza del tracker minima 0,46, mediana 0,84.

**Scivolamento del box del tracker.** Nei frame 1000–3000 il box di SiamFC resta spostato a destra di 4–5 px, fino a 8–10 px, rispetto al centro vero (controllo visivo: è il tracker, non il box vero). Lo scarto medio è +2,9 px in x.
- Il detector, negli stessi frame, sbaglia il centro di 1,2 px di mediana, contro 3,3 del tracker.
- La verifica non corregge perché l'IoU tra box del tracker e box del detector resta sopra `CV_SIAMFC_REINIT_IOU` = 0,5: mediana 0,71, sotto 0,5 solo 2 volte su 636, una sola reinizializzazione.
- È lo stesso fenomeno di B1 r2 (box che scivola fino a circa 30 px). Conferma che una soglia di reinizializzazione più alta, o un criterio sul centro, va valutata. Non è proposta né applicata.

**Primo confronto reale contro simulato (2026-11-30)**, nella sala delle registrazioni IDS.
- **Reale.** `recordings/20261130_133118_drone_in_volo_ground_truth_valido_1`: Mavic Mini in volo stazionario a 21,31 m, 0 dB (temporaneo, giornata luminosa), JPEG, 3757 frame a 62,6 fps, 0 perdite. Scena vuota due minuti prima: `..._132954_sfondo_vuoto_6_finale__0db`.
- **Simulato.** `datasets/sim_mavic_21m_ids/`: modello di Mavic Mini a 21,48 m inserito su un frame della scena vuota, modello della camera IDS, obiettivo 47,9 mm, esposizione 10 ms; 300 frame 1280x962 a 30 fps.
- **Box vero del reale** per differenza con la scena vuota: luce stabile (guadagno 0,99–1,00, offset < 1 livello di grigio). Box di 266x59 px; le punte sfocate delle eliche restano in parte fuori. Script `real_gt_bgdiff.py` in `runs/sim_vs_real_mavic_21m/`.

| | reale 2040x1536 | reale ridotto a 1280x962 | simulato 1280x962 |
|---|---|---|---|
| Aggancio | frame 10 (0,16 s) | frame 9 | frame 147 (4,9 s) |
| Frame affidabili | 3747 / 3757 | 3748 / 3757 | 28 / 300, poi perso |
| Detector su tutti i frame (score del box migliore) | mediana 0,79, sopra 0,5 in 300/300 | mediana 0,79, 300/300 | **mediana 0,12, sopra 0,5 in 24/300, nessun box in 62/300** |
| Box del detector a 1280x962 | 174x45 px | | 127x35 px (−27 % / −22 %) |
| Errore del tracker sul box vero | mediana 6,2 px (0,26 mrad), max 10,2 px (0,43 mrad); scarto +5,1 px in x | | non misurato (nessun box vero) |

**Lettura.** Il simulato non riproduce il comportamento del reale: il detector non riconosce il drone simulato. L'aggancio arriva tardi e le verifiche successive falliscono, con perdita dopo 28 frame.

Differenze visibili:
- **Drone:** bianco saturo con ombre nere nette contro grigio con contrasto moderato; senza eliche contro eliche in rotazione sfocate; più piccolo del 22–27 %.
- **Sfondo:** contrasto molto più alto, p1–p99 11–249 contro 60–176 del reale.
- **Impostazioni:** posizione al centro dell'immagine contro (956, 548) px; risoluzione 1280x962 con griglia di calcolo del sensore 516x388; esposizione 10 ms contro 15.

Indicazioni per la prossima simulazione:
- stessa posizione, distanza e orientamento del drone reale; uscita a 2040x1536;
- esposizione 15 ms e guadagno 0 dB;
- sfondo che resti uguale al frame vuoto reale, a parte il rumore;
- drone con eliche e luminosità tarata sul drone reale;
- box vero esportato dal simulatore.

**Dimensione misurata sull'immagine** (non sui box del detector), alla scala del simulatore (1 px ≈ 1 mm a 21,3 m):
- reale: 266x59 px, con le eliche in rotazione; le punte sfumate restano in parte fuori;
- simulato: 200x48 px, cioè 202x48 mm, la larghezza del Mavic Mini aperto **senza eliche** (con le eliche 290 mm).

La differenza in larghezza (−25 %) viene dalle eliche mancanti. In altezza (−19 %) pesano le eliche sopra i bracci e forse l'angolo di vista della mesh.

**Traiettorie per il simulatore** (richiesta dell'utente, 2026-11-30): `runs/sim_vs_real_mavic_21m/traiettorie/`.
- Due CSV, uno per il volo stazionario (`valido_1`) e uno per il drone in movimento, con t, x, y, z in mm per l'oggetto "mavic mini 3 step (2)". Formato dei CSV di traiettoria del simulatore; più i file `_dettagli.csv` e `LEGGIMI.txt`.
- **Metodo.** Box vero per differenza con la scena vuota, riproiettato con il modello di camera del simulatore (sensore a 47,995 mm, pixel 2,25 µm, asse al centro del sensore, ROI a offset (8, 8)): il drone simulato cade sugli stessi pixel. z costante a 21,31 m.
- **Fuori dai file.** L'assetto (nel video in movimento il drone si inclina) e la profondità, che non si misura in modo affidabile con una camera sola.
- **Origine della mesh.** Nella simulazione il centro del drone visibile cadeva a (+9, −5) px dall'asse con il drone in (0, 0): la mesh ha l'origine spostata.
- Script `make_sim_trajectory.py` in `runs/sim_vs_real_mavic_21m/`.

**Seconda simulazione, "realistica"** (2026-11-30 sera, `datasets/sim_mavic_21m_ids_v2/`): contrasto corretto e drone posizionato con il CSV del volo stazionario; 150 frame 1280x962 a 30 fps (5 s). Confronto sugli stessi istanti dei primi 5 s (griglia a 30 fps); script `compare_sim_real.py`, risultati `compare_5s.json`, replay `real_5s.*`, `sim_v1_5s.*`, `sim_v2.*`.

| primi 5 s | reale | sim v1 | sim v2 |
|---|---|---|---|
| Aggancio | frame 10 (0,16 s) | frame 18 (0,6 s) | frame 4 (0,13 s) |
| Frame affidabili | 303 / 313 | 27 / 150, poi perso | 146 / 150 |
| Detector, box migliore su 150 frame | mediana 0,79 (p10 0,78), 150 sopra 0,5 | mediana 0,12, 19 sopra 0,5, 33 senza box | mediana 0,73 (p10 0,65), 150 sopra 0,5 |
| Confidenza del tracker | 0,98–1,00 | 0,80–0,97 (solo 27 frame) | 0,95–0,99 |
| Drone (px della ROI reale) | 266x59 | 200x48 | 198x50 |
| Fondo vicino al drone / drone p5–p95 | 106 / 30–144 | — | 140 / 20–171 |
| Centro del drone meno centro reale, allo stesso istante | — | circa 230 px (posizione diversa) | −7,8 / +2,4 px (mediana) |

**Lettura.** La seconda simulazione riproduce il comportamento del reale: aggancio immediato, tracking continuo, detector sopra 0,5 in tutti i frame, confidenza alta. Restano differenze misurabili:
- score del detector un po' più basso (0,73 contro 0,79);
- drone ancora senza eliche (−25 % in larghezza);
- sfondo più chiaro del 32 % (140 contro 106) e drone un po' più contrastato;
- centro spostato di circa 8 px a sinistra, cioè 8 mm.

**Terza iterazione: repliche di 60 s dei due video con drone** (2026-12-01, `datasets/sim_mavic_21m_stazionario_v3/` e `..._movimento_v3/`, dai CSV di traiettoria). Confronto sugli stessi istanti (griglia a 30 fps, 1800 istanti):
- script `compare_v3.py`, risultati `compare_v3.json`;
- replay `sim_v3_*.csv`;
- video affiancati `confronto_v3_*_60s.mp4`.

| | stazionario reale | stazionario sim | movimento reale | movimento sim |
|---|---|---|---|---|
| Frame affidabili su 1800 | 1795 | 1796 | 1795 | 1796 |
| Detector, box migliore: mediana / p10 | 0,79 / 0,77 | 0,71 / 0,65 | 0,78 / 0,75 | 0,68 / 0,50 |
| Detector sotto 0,5 | 0 | 0 | 27 | **175** |
| Confidenza SiamFC: mediana / minimo | 1,00 / 0,96 | 1,00 / 0,94 | 0,87 / 0,40 | 0,83 / 0,48 |
| Centro SiamFC meno box vero reale: mediana (p90) | 6,2 (8,0) px | 10,0 (11,6) px | 8,5 (19,1) px | 12,6 (20,3) px |

**Lettura.** Le repliche riproducono bene il comportamento del sistema: stesso aggancio, stessa continuità, confidenza simile, anche il calo di confidenza durante il movimento. Resta un detector più basso di circa 0,08–0,10. In movimento la differenza cresce: 175 istanti sotto 0,5 contro 27, concentrati tra 20 e 60 s. Probabile causa: senza eliche e con il drone inclinato, la sagoma simulata si allontana di più da quella reale. Il centro simulato resta spostato di circa (−8, +4..+10) px, e lo scarto cresce verso la fine del video in movimento (mediana 19 px a 50–60 s).

Il simulatore usa un obiettivo da 47,9 mm, "tarato sulla misura": fx ≈ 21 300 px. Con questa focale un marker da 5 cm a 21 m misura circa 51 px, come i 50–52 px misurati in V7 (dato utile per la domanda aperta di V7; la calibrazione in uso non cambia).

### V7 — Prima prova dal vivo, motori spenti (2026-12-01)

`cuasp.py` con la camera IDS, camera ferma, drone in movimento nell'inquadratura, motori disabilitati. Registro per frame: `runs/live/cuasp_20261201_164716.csv`; riepilogo `..._summary.json` e grafico `..._timeline.png`, fatti con `runs/live/analyse_live.py`.

**Comportamento del sistema**
- 108 s di prova.
- **Aggancio:** primo a 16,8 s (prima della comparsa del drone il detector non ha dato agganci).
- **Due uscite dal campo**, a 40,2 s dal bordo sinistro (u = 53 px) e a 68,6 s dal bordo destro (u = 2030 px):
  - "perso" dopo 5 frame;
  - "cerca" dopo 1 s;
  - nuovo aggancio in 2,7 e 2,6 s;
  - nessun campione valido per i motori mentre il drone era perso.
- **Durante il tracking:** confidenza mediana 0,96; verifiche del detector 396/398 con box, score mediano 0,78 (p5 0,70).
- **Segni coerenti:** correlazione +1,00 tra u e d_az, −1,00 tra v e d_po. Escursione −53..+29 mrad in azimut, −24..+25 mrad in elevazione.
- Nessun aggancio su altri oggetti.

**Frame elaborati: 53 al secondo invece di 62,6.** Il 14–18 % dei frame della camera viene saltato in modo uniforme, anche senza drone, quando il tracker non lavora.
- **Causa misurata.** Il ciclo di lavoro della camera (`CameraAPI._worker_loop` in `camera.py`, copia di C-UASP) attende con `Event.wait(timeout)`, che su questo PC dura 17 ms di mediana (p90 26 ms) quando gliene si chiedono 14,3. `time.sleep` invece ne dura 14,8 (p90 15,1). La sorgente prende solo l'ultimo frame, quindi quelli arrivati nel frattempo si saltano.
- **Effetto.** Comandi motore comunque ≤ 50 Hz, ma fino a 16 ms di età in più sui frame saltati.
- **Correzione applicata il 2026-12-01** (decisione dell'utente): attesa con `time.sleep`; `PROVENANCE.md`, cambiamento 7.
  - Ciclo verificato a 70,0 iterazioni/s con una sorgente finta.
  - Test `tests/test_camera_worker_timing.py`; suite 333 passati + 1 fallimento noto.
  - Da confermare con la camera nella prossima prova: i frame saltati nel registro dovrebbero scendere verso 0.

Altri dati: tempo del detector 47 ms di mediana (29 ms nella misura V5), tracker 8,5 ms (p99 27). Probabile contesa della GPU con il processo dell'altro account (4,2 GB occupati).

Dopo la prova, su richiesta dell'utente, `CV_CUAS_DEBUG_DRAW_HZ` è passato da 2 a 10. Il registro della prossima prova dirà se costa frame elaborati.

**Seconda e terza prova dal vivo** (2026-12-01, con `time.sleep` nel ciclo della camera e la finestra a 10 Hz): `runs/live/cuasp_20261201_165624.*` (182 s) e `..._170000.*` (212 s). `..._165608` è un avvio di 4 s senza drone.

| | prova 1 (16:47) | prova 2 (16:56) | prova 3 (17:00) |
|---|---|---|---|
| Frame elaborati al secondo | 53,0 | 59,0 | 59,2 |
| Frame saltati: mentre cerca / mentre segue | 14,6 / 15,3 % | 3,6 / 5,9 % | 4,1 / 5,5 % |
| Perdite (di cui con il box oltre il bordo) | 2 (2) | 12 (12) | 9 (8) |
| Confidenza di SiamFC durante il tracking: mediana / p5 | 0,96 / 0,61 | 0,87 / 0,45 | 0,98 / 0,68 |
| Verifiche del detector con box, score mediano | 396/398, 0,78 | 650/655, 0,77 | 704/716, 0,78 |
| Tempo del detector (mediana) | 47 ms | 47 ms | 46 ms |

- **Correzione del ciclo confermata:** frame saltati dal 15 % al 4–6 %. Il resto viene dai picchi del tracker (p99 28–31 ms) e dalle rilevazioni, più forse la finestra a 10 Hz. Si potrebbe isolare con una prova a 2 Hz.
- **Perdite:** 20 su 21 avvengono con il box già oltre il bordo, cioè il drone che esce dall'inquadratura. Poi "cerca" e nuovo aggancio, a volte in meno di 1 s, con le verifiche che confermano il drone.
  - Le tre transizioni dirette da "perso" a "segue", con salti di 220–510 px, sono nuovi agganci del detector (score 0,65–0,74) su un drone rientrato da un altro punto. Le verifiche seguenti sono a 0,7–0,8, centrate sul tracker.
- **Unica perdita in mezzo all'inquadratura** (prova 3, 165,4 s, 267 px dal bordo): drone molto veloce, circa 33 px per frame, cioè circa 2000 px/s. La confidenza era alta (0,93–1,00), ma le verifiche del detector sono fallite (0,41, poi nessun box); probabile sfocatura da movimento a 15 ms di esposizione. Nuovo aggancio dopo 1,4 s. Comportamento sicuro: nessun campione valido mentre il drone era perso.
- **Segni** sempre coerenti (correlazione ±1,00). Escursione fino a −54..+29 mrad in azimut e −29..+33 mrad in elevazione.

### V8 — Banco con motori accesi (2026-12-02)

`cuasp.py` con la camera IDS sul puntatore e i motori PCMM/KAS abilitati, drone pilotato a mano a circa 21 m. Registri per frame in `runs/live/cuasp_20261202_*.csv` (con `.json` delle impostazioni e video della finestra di debug). Analisi con `runs/live/compare_gains.py` (metriche) e `runs/live/plot_gains.py` (grafici).

**Impostazioni temporanee** in `settings.py`, marcate `V8 TEMPORARY`:
- `CV_CUAS_PBVS_MAX_ERROR_DEG = 1.0` (nominale 30): autorità ridotta per la prova;
- `CV_CUAS_PBVS_GAIN`: 0,3 → 1,0 → 0,6 → (driver cambiati) 0,6 → 1,0 → 0,75, sempre su richiesta dell'utente; nominale 1,0;
- `CV_CUAS_ENABLE_MOTOR_COMMANDS`: 1 durante le prove, **riportato a 0 il 2026-12-03** con V8 in pausa.

A fine V8 vanno decisi con l'utente il guadagno e il limite definitivi.

**Prime due prove: motori disabilitati da soli** (`..._115945`, `..._120259`).
- L'encoder polare leggeva circa 180,5°, fuori dal limite software ±19,5° di `motors.py`.
- Ogni comando `abs` (encoder + errore) veniva tagliato a 19,5°, cioè una richiesta di circa −161°, e KAS ha disabilitato gli assi senza errori visibili.
- Con gli assi dentro i limiti le prove sono andate bene.
- **Proposta di sicurezza, non approvata:** non avviare, e non inviare `abs`, se un encoder è fuori dai limiti, invece di tagliare il comando verso il limite.

**Confronto dei guadagni, prima e dopo il cambio dei parametri dei driver KAS** fatto dall'utente nel pomeriggio. I parametri cambiati non sono documentati qui: da chiedere. Risultati in `runs/live/compare_gains_20261202_all.json`, `v8_gains_drivers_20261202_steps.png` e `..._timelines.png`. Il primo confronto, solo prima del cambio, è in `compare_gains_20261202.json` e `v8_gains_{steps,timelines}_20261202.png`.

| | 0,3 prima (`151618`, `152021`) | 0,6 prima (`154026`) | 1,0 prima (`153821`) | 0,6 dopo (`175807`) | 0,75 dopo (`180327`) | 1,0 dopo (`180133`) |
|---|---|---|---|---|---|---|
| Durata / in tracking (s) | 137 / 70 | 152 / 136 | 76 / 60 | 127 / 90 | 129 / 122 | 61 / 54 |
| Errore radiale: mediana / p95 (mrad) | 4,0–4,2 / 18 | 2,5 / 12,5 | 2,1 / 8,7 | 3,2 / 18,4 | 2,3 / 16,1 | 4,2 / 15,1 |
| Frame entro 1,5 mrad | 27–29 % | 36 % | 22 % | 27 % | 39 % | 20 % |
| Agganci con errore iniziale ≥ 10 mrad: sovraelongazione in azimut | 20–22 % | 48–84 % | 56 % | 28–32 % | 44–90 % | 59 % |
| Agganci: tempo per restare sotto 1 mrad | 2,5–3,3 s | 3,6–8,6 s | 5,9 s | 2,1–2,3 s | 2,5–10,1 s | mai (24 s) |
| Parte veloce dell'errore, azimut: picco-picco su 1 s, mediana / p90 (mrad) | 0,5–0,8 / 3,2–3,5 | 3,4 / 13,7 | 1,6 / 13,3 | 1,1 / 22,0 | 2,6 / 11,9 | 7,1 / 26,0 |
| Idem, polare | 0,2–0,6 / 1,7–3,9 | 2,0 / 3,5 | **6,3 / 7,6** | 2,6 / 9,4 | 1,9 / 14,5 | **5,7 / 21,5** |
| Comandi al limite di 1° | 0 | 0,5 % | 1,5 % | 1,7 % | 2,2 % | 3,0 % |
| Perdite (a metà inquadratura) | 2 (1) | 3 (1) | 1 (1) | 5 (5) | 6 (6) | 1 (1) |
| Comandi accodati durante le perdite | 0 | 0 | 0 | 0 | 0 | 0 |

"Parte veloce" è l'errore meno la sua mediana mobile su 2 s, dai 3 s dopo ogni aggancio. Toglie il ritardo dovuto al moto lento del drone e lascia oscillazioni e movimenti rapidi. Frequenza dominante circa 1 Hz in tutte le prove.

**Lettura**
- **Il cambio dei driver non ha tolto l'oscillazione; a guadagno 1,0 l'ha peggiorata.**
  - Prima: ciclo limite regolare sul solo asse polare, circa 1 Hz e ±3 mrad.
  - Dopo: oscillazioni intermittenti più ampie su entrambi gli assi (p90 21–26 mrad picco-picco), e l'errore non resta mai sotto 1 mrad.
- **A 0,6 gli agganci sono migliorati:** sovraelongazione 28–32 % contro 48–84 % e assestamento in circa 2,2 s contro 3,6–8,6 s. Ma sull'asse polare compaiono raffiche di oscillazione fino a ±20 mrad, prima assenti (p90 9,4 contro 3,5). Hanno forma smorzata e partono da movimenti del drone: l'anello polare sembra meno smorzato.
- **0,75 dà la miglior quota di frame entro 1,5 mrad (39 %)**, ma con sovraelongazioni alte e le stesse raffiche polari.
- **0,3 resta il più calmo**, ma con ritardo fino a 19 mrad quando il drone si muove.
- **Ritardo puro di circa 0,3 s** visibile a ogni aggancio, in tutte le prove.
- **Cautela:** il drone era pilotato a mano e in modo diverso in ogni prova, quindi le metriche di errore contengono anche il moto del drone. I confronti più solidi sono gli agganci e la presenza o meno di oscillazioni a drone fermo. Per un confronto pulito servirebbe lo stesso schema di volo per ogni guadagno, per esempio volo stazionario più spostamenti a gradino.

**Perdite dopo il cambio dei driver.** Tutte sicure: nessun comando accodato e nuovo aggancio confermato dal detector.
- `175807` (0,6): 5 perdite per verifica del detector fallita due volte di seguito (nessun box), con la confidenza di SiamFC alta (0,57–0,96). Avvengono con il drone che si muove veloce nell'immagine, 640–1400 px/s, durante le oscillazioni del puntatore. Probabile sfocatura da movimento con 15 ms di esposizione. Nuovo aggancio in 0,3–4,3 s.
- `180327` (0,75): 4 perdite su 6 per confidenza di SiamFC sotto 0,25 per 5 frame, mentre il detector vedeva ancora il drone (0,66–0,79). Le altre 2 sono verifiche fallite. Nuovo aggancio in 0,18–0,67 s.
- `180133` (1,0): 1 perdita per confidenza (0,17), nuovo aggancio in 0,18 s.

**Da decidere con l'utente**
- Quali parametri dei driver KAS sono stati cambiati, e se tornare a quelli di prima.
- Il guadagno definitivo. Idea, non proposta né approvata: guadagni separati per asse.
- Il limite `CV_CUAS_PBVS_MAX_ERROR_DEG`.
- La proposta di sicurezza sugli encoder fuori dai limiti.

### V4b — Ricerca degli iperparametri del tracker

**Perché.** Il paper CFNet (App. F) mostra che gli iperparametri del tracker incidono molto. Li sceglie con una random search di 300 combinazioni su un validation set separato dal test. I valori della Tab. 2 sono tarati su sequenze generiche (VOT/Temple-Color) con la rete RGB; il nostro dominio è diverso: droni piccoli su cielo, teleobiettivo, grigio, 50–70 fps.

**Cosa si cerca.** Solo i parametri dell'algoritmo, senza riaddestrare la rete. Campionamento uniforme intorno ai valori del paper:

| Parametro | Paper (Tab. 2) | Intervallo |
|---|---|---|
| `scale_step` | 1.0470 | 1.02 – 1.07 |
| `scale_penalty` | 0.9825 | 0.960 – 0.995 |
| `scale_lr` | 0.68 | 0.40 – 0.80 |
| `w_influence` | 0.175 | 0.10 – 0.35 |
| `z_lr` | 0.0102 | 0.000 – 0.020 |

`num_scale` = 3 e `response_up` = 8 restano fissi.

**Dati.**
- Taratura: Anti-UAV300 train + val (227 video, in grigio).
- Test held-out: Anti-UAV300 test (91 video) e DUT tracking (20 video), usati una sola volta.
- Conferma: sequenze IDS.
- Attenzione: Anti-UAV300 è a 20 fps contro i 50–70 della IDS. I parametri vanno riconfermati sulle sequenze IDS.

**Protocollo (paper §4.1).**
- 3 partenze equispaziate per sequenza.
- Quando l'IoU scende a 0 il tracker si ferma e i frame restanti contano 0.
- I frame con `exist = 0` sono esclusi dall'IoU.
- Metrica principale: overlap medio (AUC). Metriche secondarie: precisione a 20 px, errore in mrad, numero di perdite.
- Inizializzazione dal groundtruth.

**Strategia.**
1. 300 configurazioni su circa 40 video, una partenza. Sulla 5060 Laptop la stima è di circa 20 ore con un processo (circa 7 ms per frame, decodifica inclusa); più processi in parallelo possono aiutare perché SiamFC non satura la GPU. Il passo 2 aggiunge circa 8 ore. Stime da confermare con il run pilota.
2. Le 10 migliori sul set completo, con 3 partenze.
3. Prima di tutto, un run pilota di 5 configurazioni per misurare i tempi.

**Implementazione.**
- `tools/tune_hyperparams.py`: seed fisso; CSV aggiunto riga per riga, così il run è riprendibile; output `best_params.json` con parametri, metriche, seed, hash dei pesi e lista dei video.
- Metriche in un modulo condiviso con `eval_sequence.py`, con i relativi test.
- `CV_SIAMFC_PARAMS`: il default resta `paper` finché V4b non è superata.

**Dipendenze.** Dopo V3; prima della taratura delle soglie di perdita e confidenza.

### Test previsti

- ✅ `test_siamfc_geometry.py`, `test_siamfc_convert.py`, `test_siamfc_tracker_synthetic.py`, `test_siamfc_crop_device.py`.
- ⏳ `test_siamfc_source_adapter.py`: producer, tracker e detector simulati per verificare la macchina a stati SEARCHING/TRACKING/LOST, `reliable` e reason; un pixel sull'asse laser proiettato deve dare `d_az ≈ d_po ≈ 0` a Z fissa.
- ⏳ Estensioni di `test_camera_config_routing.py` (`ids_siamfc` → nuovo adapter) e di `test_settings_validate.py`.
- ⏳ E2E: `CameraAPI` siamfc simulata → `cuasp.main()` → `FakePCMMServer`.

## Rischi e punti aperti

- **Focale** (ereditato da C-UASP). L'ambiguità del 27 % è risolta dalla prova del 2026-11-16: la camera consegna 2040x1536, la stessa risoluzione delle calibrazioni, e il runtime riscala K con le dimensioni reali, quindi con fattore 1. Decisione dell'utente (2026-11-16): si tiene l'override `calibration_legacy_20260921_x_test.yaml` (fx 24 119, cx 1140) e non il più recente `calibration.yaml` (fx 21 062, cx 697), accettando le incoerenze:
  - con pixel da 2,25 µm le fx corrispondono a 47–54 mm di focale, mentre i YAML indicano un obiettivo da 16 mm;
  - la calibrazione vale solo con il ROI 2040x1536 a offset (8, 8) salvato in `UserSet1`, perché il runtime non imposta gli offset.

  V7 confronterà comunque gli angoli con il riferimento ArUco.
- **Esposizione e frame rate** (misurati il 2026-11-16). All'inizio 43,2 fps, limitati da `DeviceLinkThroughputLimit` = 162 MB/s salvato nella camera. Con 300 MB/s la camera concede 47,7 fps a 20 ms, 62,6 a 15 ms, 67,9 a 12 ms o meno; i 70 Hz non sono raggiungibili con questo ROI.

  **Decisione dell'utente (2026-11-16): 15 ms**, con il runtime che imposta la banda a 300 MB/s (`CV_IDS_LINK_THROUGHPUT_LIMIT_BPS`). Verificato: 62,6 fps, 0 perdite. Le immagini sono il 25 % più scure che a 20 ms; a 21 m il mosso è di circa 15–17 px per ogni m/s di moto laterale del drone.
- **Unità del guadagno**: corretto il 2026-11-16 (`camera.py`, `_set_gain_db()`). Il valore in dB viene convertito nel fattore lineare della camera (1,0–15,85); un valore fuori range fa fallire l'avvio della camera. Per tornare alla luminosità dei 20 ms bastano +2,5 dB.
- **Moto relativo e gimbal**: SiamFC tollera uno spostamento di circa la dimensione del bersaglio per frame, cioè circa L/D rad per frame (drone di 35 cm a 50 fps: circa 10°/s a 100 m, circa 2°/s a 500 m). Un `abs_rotate` ampio, per esempio al riaggancio con il clamp a 30°, fa uscire il target dalla regione di ricerca. Vedi P3.
- **Grigio contro RGB**: mitigato dalla rete addestrata in grigio. La perdita va misurata in V3/V4.
- **Target piccoli e grandi**: sotto circa 16 px (indicativo; un drone di 35 cm ci arriva a circa 460–585 m) degradano tracker e detector. Sopra circa 400 px la latenza cresce, problema mitigato dalla copia in uint8.
- **Z fissa**: errore di parallasse ≈ |t_lc|·|1/Z_vera − 1/Z_fissa| rad. Va documentato e loggato; serve un hook per una futura Z da sensore esterno.
- **Memoria in training su Windows**: i worker del dataloader impegnano circa 1.7 GB di memoria virtuale ciascuno e la validazione ne usa il doppio. Usare `--workers 2`.
- **Risoluzione dell'orologio su Windows** (trovato il 2026-11-06): con Python 3.12 `time.monotonic()` usa `GetTickCount64()` e avanza a scatti di 16 ms, più di un frame a 70 Hz (14.3 ms). C-UASP usa `monotonic_ns` per età e freschezza dei campioni, e `test_read_candidate_reuses_cached_result_for_unchanged_sequence` fallisce a intermittenza. Da Python 3.13 l'orologio è `QueryPerformanceCounter()` (0.1 µs). Ogni macchina che esegue il runtime deve usare Python ≥ 3.13.
- **Sicurezza**: nessun cambio a limiti, KAS o dispatcher. Le prove al banco partono sempre con i motori disabilitati.
- **Piano B, fine-tuning di SiamFC**: se V4/V4b non bastano, fine-tuning dei pesi sui video di droni (ricetta in App. A del paper: SGD, batch 8, coppie a distanza massima di 100 frame, loss logistica). Richiede un training PyTorch da scrivere: in repo ci sono solo il training MATLAB della rete del 2016 e un convertitore che fonde le BN.

## Proposte dalla revisione del paper CFNet (2026-11-06), non ancora approvate

L'utente ha approvato solo V4b. Le seguenti restano proposte: chiedere prima di applicarle.

- **P1 — Criterio V3**: usare i valori di Baseline-conv5 (Tab. 1) invece di SiamFC-3s: OTB-2013 61.8 OPE / 64.0 TRE, OTB-100 58.8 OPE / 61.6 TRE. Per la rete grigia il paper non ha valori di riferimento: si misura lo scarto rispetto alla RGB.
- **P2 — V2 non indipendente**: segnalarlo esplicitamente nel README.
- **P3 — Compensazione del moto del gimbal come requisito dell'adapter**: predizione dello spostamento dagli encoder oppure ripartenza del detector durante gli spostamenti ampi.
- **P4 — Confidenza `sigmoid(picco)`**: la rete è addestrata con loss logistica e lo score dopo `fin_adjust_bn` ne è l'ingresso, quindi `sigmoid(picco)` più APCE è una misura più fondata del rapporto con il picco iniziale, che deriva con l'aggiornamento del template.
- Nota: il template update va lasciato attivo. La Fig. 4 del paper mostra che aiuta sempre; `zLR = 0` è solo un dato di latenza.

## Proposta P5 — Normalizzazione della luminosità prima del detector (2026-11-17), da valutare in seguito

Non approvata: decisione dell'utente rimandata. Per ora il rimedio è il guadagno della camera a +6 dB (`CV_IDS_GAIN_DB`, 2026-11-17). Le registrazioni restano valide in ogni caso, perché la normalizzazione si applica a valle e si valuta offline su qualsiasi registrazione.

**Motivazione** (punto 4b, blocco B): a 0 dB, con cielo nuvoloso, il detector perde il drone scuro davanti a sfondi scuri. Il guadagno fisso funziona con questa luce, ma con il sole schiarirebbe molto la scena. La normalizzazione invece si adatta alla luce.

**Progetto:**
- Dove: solo sull'immagine che va al detector, nel thread del detector (`UltralyticsDroneDetector.detect()`).
  - SiamFC continua a ricevere il frame originale: una luminosità che cambia durante il tracking non corrisponderebbe più al template preso all'aggancio.
  - Geometria, freschezza, clamp e stop su perdita restano invariati.
- Cosa: guadagno digitale globale per frame, applicato con una tabella di 256 valori (`cv2.LUT`, circa 1 ms su 2040x1536).
  - g = minimo fra: livello obiettivo / media (obiettivo: la luminosità tipica del dataset di training, da misurare); 250 / p99,5, per non saturare; un massimo fisso, ad esempio ×4.
  - Statistiche calcolate su una griglia sottocampionata.
  - **g ≥ 1**: l'immagine non viene mai scurita, quindi con scena chiara il comportamento resta quello attuale.
- Senza memoria tra frame, quindi il replay è riproducibile.
- Nuove impostazioni `CV_DETECTOR_NORMALIZE` (spenta di default finché non è validata), `CV_DETECTOR_NORM_TARGET`, `CV_DETECTOR_NORM_MAX_GAIN`, con controlli in `validate()`.
- Guadagno applicato registrato nel debug e nei CSV del replay; test unitari; documentazione in `PROVENANCE.md` e README.
- Limite: il guadagno globale aiuta poco se il frame è quasi tutto chiaro con una zona molto scura dietro il drone. Variante locale (CLAHE) solo come seconda opzione: altera l'immagine in modi non visti in training e amplifica il rumore.
- Si può combinare con un guadagno della camera moderato, e con un nuovo training del detector che includa frame IDS etichettati (soluzione di fondo al divario di dominio).

**Validazione** (quasi tutta offline, con un'opzione di `replay_siamfc_source.py`):
1. Scena vuota, tutti i 12 spezzoni del blocco A. Requisito: come oggi, zero agganci e zero frame affidabili. Caso critico: A10 a luci spente (riceve il guadagno più alto).
2. Blocco B a 0 dB, tutti gli spezzoni:
   - gli sfondi scuri (B2 r2/r4, B3 r2, B6 r2–r4) devono avvicinarsi ai risultati a +6 dB;
   - gli spezzoni già buoni (B1, B2 r1/r3, B6 r1, B7) non devono peggiorare;
   - controllo visivo dei casi dubbi, per escludere falsi bersagli.
3. Spezzoni a +6 dB con la normalizzazione: guadagno digitale vicino a 1, nessun effetto negativo.
4. Non regressione sui video DUT con le annotazioni (`--gt`): i bersagli sbagliati non devono aumentare e la copertura non deve calare.
5. Latenza (come in V5): `read_candidate` invariato; detector circa +1–2 ms.
6. Dal vivo in V7, al banco con motori spenti, con il guadagno applicato visibile nel debug.

Per numeri solidi nei tratti senza tracking servono etichette su un campione di frame, pre-generate e corrette dall'utente (già previste per V4). Stima: 1–2 ore di implementazione e test, 1–1,5 ore di calcolo in background.

## Proposta P6 — Isteresi sulla ripresa spontanea del tracker (2026-11-18): ✅ applicata il 2026-11-19 (bordo 8 px, `recover_conf` 0,35)

**Problema** (V4, misura di partenza). Dopo una perdita per confidenza bassa (`lost` recuperabile), `TrackingSession` torna in `tracking` da sola se la confidenza resta ≥ `lost_conf` (0,25) per `lost_frames` (5) frame. Entrata e uscita da `lost` usano la stessa soglia. Nelle 29 registrazioni:
- 9 riprese vere del tracker, cioè senza nuova inizializzazione e con il box continuo: 7 buone, con confidenza 0,27–0,5; 2 sbagliate, a 0,26–0,27, che sono i due episodi pericolosi della misura (B3 r2 bersaglio sbagliato per 0,30 s, B4 r1 drone assente per 0,42 s);
- nella replica di ieri un terzo caso uguale (B6, 0,29–0,30, 26 frame).

Due casi su tre seguono un'uscita del drone dal bordo: il centro del box è rimasto nel frame, quindi la perdita è stata giudicata recuperabile, ma il box sporgeva dal bordo. Il terzo è un drone veloce che si allontana: il box resta sul bordo porta/parete.

**Proposta** (due parti indipendenti, valori di default = comportamento attuale finché non approvate):
1. `recover_conf` in `SessionConfig`: la ripresa da `lost` richiede confidenza ≥ `recover_conf` (≥ `lost_conf`). Candidati da misurare: 0,35, 0,4 e 0,5.
2. Nessuna ripresa spontanea se il box tracciato sporge dal frame, o è entro pochi px dal bordo: il drone può essere uscito, e solo una rilevazione confermata riparte.

**Effetto atteso**: i tre episodi spariscono. Il costo stimato va da 4 a 6 riprese buone che diventano riagganci del detector, circa 0,4–0,6 s di copertura ciascuna.

**Validazione**:
- replay delle 29 registrazioni, più la scena vuota se cambia l'aggancio (con queste modifiche non dovrebbe cambiare);
- confronto con `v4_report.py`: episodi pericolosi azzerati, copertura entro la variabilità (circa 1 punto per scenario);
- test unitari in `test_siamfc_source_adapter.py`.

È un cambiamento di comportamento di `siamfc_source.py`, codice nuovo e non copiato da C-UASP: se approvato, va documentato nel README.

**Stato (2026-11-18).** L'utente ha approvato l'implementazione e la misura; i valori li sceglie dopo la misura.
- **Implementazione**: `SessionConfig.recover_conf` / `recover_edge_px` in `siamfc_source.py`, impostazioni `CV_SIAMFC_RECOVER_CONF = 0.25` e `CV_SIAMFC_RECOVER_EDGE_PX = None` in `settings.py` (valori che riproducono il comportamento attuale), mappa in `cuasp.py`, validazione in `settings.validate()` e `SessionConfig.validate()`.
  - Con `recover_edge_px` impostato, una perdita per confidenza con il box a meno di quei px dal bordo non è recuperabile (contatore `lost_at_edge`), e i frame di ripresa devono essere lontani dal bordo.
- **Test**: 4 in `test_siamfc_source_adapter.py` (isteresi, perdita al bordo, ripresa lontano dal bordo, default e validazione), 8 casi in `test_settings_validate.py`. Suite: 320 passati + 1 fallimento noto. Prova breve del replay: le impostazioni passate con `--siamfc` arrivano alla sessione.
- **Misura fatta il 2026-11-19** (4 varianti × 29 registrazioni in tempo reale, 2 ore; `runs/v4_p6_edge8`, `..._edge8_rc035`, `..._edge8_rc040`, `..._edge8_rc050`; script, confronto ed episodi in `runs/v4_p6/`: `run_p6.sh`, `compare_p6.py`, `episodes.py`, `compare.txt`). La scena vuota non serve: la ripresa avviene solo da `lost`, che senza aggancio non si verifica.

  | | copertura | bersaglio sbagliato (frame) | drone assente, non dopo un'uscita | episodio pericoloso più lungo | riprese spontanee |
  |---|---|---|---|---|---|
  | partenza | 85,3 % | 29 | 27 | 0,42 s | 11 |
  | bordo 8 px | 85,2 % | 67 | 0 | 0,32 s | 5 |
  | bordo 8 px + 0,35 | 85,1 % | 29 | 0 | 0,30 s | 1 |
  | bordo 8 px + 0,4 | 85,2 % | 28 | 0 | 0,30 s | 0 |
  | bordo 8 px + 0,5 | 84,9 % | 29 | 0 | 0,32 s | 0 |

  - **Regola del bordo**: elimina l'episodio più lungo della partenza (B4 r1, drone assente per 0,42 s, ripresa a 0,26 dopo l'uscita). Costo: 4 riprese buone vicino al bordo diventano riagganci del detector, quindi −2,7 punti di copertura su B4 r1, −1,5 su B6 r1, −1,3 su B3 r3, −0,1 in totale; uguale nelle 4 varianti, quindi è un effetto vero. 11 perdite al bordo (`lost_at_edge`).
  - **Soglia di ripresa**: le riprese sbagliate osservate hanno confidenza 0,25–0,27 (B3 r2, B4 r1 e, nella variante con il solo bordo, B6 6 dB r3 con 18 frame sul bersaglio sbagliato). Quelle buone e lunghe vanno da 0,31 a 0,50; quelle buone ma brevi (circa 25 frame) da 0,26 a 0,39. Con 0,35 resta 1 ripresa (buona, 0,38), con 0,4 nessuna. Con 0,5 il costo è visibile: in B6 6 dB r3 una ripresa buona a 0,36 (191 frame nella partenza) diventa 2,2 s di ricerca sullo sfondo scuro (−7,5 punti su quella registrazione).
  - **Correzione della diagnosi del 2026-11-18**: i 29 frame sbagliati di B3 r2 nella partenza sono due episodi, non uno. 19 frame vengono da una ripresa a 0,25 (eliminata con soglia ≥ 0,35); 10 frame (1118–1127) vengono da un drone veloce uscito dalla finestra di ricerca, con il tracker fermo sullo sfondo a confidenza 0,27–0,35 **durante il tracking**, senza ripresa. P6 non li tocca: restano in tutte le varianti (10–12 frame). Nelle varianti P6 compare in B3 r2 un secondo episodio dello stesso tipo (3018–3035, 17–18 frame, confidenza 0,30–0,57, subito dopo un'inizializzazione del detector), perché la sequenza degli eventi cambia.
  - **Pericoli rimanenti dopo P6**, tutti chiusi dalla verifica a 5 Hz entro 0,32 s: tracker fermo sullo sfondo con un drone veloce (B3 r2) e ritardo di uscita (drone uscito, box sullo sfondo a confidenza 0,25–0,40, fino a 20 frame in B4). Leva possibile, non proposta né misurata: una verifica più frequente quando la confidenza è intermedia.
- **Scelta dell'utente (2026-11-19): bordo 8 px e `recover_conf` 0,35** (raccomandato 0,4; 0,35 tiene le riprese buone tra 0,35 e 0,4, con un margine di 0,08 sopra le riprese sbagliate osservate).
  - **Replica di conferma** (`runs/v4_p6_edge8_rc035_r2`, confronto in `runs/v4_p6/compare_confirm.txt`): copertura 85,1 % come nella prima misura, drone assente non dopo un'uscita 0, bersaglio sbagliato 29 frame (gli stessi due episodi di B3 r2 senza ripresa), nessuna ripresa spontanea, episodio pericoloso più lungo 0,32 s.
  - **Applicata**: `CV_SIAMFC_RECOVER_CONF = 0.35` e `CV_SIAMFC_RECOVER_EDGE_PX = 8.0` in `settings.py`, stessi valori come default di `SessionConfig`. `tools/replay_siamfc_source.py` usa i default delle dataclass e non `settings.py`: il test nuovo `test_replay_defaults_match_the_runtime_settings` (in `test_camera_config_routing.py`) verifica che coincidano per tutti i parametri della sorgente. Suite: 321 passati + 1 fallimento noto.
  - Documentata nel README ("Implementation notes" e "Validation status").

## Proposta P7 — SiamMask al posto di SiamFC (2026-11-19): passo 0 (fattibilità) approvato

**Idea.** SiamMask (Wang et al., CVPR 2019; codice MIT, `github.com/foolwood/SiamMask`) sostituisce la correlazione di SiamFC con una ResNet-50 (fino al terzo stadio, stride 8), un RPN che adatta le proporzioni del box e un ramo di maschera. Si usano i pesi pubblicati, senza training. Restano uguali la macchina a stati di `siamfc_source.py` (accetta qualsiasi tracker con `init`/`update` che restituisca centro, dimensione, picco e APCE), il detector, la geometria, `cuasp.py`, il replay e `v4_report.py`.

**Guadagno atteso limitato.** In V4 i frame persi sono quasi tutti prima dell'aggancio (detector), e con il drone agganciato SiamFC è già preciso (0,35–0,40 mrad di mediana). Dove potrebbe aiutare: box che segue le proporzioni (rotazioni B5, deriva verticale B1 r2), meno derive sullo sfondo (B3 r2, B6 6 dB r3), centro della maschera come punto di mira.

**Rischi.** Latenza (paper: 56 fps con maschera su RTX 2080; budget 16 ms a 62,6 fps condiviso con la verifica YOLO); pesi a colori contro camera Mono8 (canale replicato); confidenza diversa (punteggio di classificazione), quindi soglie V4 e P6 da ritarare; codice del 2019 da portare a PyTorch recente.

**Passi.**
0. Fattibilità, circa 1 giorno (**approvato dall'utente il 2026-11-19**, mentre V7/V8 aspettano): pesi con hash; port della rete; latenza sul 5060 con e senza maschera, FP32 e FP16; confronto del solo tracker con SiamFC su `vot15_bag` e sulle registrazioni IDS critiche (inizializzazione dalle etichette). Si va avanti solo se la latenza sta nel budget e le registrazioni critiche migliorano.
1. Integrazione, circa 2 giorni: impostazione per scegliere il tracker (SiamFC resta il default), confidenza, test, `PROVENANCE.md`, README.
2. Misura V4 completa e ritaratura delle soglie.

Alternativa più leggera da tenere presente: SiamRPN++ con MobileNetV2 (pysot).

**Passo 0 fatto il 2026-11-19** (codice in `cuasp_siamfc/experiments/siammask/`, fuori dal runtime; risultati in `runs/siammask_step0/`: `summary.txt`, `bench_contention.txt`, CSV per registrazione).
- **Pesi e codice**: commit `a2b3ce3` e `SiamMask_VOT.pth` (101 533 952 B), hash nel README dell'esperimento. Il file è un pickle del 2019: caricato con `weights_only=True`, ammettendo solo i tipi numpy trovati con `pickletools`; 356 parametri su 356.
- **Port fedele**: sulla sequenza demo il percorso veloce (crop sulla GPU, maschera calcolata solo nella sua finestra, FP16) coincide con l'originale (centro a 0,6 px di mediana). IoU 0,830 a colori e 0,835 in grigio, contro 0,773 / 0,796 di SiamFC; errore del centro 4,2 px contro 5,9. Il grigio non pesa.
- **Latenza**, frame IDS 2040x1536, GPU libera: solo box 7,3 ms (FP32), **5,9 ms in FP16 con le batch norm fuse nelle convoluzioni** (senza fusione l'FP16 è più lento); con maschera 8,6–9,9 ms; maschera dell'originale sul frame intero 15,4 ms (p99 19). SiamFC: 6,0–7,8 ms.
  - Con YOLO a 5 Hz sulla stessa GPU (`bench_contention.py`, B6 6 dB r3): SiamFC mediana 7,7 ms, p99 24,9, 9,2 % dei frame oltre 16 ms; SiamMask solo box 7,7 ms, p99 24,9, 6,0 %; SiamMask con maschera 10,3 ms, p99 29,5, 14,7 %. Con questa misura (thread Python, frame precaricati) anche SiamFC sfora più che in V5 (2,3 %): vale il confronto relativo.
- **Solo tracker sulle 29 registrazioni IDS** (`compare_ids.py`: inizializzazione dalle etichette, nessun detector né verifica, nuova inizializzazione 5 frame dopo un fallimento con IoU 0):

  | | fallimenti | IoU medio | IoU > 0,5 | errore mediana / p90 | frame in deriva (IoU < 0,3) | AUC della confidenza |
  |---|---|---|---|---|---|---|
  | SiamFC | 13 | 0,634 | 70,0 % | 0,71 / 2,23 mrad | 6124 | 0,54 |
  | SiamMask, box RPN | 1 | 0,767 | 96,4 % | 0,32 / 0,76 mrad | 284 | 0,85 |
  | SiamMask, box della maschera | 1 | 0,696 | 97,8 % | 0,37 / 0,74 mrad | 240 | – |

  - SiamMask migliore in 24 registrazioni su 29: deriva quasi azzerata su drone veloce (B3 r2 779 → 108 frame, B3 r3 820 → 28), uscite (B4 671 → 95 e 335 → 0), sfondi scuri (B2 r4 1082 → 24, B6 r2 530 → 7), rotazioni (B5 r2 309 → 0), scivolamento verso l'alto del box (B1 r2: errore 1,17 → 0,27 mrad).
  - SiamFC migliore in B1 r1, B7 18 m e C1 lento (IoU 0,84–0,95 contro 0,74–0,86): il box di SiamMask è un po' più piccolo (0,85–0,95) o, con l'asta dei marker, più grande (1,10) dell'etichetta. Le etichette sono state pre-generate con detector e SiamFC: se c'è una distorsione, favorisce SiamFC.
  - La confidenza di SiamMask (probabilità del ramo di classificazione, stessa formula picco × APCE) distingue molto meglio i frame buoni da quelli in deriva (AUC 0,85 contro 0,54): conta per le soglie di perdita e per P6.
  - La maschera non migliora il punto di mira rispetto al box RPN: basta il **solo box**, con la latenza di SiamFC.
- **Limite della misura**: senza la verifica a 5 Hz il confronto è più duro del runtime. Nel replay completo SiamFC arriva a 0,35 mrad di mediana perché la verifica corregge le derive; il guadagno reale nel sistema si misura solo con i passi 1–2. Non cambia la causa principale dei frame persi (detector prima dell'aggancio).
- **Esito del passo 0**: entrambe le condizioni sono soddisfatte (latenza nel budget con il solo box, registrazioni critiche migliori). I passi 1–2 aspettano la decisione dell'utente.

**Controllo aggiuntivo sui video simulati e sulle registrazioni reali del 30/11** (2026-12-03, branch `siamMask-python`, chiesto dall'utente prima di decidere il passo 1).
- **Dati e protocollo.** Stesso protocollo del passo 0: solo tracker, inizializzazione dalla ground truth, nessun detector né verifica.
- **Strumento.** `compare_ids.py` accetta ora `--name/--frames/--gt/--fx` per sequenze fuori da `recordings/`. Risultati in `runs/siammask_sim/`: `summary.json`, `log.txt` e CSV per sequenza.
- **Sequenze.**
  - Quattro simulazioni con la propria ground truth.
  - Le due registrazioni reali del Mavic a 21,3 m del 2026-11-30, con la ground truth per differenza con lo sfondo di `runs/sim_vs_real_mavic_21m/`. Non sono tra le 29 del passo 0.
  - Delle prove V8 del 2026-12-02 non ci sono frame salvati: c'è solo il video di debug con i box disegnati.

| Sequenza (box vero) | SiamFC: IoU, errore px (mediana/p90), scarto | SiamMask box RPN | SiamMask box della maschera |
|---|---|---|---|
| Drone 1,5 m a 1 km, 10 m/s (36x12) | **0,83, 0,7/1,2**, (+0,4, −0,3) | 0,72, 2,1/3,2, (+0,6, +0,1) | 0,82, 1,5/2,9 |
| Phantom 3 a 1 km, camera ferma (41x21) | 0,77, 2,4/3,9, (+1,5, +1,7) | **0,84, 0,8/1,7**, (0, −0,2) | 0,89, 2,8/3,6 |
| Phantom 3, camera in movimento, 100 frame | 0,48, 9,1/11,5, (−5,2, +7,5) | 0,55, 7,8/10,0, (−1,8, +7,5) | **0,87, 1,8/2,5** |
| Phantom 3, camera in movimento e turbolenza, 4178 frame | 0,65, 4,8/9,2, (+4,0, −2,2) | **0,84, 1,3/2,3**, (+0,8, +0,8) | 0,81, 1,8/2,9 |
| Mavic reale a 21 m, stazionario (circa 266 px) | **0,95**, 3,2/4,9, (+3,0, +0,8) | 0,90, **2,0/3,1**, (+0,3, −1,5) | 0,88, 4,6/6,1 |
| Mavic reale a 21 m, in movimento | 0,50, 24,3/31,2, (−5,0, **−23,2**); 57 frame in deriva | **0,80, 5,3/11,8**, (+2,0, −3,0); 0 in deriva | 0,87, 5,5/12,8 |

Nessun fallimento in nessuna sequenza, per entrambi i tracker. SiamMask con la maschera nella sua finestra: 7,7–8,5 ms; il solo box resta circa 5,9 ms, come nel passo 0.

**Lettura**
- **Bersaglio molto piccolo (36x12 px): SiamFC è migliore.** SiamMask ha errore 2,1 px contro 0,7, anche se senza fallimenti. È il limite atteso della griglia a passo 8 contro 4. Il box della maschera recupera in parte (1,5 px). A 1 km con un teleobiettivo è un caso reale: da tenere presente.
- **Turbolenza: SiamMask elimina lo scivolamento di SiamFC** (+4 px a destra, lo stesso visto nella replica completa, dove la verifica non lo corregge): scarto 0,8 px.
- **Mavic reale in movimento: il box di SiamFC scivola verso l'alto del drone di 23 px** di mediana, come in B1 r2; SiamMask resta centrato. Nel runtime la verifica del detector corregge solo quando l'IoU scende sotto 0,5 (`reinit_iou`), quindi parte di questo scarto passa al puntamento.
- **Camera in movimento (100 frame a circa 2 fps, salti grandi):** i box di SiamFC e quello RPN di SiamMask sono più grandi del drone ed estesi verso il basso (verificato sulle immagini). Il box della maschera è quasi esatto.
- **Il box della maschera non è sempre migliore:** è peggiore sul Phantom a camera ferma (−2,7 px in y) e sul Mavic stazionario (4,6 contro 2,0 px). Resta valida la scelta del passo 0, solo box RPN, con la maschera eventualmente da valutare.

**Passo 1 (integrazione) fatto il 2026-12-03** (approvato dall'utente lo stesso giorno, branch `siamMask-python`).
- **Impostazioni** in `settings.py`:
  - `CV_SIAMFC_TRACKER_BACKEND`: `"siamfc"` (**default, invariato**) o `"siammask"`;
  - `CV_SIAMMASK_WEIGHTS_PATH` e `_SHA256` (controllo dell'hash all'avvio);
  - `CV_SIAMMASK_FP16 = 1`;
  - `CV_SIAMMASK_PARAMS = "paper"`.
- **Codice.**
  - `control/suncubes/siammask/` (`net.py` con `fold_bn`, `tracker.py`), copia del passo 0.
  - `siamfc_source.py`: campi `backend` e `siammask_*` di `SiamFCSourceConfig`, con validazione; `_load_siammask_tracker()` (solo box, crop sulla GPU, FP16 su CUDA, `weights_only=True`).
  - Macchina a stati, detector, geometria e formula della confidenza invariati.
- **Contorno.**
  - `cuasp.py`: instradamento delle impostazioni; il banner mostra il tracker e i pesi in uso; la finestra di debug scrive "SiamMask" o "SiamFC" (`tracker_network` nello snapshot); il registro per frame riporta `backend` nel `.json`.
  - `tools/replay_siamfc_source.py`: opzioni `--tracker siammask` e `--siammask-weights`.
- **Documentazione:** README ("Optional tracker network: SiamMask", licenze, struttura), `PROVENANCE.md`, README dell'esperimento.
- **Test:** `tests/test_siammask_backend.py` (20 test: configurazione, impostazioni, BN fuse equivalenti, rete casuale sul formato Mono8, pesi veri con hash giusto e sbagliato, tracking di una patch sintetica); test di instradamento estesi. Suite: **353 passati**, 3 falliti come prima della modifica: quello noto più i due dovuti alle impostazioni `V8 TEMPORARY` (guadagno 0,75 e limite 1°).

**Prova della sorgente completa** (detector, verifiche e macchina a stati, replay in tempo reale; `runs/siammask_step1_smoke/`; impostazioni attuali tranne il tracker; per il drone a 1 km anche `confirm_max_shift=1.5`, altrimenti non aggancia nessuno dei due):

| Sequenza | Frame affidabili SiamFC / SiamMask | Errore del centro (px, mediana/p90) SiamFC → SiamMask | Confidenza (mediana / p5) SiamFC → SiamMask | Correzioni dalla verifica |
|---|---|---|---|---|
| Mavic reale in movimento | 3748 / 3748 su 3757 | 12,4/19,5 → **7,9/13,6** (0,51 → 0,33 mrad) | 0,86/0,63 → 0,98/0,91 | 1 → 0 |
| Mavic reale stazionario | 3747 / 3748 | 6,2/8,0 → **3,3/5,2** (0,26 → 0,14 mrad) | 1,00/0,97 → 1,00/1,00 | 0 → 0 |
| Simulazione con turbolenza | 4174 / 4174 su 4178 | 3,2/6,2 → **1,9/3,0** | 0,79/0,54 → 1,00/0,94 | 1 → 0 |
| Drone a 1 km (36x12 px) | 296 / 296 su 300 | **1,0/1,6** → 2,1/3,0 | 1,00/0,97 → 1,00/0,96 | 0 → 0 |

- Nessun frame sbagliato in nessuna replica. L'unico frame "drone assente" di SiamMask (stazionario, frame 9) è il drone vero un frame prima dell'inizio della ground truth.
- Tempo di `read_candidate`: mediana 7,0–7,1 ms contro 6,7–6,9, p99 13–18 contro 12–20 ms.
- **La confidenza di SiamMask è più alta e più stabile** (p5 0,91–1,00). Con `lost_conf` 0,25 e `recover_conf` 0,35, tarati su SiamFC, va verificato nel passo 2 che scenda abbastanza quando il tracker deriva o il drone esce. Nel passo 0 la separazione tra frame buoni e in deriva era buona (AUC 0,85), ma su soglie non tarate.
- **Passo 2 (misura V4 completa e ritaratura delle soglie): non ancora approvato.**

**Passo 2 — piano pronto, da far approvare all'utente prima di lanciarlo** (preparato il 2026-12-03)
1. **Replay V4 con SiamMask.** Script pronto `runs/v4_siammask/run_siammask.sh`, ricalcato su `runs/v4_acq/run_acq.sh`.
   - Impostazioni attuali (aggancio 0,5 / 2, P6 0,35 / 8 px), calibrazione `_x_test`, 62,6 fps in tempo reale, `--tracker siammask`.
   - Copre le 29 registrazioni etichettate (`runs/v4_p6/all_list.txt`) e i 16 spezzoni di scena vuota (`runs/v4_acq/empty_list.txt`).
   - Circa 100 000 frame: **35–40 minuti**, qualche decina di MB. Non lanciarlo mentre l'utente registra.
   - Lancio da `cuasp_siamfc/`, in background con un controllo che si fermi anche in caso di errore (lo script si interrompe da solo dopo due fallimenti di fila):
     `bash ../runs/v4_siammask/run_siammask.sh > ../runs/v4_siammask/run.log 2>&1`
2. **Riepilogo e confronto con SiamFC** a parità di impostazioni (riferimento `runs/v4_acq_t050_k2`, 2026-11-19):
   - `.venv/Scripts/python tools/v4_report.py ../runs/v4_siammask --empty ../runs/v4_siammask/empty --out ../runs/v4_siammask/report.json`
   - `.venv/Scripts/python tools/v4_report.py ../runs/v4_acq_t050_k2 --empty ../runs/v4_acq_t050_k2/empty`
   - Da confrontare:
     - frame e episodi pericolosi;
     - falsi allarmi sulla scena vuota;
     - copertura, totale e senza i frame al bordo;
     - errore in mrad;
     - tempi di aggancio, riaggancio e uscita;
     - correzioni dalla verifica.
3. **Controllo delle soglie di confidenza.** Sono tarate su SiamFC (`CV_SIAMFC_LOST_CONF` 0,25, `CV_SIAMFC_RECOVER_CONF` 0,35, `CV_SIAMFC_CONF_MIN` 0,15). Con SiamMask la confidenza durante il tracking ha p5 0,91–1,00, quindi va guardato:
   - il valore della confidenza nei frame in deriva (IoU < 0,3) e nelle uscite dal campo;
   - se le perdite scattano ancora in tempo, senza episodi pericolosi in più;
   - se servono, varianti di `lost_conf` e `recover_conf` per SiamMask (`--siamfc lost_conf=... recover_conf=...`), come per P6. Le soglie scelte potrebbero dover diventare per tracker: oggi sono una sola coppia di impostazioni.
4. **Decisione dell'utente:** tenere SiamFC di default o passare a SiamMask (`CV_SIAMFC_TRACKER_BACKEND`), con le eventuali soglie nuove. Poi una prova dal vivo a motori spenti (come V7) prima di qualsiasi prova a motori accesi.
- **Da tenere presente:** sul drone piccolo a 1 km (36x12 px) SiamMask è meno preciso di SiamFC; le registrazioni V4 sono tutte a circa 21 m.

## Ordine di esecuzione (sul PC di training, RTX 5060 Laptop)

1. ✅ Setup secondo `cuasp_siamfc/README.md` (venv cu130 con Python 3.13, pesi, test, `bench_siamfc.py`) e registrazione della latenza V5 (2026-11-06).
2. ✅ Ricostruzione dei dataset (`datasets/MANIFEST.md`) il 2026-11-06: hash e conteggi uguali al MANIFEST.
3. ✅ Training del detector YOLO11s (completato il 2026-11-09, test complessivo mAP50 0,949 / mAP50-95 0,593). Valutazione per sorgente e per dimensione ✅ (vedi Fase 2, punto 2).
4. ✅ `detector.py` + adapter `ids_siamfc` + routing, settings e `cuasp.py` (Fasi 3–4) → V6 pytest + E2E (2026-11-10 / 11; corsa stop/`abs` del dispatcher risolta).
4b. ⏳ Registrazione di frame IDS nell'ambiente reale, al coperto, anche a scena vuota, e analisi con `tools/replay_siamfc_source.py` (V4, falsi positivi, taratura delle soglie); V5 con detector e SiamFC insieme. Pronti (2026-11-11): il protocollo `RECORDING_PROTOCOL.md` (blocchi A scena vuota, B drone a 20–22 m, C con marker ArUco, D camera in movimento; circa 35–40 min di riprese, 100–180 GB) e il registratore `cuasp_siamfc/tools/record_ids.py` (ogni frame con timestamp, impostazioni del runtime; provato in modalità sintetica a 5 MP: 0 perdite a 50 e a 70 fps).

   **Prima prova con la camera (2026-11-16):**
   - Mono8 corretto, 0 perdite, 43,2 fps, frame 2040x1536, circa 0,3–0,5 MB per frame in JPEG;
   - immagini scure sulla scena di prova (livello medio 26–84 su 255);
   - registratore portato alla v2: dimensione reale, livelli di grigio, rilettura dei nodi della camera e controlli in `meta.json`.

   Decisioni dell'utente dello stesso giorno, applicate e verificate con la camera:
   - risoluzione richiesta 2040x1536;
   - guadagno in unità esplicite;
   - esposizione a 15 ms con banda a 300 MB/s, quindi 62,6 fps;
   - calibrazione: resta l'override `_x_test`.

   La camera è pronta per la sessione di registrazione.

   **Blocco A, scena vuota** (registrato e analizzato il 2026-11-16):
   - 12 spezzoni da 60 s (10 zone di parete, porta e pavimento; A10 a luci spente), 45 084 frame;
   - riprodotti in tempo reale a 62,6 fps con le impostazioni del runtime (`runs/v4_blockA/`);
   - **nessun frame affidabile e nessun aggancio**: nessun falso allarme sarebbe arrivato ai motori;
   - box grezzi del detector: **zero in 11 spezzoni su 12** (537 rilevazioni ciascuno, nessun box nemmeno sopra 0,15);
   - in A10 a luci spente ci sono 100 box deboli su due piccole macchie chiare della parete, sempre negli stessi punti. Score mediano 0,18, massimo 0,33 contro gli 0,5 dell'aggancio; dimensione 38–57 × 19–27 px, molto sotto i 130–300 px attesi per il drone a 21 m. Con le luci accese la stessa zona (A8) dà zero box.
   - Il limite noto della Fase 3 (falso positivo persistente agganciato) non si presenta in questo ambiente.
   - Idea da valutare dopo il blocco B, non applicata: una dimensione minima dei box legata alla distanza di esercizio (oggi `CV_DETECTOR_MIN_BOX_PX` = 4) eliminerebbe anche questi box.

   **Blocco B, primo controllo** (2026-11-16, `20261116_145326_B1_stazionario_a_terra`, drone **fermo a terra** a 21 m, sfondo pavimento e parete grigia):
   - detector sul drone in 290 rilevazioni su 290, score 0,70–0,75;
   - aggancio dopo 0,27 s, poi tracking al 100 %;
   - centro del tracker a 7,5 px da quello del detector (mediana), 26 px al massimo, con una reinizializzazione dalla verifica;
   - box 229 × 76 px (lato medio 132 px, come stimato).

   Lo spezzone breve `20261116_145249_B1_...` (un oggetto lasciato nell'inquadratura) va escluso dalle analisi.

   **Blocco B, B1 in volo stazionario** (2026-11-16, ore 16:29 e 16:31, `20261116_162916_B1_stazionario_in_volo` e `..._163148_..._r2`):
   - registrati nel tardo pomeriggio, nuvoloso e quasi buio, con le luci interne accese: livello medio 30–35 (51 alle 14:53, 82 a mezzogiorno), p99 51–54. La luce delle finestre pesa molto, quindi di sera la scena è più scura;
   - 62,61 fps, 0 perdite;
   - entrambi agganciati dopo 0,26 s, poi tracking al 100 % per 60 s, confidenza del tracker ≥ 0,88;
   - detector: score 0,70–0,76 sul drone in tutte le 290 rilevazioni, come alla luce del giorno. **Il buio di questa sera non pesa sul detector, guadagno non necessario.** Nessun box lontano dal drone; i pochi box in più (score 0,15–0,24) sono doppioni sovrapposti al drone;
   - box del tracker 293 × 91 px (lato medio 162 px); deriva del drone in volo stazionario fino a 179 px (circa 16 cm);
   - spezzone 1: centro del tracker a 3,8 px dal detector (mediana), 14 px al massimo;
   - spezzone r2: il box del tracker **scivola lentamente verso la parte alta del drone** (da 6 a circa 30 px in 35 s; IoU con il detector fino a 0,50). La verifica lo reinizializza al frame 2357 (regola: IoU < `reinit_iou` 0,5 per 2 verifiche di fila), poi la distanza torna a 3 px. Il tracker è rimasto sempre sul drone; 30 px sono circa 1,2 mrad, cioè 2,6 cm a 21 m (controllato sulle immagini).
   - Per la taratura V4, non applicato: il box del drone è largo e basso (circa 3:1), quindi l'IoU è molto sensibile agli spostamenti verticali. `reinit_iou` più alto (ad esempio 0,7) correggerebbe la deriva prima. Va misurato sugli spezzoni con il drone in movimento, dove anche il detector è meno preciso.
   - Terzo spezzone stazionario (`..._163946_B1_stazionario_in_volo_r3`, sfondo con porta): tracking al 100 %, detector 0,58–0,78.

   **Blocco B, B2 movimenti lenti** (2026-11-16, 16:43–16:50, 4 spezzoni `..._B2_lento_in_volo_r1..r4`; fuori quasi buio, luci accese, livello medio 25–35). Gli spezzoni registrati di sera sono la condizione peggiore, non quella d'uso.
   - Sfondo chiaro o alternato (r1, r3): **tracking al 100 %** con il drone che attraversa quasi tutto il frame (x 240–1868, y 71–1398), velocità fino a circa 560 px/s (circa 0,5 m/s a 21 m).
   - Sfondo scuro (r2: fascia grigia scura in basso; r4: porta scura): **tracking all'81 % (r2) e al 40 % (r4)**, con 2 e 6 perdite.
   - Causa delle perdite, controllata sulle immagini: il drone è scuro, quindi davanti a uno sfondo scuro il contrasto cade. Il detector lo vede ancora, ma con score 0,2–0,45, a volte nessun box.
     - Due verifiche di fila senza box portano alla perdita (comportamento voluto).
     - Il riaggancio richiede 3 rilevazioni ≥ 0,5, quindi arriva solo dopo 3–11 s.
   - Il tracker invece segue il drone: confidenza 0,5–0,9 al momento delle perdite.
   - **Nessun falso bersaglio**: tutti i box del detector in queste fasi sono sul drone.
   - Prova con il solo detector sui frame delle perdite, schiariti digitalmente (simulano il guadagno):

     | Frame | Score ≥ 0,5 originale | ×2 (+6 dB) | ×3 (+9,5 dB) |
     |---|---|---|---|
     | r2, fascia scura | 13–17 % | 100 % | 100 % |
     | r4, porta | 0–8 % | 66–76 % | 79–94 % |
     | r3, controllo | 100 % | 100 % | 100 % |

     - I box sono sul drone (8 px di distanza mediana dai box deboli originali).
     - Sulla scena vuota del blocco A, schiarita: nessun box ≥ 0,5 tranne 1 su 60 frame in A10 a luci spente con ×2 (53 px, molto sotto la dimensione del drone); nessuno con ×3.
     - **Il detector soffre le immagini scure, più che il contrasto in sé.**
   - Rimedi possibili, nessuno applicato:
     - guadagno della camera più alto quando la scena è scura;
     - normalizzazione della luminosità prima del detector (cambiamento del codice);
     - frame IDS etichettati nel training del detector (Fase 2, punto 4);
     - in taratura, `acquire_min_score` più basso insieme a una dimensione minima dei box.
   - B3–B7 rimandati alla mattina del 2026-11-17, con la luce del giorno.

   **Blocco B, B3–B7** (2026-11-17, 09:26–10:36, cielo nuvoloso, luci della sala al massimo):
   - La luce è quasi quella di ieri sera: livello medio 24–44 a 0 dB. È una **condizione d'uso reale**, non un caso limite.
   - Tutte le registrazioni sono valide: 62,61 fps, 0 perdite. Risultati in `runs/v4_blockB/`.
   - L'utente ha incluso apposta gli sfondi difficili (porta, cambi di colore) anche in B3–B5.

   | Spezzone | Situazione | Tracking dopo il 1° aggancio |
   |---|---|---|
   | B3 r1 / r2 / r3 | rapidi (fino a circa 2 m/s), r2 con porta | 89 / 57 / 94 % |
   | B4 r1 / r2 | uscite e rientri, fuori qualche secondo | 56 / 50 % (perdite quasi tutte ai bordi, come previsto) |
   | B5 r1 / r2 | rotazioni | 81 / 92 % (perdite brevi, riaggancio in 0,3–1,5 s) |
   | B6 r1 | sfondo alternato grigio e bianco | 98 % |
   | B6 r2 | porta | 34 % (riagganci fino a 17 s) |
   | B6 r3 | alternato con simbolo dell'estintore | 69 % |
   | B6 r4 | angolo molto scuro | 41 % (riagganci fino a 21 s) |
   | B7 18,9 / 21,2 / 23,4 m | stazionario | 100 / 100 / 100 % |

   - **Guadagno +6 dB** (decisione dell'utente: 3 spezzoni B6 sugli stessi sfondi, poi guadagno riportato a 0 per B7):
     - livello medio 44–55, nessuna saturazione, fattore riletto 1,995;
     - stesso sfondo, 0 dB → +6 dB: angolo scuro 41 → **97 %**; alternato con estintore 69 → **93 %**; porta 34 → **87 %**;
     - i voli non sono identici, ma l'effetto è grande e coerente con la prova digitale di ieri.
     - **Il guadagno +6 dB risolve gran parte delle perdite su sfondo scuro con questa luce.**
   - Controllo visivo dei casi con box del detector lontano dal tracker (60–135 px) in B3, B4, B5, B6: **entrambi i box sono sempre sul drone, nessun falso bersaglio.** Cause:
     - il tracker in ritardo su un drone veloce e mosso;
     - un artefatto della misura: il box del detector arriva qualche frame dopo il frame su cui è calcolato;
     - il box allungato sul braccio durante le rotazioni;
     - davanti alla porta, a 0 dB, il box del tracker si allarga fino a 592 × 173 px restando centrato sul drone. Poi la verifica lo scarta per dimensione e il tracker va in perdita.
   - B7: box del detector 330, 280 e 251 px a 18,9, 21,2 e 23,4 m (larghezza × distanza costante entro il 6 %). Score 0,70–0,80 a 18,9 m, 0,50–0,73 a 23,4 m (93 su 98 ≥ 0,5): cala con la distanza. I 25 m non sono stati registrati.
     - In `meta.json` dello spezzone `20261117_103356_B7_distanze_23_m` la distanza è 21,2 per errore: quella vera è **23,4 m** (nelle note).

   **Scena vuota a +6 dB** (2026-11-17, A20–A23, 4 spezzoni da 60 s: parete alternata, porta, estintore, zona scura). Servono a verificare i falsi allarmi con il nuovo guadagno.
   - Livello medio 41–68, guadagno riletto 1,995, 0 perdite.
   - **Nessun aggancio e nessun frame affidabile**, come a 0 dB.
   - Box grezzi del detector: zero in 3 spezzoni su 4. In A20 ci sono 11 box deboli (score mediano 0,18, massimo 0,26) sempre nello stesso punto, al bordo inferiore del frame (circa 885, 1490). Sono piccoli, 38–61 × 29–35 px, come le macchie di A10. Risultati in `runs/v4_blockA/`.

   **Blocco C, marker ArUco** (2026-11-17, 11:33–11:38, +6 dB, parete bianca, livello medio circa 85). 4 spezzoni da 60 s:
   - `..._113301_C1_stazionario_aruco_r1` e `..._113427_..._r2`;
   - `..._113735_C1_lento_aruco_r1` e `..._113623_C1_lento_aruco_r2`. Sono i **C2** (movimenti lenti): il nome riporta C1 per errore; non vanno rinominati.

   Risultati:
   - **Tracking al 100 % in tutti e 4**. Detector ≥ 0,5 in tutte le 290 rilevazioni di ogni spezzone (0,56–0,76).
   - I marker ID 1 e 2 sono montati su un'asta orizzontale ai due lati del drone, quindi tracker e detector inquadrano drone, asta e marker insieme: box di circa 500 × 112 px invece di circa 290 × 90. L'aspetto del bersaglio è diverso da quello del blocco B.
   - ArUco con i parametri di C-UASP (un frame ogni 4):
     - stazionario: marker letti nel 100 % dei frame;
     - movimenti lenti: ID 1 nel 96–97 %, ID 2 nell'82–91 %;
     - lato del marker 51–52 px; distanza tra i centri dei due marker 390–405 px;
     - nessun ID inatteso.
   - **Anteprima di V7**: centro dei due marker (quando sono letti entrambi) meno centro del box SiamFC.
     - Stazionario: mediana +0,6/+4 px in x, +3,5/+6,5 px in y (0,03–0,27 mrad), dispersione p5–p95 entro ±10–23 px.
     - Movimenti lenti: mediana fino a 13–14 px (0,6 mrad, circa 1,2 cm a 21 m).
     - Se si legge un solo marker, il suo centro dista circa 200 px dal centro del bersaglio. V7 deve usare il punto di riferimento corretto: il punto medio dei marker o gli offset per marker di C-UASP.
   - Blocco D (camera in movimento) rimandato: per ora non è possibile. La sessione di registrazione si è chiusa il 2026-11-17.
   - Da considerare in V7: il lato misurato dei marker (51–52 px) è circa il 10 % sotto i 57 px attesi per 5 cm a 21,0 m con la calibrazione in uso. Può dipendere dalla distanza reale (in `--distance-m` è rimasto 21,0 in tutti e 4 gli spezzoni) o dall'inclinazione dei marker. Va tenuto presente nel confronto degli angoli.
5. **V4 anticipato** (decisione dell'utente del 2026-11-17): prima V4 sulle registrazioni IDS, poi V3 (OTB) e V4b (ricerca iperparametri). Motivo: i dati sono freschi, e i problemi emersi riguardano detector e soglie più degli iperparametri del tracker. Fasi di V4:
   1. etichette: pre-etichettatura automatica (`tools/prelabel_ids.py`) e revisione dell'utente (`tools/review_labels.py`), file in `labels/ids/`.
      - Strumenti scritti il 2026-11-17, test in `tests/test_ids_labels.py` (19).
      - La pre-etichettatura usa il detector su frame schiariti (solo per le etichette) più SiamFC avanti e indietro tra le rilevazioni sicure.
      - Prova su B6 r2 (porta, 0 dB): drone etichettato in tutti i 3757 frame, solo l'1,9 % da rivedere, box corretti sul provino. B4 r1 (uscite): il 33 % è da rivedere, quasi tutto tratti in cui il drone è fuori dal frame.
      - Velocità: circa 24 frame/s. Tutte le 29 registrazioni con drone richiedono circa 1,5 ore.
      - **Pre-etichettatura v2** (2026-11-17, `flag_for_review`). Il controllo sui provini di B3 r1 e B4 r2 ha mostrato che, quando il drone esce dal frame, SiamFC resta sul bordo o su una macchia della parete, con buona confidenza. Molti di quei frame non erano segnalati: entro 1 s dal punto di ancoraggio la v1 si fidava del tracker, e le due direzioni concordavano sulla stessa macchia. La v2 segnala inoltre:
        - box del tracker e `det_weak` entro 8 px dal bordo;
        - box del tracker senza nessuna rilevazione vicina entro ±16 frame.
        Rigenerate le 28 registrazioni senza revisione, usando la cache delle rilevazioni. B6 r2 era già rivisto dall'utente per intero, senza correzioni, ed è rimasto intatto. Da rivedere: B4 r1/r2 43–45 % (9–12 tratti, quasi tutto drone fuori dal frame), B3 5–10 % (10–28 tratti), gli altri 0–1,4 %.
      - **Convenzione per il drone in parte fuori dal frame**: presente se se ne vede una parte riconoscibile; il box del tracker può sporgere fuori dal frame. Assente quando è uscito del tutto. Nella fase 2 l'IoU si calcola sui box ritagliati al frame, e i frame con il box vicino al bordo si riportano a parte.
      - Blocco C: il box del detector comprende drone e marker sull'asta (circa 500 px). Lasciato così: il centro resta simmetrico e il blocco serve soprattutto per V7;
      - **Revisione dell'utente completata il 2026-11-18**: 28 registrazioni rivedute al 100 %; B1 a terra al 75 %, senza frame dubbi. Il controllo di coerenza non trova frame isolati né salti anomali.
   2. ✅ misura di partenza con le etichette (2026-11-18).
      - Replay delle 29 registrazioni con `--gt`, impostazioni attuali, calibrazione `_x_test`, 62,6 fps in tempo reale; risultati in `runs/v4_baseline/` (`report.json`, `baseline.log`).
      - Riepilogo con il nuovo `tools/v4_report.py` (test `tests/test_v4_report.py`). Con `--labels` valuta anche repliche fatte senza `--gt`, con lo stesso criterio del replay: le repliche del 16–17 novembre (`runs/v4_blockB`) danno `report_prev_replays.json`.
      - **Totale**: copertura 85,3 % (85,7 % esclusi i frame sul bordo); errore del centro 0,40 mrad di mediana e 1,21 al p90; IoU mediano 0,81; primo aggancio in 0,26 s nella maggior parte degli spezzoni; riaggancio dopo il rientro del drone 0,43 s di mediana (massimo 3,3 s, nessun rientro mancato).
      - **Scena vuota**: 0 frame affidabili in 16 minuti, 16 spezzoni del blocco A a 0 e 6 dB.
      - **Copertura per scenario**:
        - 98,7–99,6 % per B1, B7 e C;
        - B2 80 % (r4 di sera, porta scura: 40 %), B3 80 %, B4 84 % (93 % esclusi i bordi), B5 86 %;
        - B6 a 0 dB 60 % (34–99 %), B6 a 6 dB 89 %.
      - **Frame persi**: quasi tutti in "searching", cioè il detector non conferma con score ≥ 0,5. Prima dell'aggancio vede il drone con score 0,2–0,43 (B3 r2 aggancia a 6,9 s, B6 6 dB r3 a 4,7 s). Il resto è in "lost" (rotazioni B5, drone veloce B3).
      - **Episodi pericolosi**: 29 frame con bersaglio sbagliato (B3 r2, un tratto di 0,30 s) e 26 con drone assente (B4 r1, 0,42 s). Il ritardo nel dichiarare la perdita dopo un'uscita è di 0,02 s di mediana e 0,30 s al massimo.
        - Tutti e due gli episodi, e un terzo comparso solo nella replica di ieri (B6, 26 frame), sono **riprese spontanee del tracker dopo "lost"** con confidenza appena sopra la soglia (0,26–0,30) su sfondo o bordo: proposta P6.
      - **Variabilità tra due esecuzioni identiche** (oggi contro 16–17 novembre): copertura per scenario entro 0,8 punti. Gli episodi pericolosi invece compaiono o no (B6 a 0 dB: 26 frame ieri, 0 oggi): vanno confrontati su più esecuzioni, o contati comunque come presenti.
      - Quasi tutti gli spezzoni sono a 0 dB, mentre l'impostazione attuale è 6 dB: B6 e B2 a 0 dB sono prove di stress.
   3. 🟡 taratura delle soglie con vincoli di sicurezza (zero agganci sulla scena vuota, bersaglio sbagliato praticamente zero).
      - ✅ P6, ripresa spontanea da "lost": applicata il 2026-11-19 (sezione "Proposta P6").
      - ✅ **Soglia di aggancio** (`CV_SIAMFC_ACQUIRE_MIN_SCORE`, `CV_DETECTOR_CONFIRM_FRAMES`), 2026-11-19.
        - Stima offline prima dei replay (`runs/v4_acq/sim_acquire.py`, uscita in `sim_rc035_r2.txt`): il confermatore rieseguito sui box grezzi del detector (`*_detections.csv`) prima di ogni aggancio vero. Riproduce 94 agganci veri su 94; nessun aggancio falso previsto fino a 0,35. Soglie ≤ 0,35 escluse per il margine troppo piccolo sulla scena vuota.
        - Replay di 3 varianti, ognuna sulle 29 registrazioni e sui 16 spezzoni di scena vuota, con P6 applicata (circa 2 ore e 50 minuti in tutto; `runs/v4_acq_t050_k2`, `..._t040_k3`, `..._t040_k2`; script `run_acq.sh` / `run_acq_resume.sh`; confronto in `runs/v4_acq/compare.txt`, episodi in `episodes.txt`). Riferimento: le due esecuzioni di P6 a 0,5 / 3.

        | score / conferme | copertura | a 6 dB (7 registrazioni) | bersaglio sbagliato (frame) | episodio pericoloso più lungo | riaggancio mediana / max |
        |---|---|---|---|---|---|
        | 0,5 / 3 (P6) | 85,1 % | 95,1 % | 29 | 0,30–0,32 s | 0,52 / 3,32 s |
        | **0,5 / 2** | 86,1 % | 96,4 % | 0 | 0,22 s | 0,38 / 2,17 s |
        | 0,4 / 3 | 86,2 % | 96,0 % | 27 | 0,30 s | 0,53 / 2,30 s |
        | 0,4 / 2 | 87,6 % | 97,2 % | 34 | 0,43 s | 0,34 / 2,17 s |

        - In tutte le varianti: **0 falsi allarmi sulla scena vuota** e **tutti gli agganci del detector sul drone** (94–116). I frame sul bersaglio sbagliato vengono tutti da episodi successivi a un aggancio corretto, con il tracker fermo sullo sfondo mentre il drone si sposta (B3 r2; B6 6 dB r3 in 0,4 / 2). Compaiono o spariscono con i tempi degli eventi, non dipendono dai valori di aggancio.
        - Margine sulla scena vuota: il box più forte ha score 0,33 (A10, 0 dB, luci spente); a 6 dB 0,26 (A20, solo 4 spezzoni sulla stessa parete). Con 0,4 restano 0,07 contro un falso positivo fisso, che per la sorgente è indistinguibile da un drone fermo (limite noto della Fase 3). La soglia di score è l'unica protezione contro questo caso; il numero di conferme filtra solo i falsi positivi di un istante.
        - 0,4 / 3 non è migliore di 0,5 / 2 (stessa copertura, riaggancio più lento).
        - Nella variante 0,4 / 2, B6 6 dB r3, frame 2450–2486: **ripresa spontanea sbagliata a confidenza 0,36**. Il tracker era fermo sullo sfondo accanto al drone; la confidenza è scesa a 0,23, poi è risalita a 0,36–0,47 sullo sfondo. Bersaglio sbagliato per 0,59 s, a circa 10 mrad dal drone, chiuso dalla verifica. Il detector dava 0,22–0,40 sul drone, quindi la soglia di aggancio non c'entra. È la prima ripresa sbagliata sopra `recover_conf` 0,35; con la configurazione scelta non si presenta. P6 non modificata.
        - Guadagno: solo 7 registrazioni con drone (B6 6 dB, C) e 4 di scena vuota (A20–A23) sono a 6 dB, l'impostazione attuale; le altre sono state registrate prima della decisione. Oltre metà dei frame persi è in quattro registrazioni a 0 dB con sfondo scuro (B6 r2–r4, B2 r4). A 6 dB le perdite sono quasi tutte in B6 6 dB r3 (85 % con 0,5 / 2).
        - **Scelta dell'utente (2026-11-19): 0,5 / 2** (raccomandata). Applicata: `CV_DETECTOR_CONFIRM_FRAMES = 2` in `settings.py` (era 3), `CV_SIAMFC_ACQUIRE_MIN_SCORE` resta 0,5; default di `ConfirmerConfig.frames_required` portato a 2, perché il replay usa i default delle dataclass. Test nuovo `test_acquisition_defaults_are_the_values_chosen_after_the_v4_replays`. Suite: 322 passati + 1 fallimento noto. Replica di conferma non fatta: la configurazione scelta coincide con `runs/v4_acq_t050_k2`, e le due esecuzioni di P6 differivano al massimo di 0,1 punti.
      - Da valutare (non proposti né approvati): `reinit_iou` più alto per correggere prima la deriva del box (B1 r2); verifica più frequente quando la confidenza è intermedia, per accorciare gli episodi rimasti (tracker fermo sullo sfondo, ritardo di uscita, fino a 0,3 s); dimensione minima dei box legata alla distanza di esercizio (eliminerebbe i box piccoli della scena vuota, 38–61 px).
   4. validazione finale.

   Facoltativi, da decidere dopo la fase 2: P5, nuovo training del detector con frame IDS, V4b, V3.
6. V7, poi V8 al banco.
