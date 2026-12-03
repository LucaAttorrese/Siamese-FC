# CLAUDE.md — Siamese-FC / cuasp_siamfc

Contesto per Claude Code su questa repository, in particolare sul PC di training ed esercizio: portatile con **RTX 5060 Laptop (8 GB)**,
Ryzen 7 260, 31 GB di RAM. Ha sostituito il PC con RTX 5090 previsto in origine (decisione del 2026-11-06).
Il piano dettagliato, con lo stato di ogni fase, è in [PLAN.md](PLAN.md). La procedura operativa per questo PC è in
[cuasp_siamfc/README.md](cuasp_siamfc/README.md) (sezione "Using this repository on the training PC").

## Regole di lavoro (decise dall'utente, vincolanti)

- **Rispondere all'utente in italiano.** Codice, commenti e README della cartella `cuasp_siamfc` sono in inglese.
- **Nessuna operazione git che modifichi lo stato** (commit, branch, checkout, push, reset, ...) **senza un permesso esplicito dato in quel momento.** Anche se un piano dice "commit", chiedere. Comandi git in sola lettura (`status`, `diff`, `log`) sono liberi. I commit e i push li fa l'utente.
- **La repository C-UASP non si modifica mai.** Se presente sulla macchina, si legge soltanto. Il lavoro avviene sulle copie in `cuasp_siamfc/` (provenienza e hash in `cuasp_siamfc/PROVENANCE.md`).
- **Sicurezza** (sistema di puntamento fisico, regole di C-UASP): non indebolire limiti, clamp, controlli di freschezza del campione o stop su perdita; nessuna conversione di unità implicita. Le prove dal vivo partono con `CV_CUAS_ENABLE_MOTOR_COMMANDS = 0`.
- **Motori disabilitati di default** (`CV_CUAS_ENABLE_MOTOR_COMMANDS = 0` in `settings.py`, decisione del 2026-11-10). **Quando si arriva alla prova con motori abilitati (V8), ricordarlo all'utente prima di iniziare:** vanno abilitati esplicitamente e solo per quella prova.
- Prima di comandi lunghi o costosi (training, download di GB, ricerche di iperparametri) indicare durata e spazio previsti. I processi lunghi vanno in background, con un controllo che si fermi anche in caso di errore.
- Le proposte P1–P5 in `PLAN.md` **non sono approvate**: chiedere prima di applicarle. P6 è stata approvata e applicata il 2026-11-19.

## Cos'è questo progetto

Sostituire, nel sistema di puntamento C-UASP, il tracking basato su marker ArUco con il tracker visivo **SiamFC** sul drone,
più un detector **YOLO** per l'inizializzazione e il riaggancio. A valle non cambia nulla: `CameraCorrection` in rad → PBVS → dispatcher motori PCMM/KAS.

- La radice della repo è un fork del codice MATLAB originale di SiamFC (`tracking/`, `training/`, `util/`). Serve **solo come riferimento**, insieme ai sorgenti CFNet in `reference/cfnet/`.
- Tutto il codice Python è in `cuasp_siamfc/`.
- Camera: IDS **U3-33DxXCP-M** (Sony IMX900, global shutter, sensore 2064x1552, pixel 2,25 µm), Mono8, teleobiettivo. Dal 2026-11-16: **2040x1536, esposizione 15 ms, banda 300 MB/s → 62,6 fps**, verificato con la camera.
- Pesi SiamFC: **CFNet Baseline-conv5, variante in grigio** (`baseline-conv5_gray_e100`). L'originale del 2016 non è più scaricabile.
- Detector: Ultralytics YOLO11s. Licenza AGPL-3.0, accettata perché per ora è solo una validazione.
- Distanza: Z fissa configurabile per la parallasse camera→laser.
- Bersaglio: **DJI Mavic Mini o simile a 20–22 m** (circa 130–340 px di lato nel frame IDS; Z fissa proposta 21 m).
- Ambiente operativo: **al coperto e illuminato** (deciso il 2026-11-09). Il caso notturno all'aperto non è prioritario. I dataset di training sono all'aperto, quindi i frame IDS dell'ambiente reale sono la priorità per la validazione.

## Struttura

```
PLAN.md                         piano e stato delle fasi (leggere per primo)
RECORDING_PROTOCOL.md           protocollo delle riprese IDS per V4 (per chi registra)
cuasp_siamfc/
  README.md                     setup del PC di training, comandi, validazione, licenze
  PROVENANCE.md                 file copiati da C-UASP + SHA256
  control/cuasp.py              supervisore C-UASP (copia); SiamFC di default (CV_TARGET_TRACKER)
  control/suncubes/             camera.py, motors.py, settings.py (copie C-UASP, modificate per SiamFC)
  control/suncubes/siamfc_source.py  sorgente camera ids_siamfc: macchina a stati, geometria Z fissa, adapter
  control/suncubes/siamfc/      port SiamFC (convert_matconvnet, net, tracker, imresize) + detector.py (YOLO)
  tools/                        eval_sequence, bench_siamfc, prepare_yolo_dataset, train_detector,
                                eval_detector, replay_siamfc_source, record_ids,
                                prelabel_ids + review_labels + ids_labels (etichette V4)
  tests/                        test C-UASP copiati + test SiamFC, detector, adapter, e2e con cuasp.main()
  .venv/                        ambiente Python (gitignored)
pretrained/                     pesi CFNet .mat e .pth convertiti (gitignored)
datasets/                       dataset + MANIFEST.md (link, hash, ricostruzione; dati gitignored)
runs/                           output dei training e delle analisi (gitignored); runs/v4_labels: cache delle rilevazioni e backup delle etichette
labels/ids/                     etichette V4 delle registrazioni IDS (CSV + JSON, versionate: contengono il lavoro di revisione dell'utente)
reference/cfnet/                sorgenti MATLAB di CFNet usati come riferimento
demo-sequences/vot15_bag/       sequenza demo per i controlli di regressione
```

## Comandi frequenti (PowerShell, da `cuasp_siamfc/`)

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python tools\bench_siamfc.py --weights ..\pretrained\networks\baseline-conv5_gray_e100.pth
.\.venv\Scripts\python tools\eval_sequence.py ..\demo-sequences\vot15_bag --weights ..\pretrained\networks\baseline-conv5_gray_e100.pth --gray
.\.venv\Scripts\python tools\train_detector.py --data ..\datasets\yolo_uav_gray\data.yaml --imgsz 1280 --epochs 40 --workers 2 --name yolo11s_uav_gray_1280_e40
.\.venv\Scripts\python tools\train_detector.py --name yolo11s_uav_gray_1280_e40 --request-stop       # stop pulito a fine epoca
.\.venv\Scripts\python tools\train_detector.py --data ..\datasets\yolo_uav_gray\data.yaml --name yolo11s_uav_gray_1280_e40 --resume --workers 2
.\.venv\Scripts\python tools\eval_detector.py --weights ..\runs\detector\yolo11s_uav_gray_1280_e40\weights\best.pt --data ..\datasets\yolo_uav_gray\data.yaml
# sorgente ids_siamfc completa su una sequenza registrata (DUT o IDS); --empty-scene per i falsi allarmi
.\.venv\Scripts\python tools\replay_siamfc_source.py ..\datasets\DUT-Anti-UAV\tracking\Anti-UAV-Tracking-V0\video01 --gt ..\datasets\DUT-Anti-UAV\tracking\Anti-UAV-Tracking-V0GT\video01_gt.txt
```

Stop e ripresa del training: `--request-stop` crea `runs/detector/<name>/STOP`. Il training finisce l'epoca in corso, salva `last.pt` ed esce con codice 3. Non usare `trainer.stop` né la fine normale di Ultralytics per fermare un run da riprendere: `final_eval()` chiama `strip_optimizer` su `last.pt` e la ripresa diventa impossibile.

Riferimenti di regressione:
- pytest: tutto verde tranne `test_multi_marker_fusion.py::test_settings_default_target_offsets_match_restored_rig_values`, che fallisce già in C-UASP;
- `vot15_bag` con la rete grigia: IoU medio 0.796, errore medio del centro 5.9 px. Il tempo varia con la macchina, la precisione no.

## Insidie già incontrate

- **PyTorch su GPU Blackwell** (RTX 5060 Laptop di questo PC, come qualsiasi RTX 50xx): serve l'indice **cu130** (`sm_120`). La build cu126 si ferma a `sm_90` e qui non parte.
- **Python ≥ 3.13 su Windows**: con 3.12 `time.monotonic()` avanza a scatti di 16 ms, più di un frame a 70 Hz. C-UASP lo usa per età e freschezza dei campioni, e `test_read_candidate_reuses_cached_result_for_unchanged_sequence` fallisce a intermittenza. La venv va creata con `py -3.13 -m venv .venv`.
- **Script con worker su Windows**: qualsiasi script che lancia un training Ultralytics con `workers > 0` deve avere `if __name__ == "__main__":`, altrimenti i processi figli rieseguono lo script e il training si ferma con `RuntimeError` (`freeze_support`). `train_detector.py` è già a posto.
- **torchvision solo CPU**: installare torch e torchvision dallo stesso indice CUDA **prima** di `ultralytics`. Altrimenti pip prende torchvision da PyPI e NMS fallisce su CUDA.
- **OpenCV**: `ultralytics` installa anche `opencv-python` accanto a `opencv-contrib-python`. Controllare che `cv2.aruco` esista.
- **Training su Windows**: i worker del dataloader impegnano circa 1.7 GB di memoria virtuale ciascuno, e la validazione ne usa il doppio. Con 4 worker il portatile è andato in `WinError 1455` e la validazione si è bloccata senza errori. Usare **`--workers 2`**; la ripresa da `last.pt` si fa con `train_detector.py --resume`.
- **Google Drive**: i file grandi possono dare "Quota exceeded" (pagina HTML di circa 2 KB al posto dello zip). Controllare dimensione e SHA256 di ogni download (`datasets/MANIFEST.md`).
- **Fedeltà al riferimento MATLAB** (vedi README, "Known reference quirks"): crop centrati 1 px prima, `imresize` bicubica di MATLAB, ricerca del picco column-major. Sono riprodotti apposta: non "correggerli" senza misurarne l'effetto.
- **Impostazioni della camera rifiutate in silenzio**: `camera.py` (C-UASP) usa `_try_set_node`, che ignora gli errori. `settings.py` è solo una richiesta: verificare sempre in `camera.readback` del `meta.json` di `record_ids.py` (v2) o con una lettura in sola lettura dei nodi.
- **Risoluzione e focale** (2026-11-16). La camera parte da `UserSet1` con ROI 2040x1536 a offset (8, 8); il 2592x1944 ereditato veniva rifiutato, ora `settings.py` chiede 2040x1536. È la risoluzione delle calibrazioni: il runtime riscala K con fattore 1 e l'ambiguità del 27 % non si presenta.
  - **Calibrazione scelta dall'utente** (2026-11-16): resta l'override `calibration_legacy_20260921_x_test.yaml` (fx 24 119, cx 1140) e non il più recente `calibration.yaml` (fx 21 062, cx 697), con le incoerenze accettate: fx da 47–54 mm contro il "16mm" scritto nei YAML. Non riproporre il cambio.
  - La calibrazione vale solo con il ROI di `UserSet1` (il runtime non imposta gli offset): non salvare UserSet né cambiare il ROI con IDS Cockpit.
- **Frame rate**: il limite era il `DeviceLinkThroughputLimit` di 162 MB/s salvato nella camera (43,2 fps a qualsiasi esposizione). Ora il runtime lo porta a 300 MB/s (`CV_IDS_LINK_THROUGHPUT_LIMIT_BPS`). Massimi con 300 MB/s: 47,7 fps a 20 ms, 62,6 a 15 ms (scelto dall'utente), 67,9 a 12 ms o meno; **70 Hz non raggiungibile** con questo ROI. Il ciclo di `cuasp.py` gira a `CV_CUAS_LOOP_HZ` = 70, ma invia comandi motore solo con un frame nuovo (`_is_new_visual_sample`).
- **Unità del guadagno**: corretto il 2026-11-16 (`_set_gain_db()` in `camera.py`). Da dB a fattore lineare (1,0–15,85 su questa camera); fuori range l'avvio della camera fallisce. A 15 ms le immagini sono il 25 % più scure che a 20 ms: +2,5 dB le riportano al livello precedente.
- **Binding IDS** (2026-11-11): l'SDK IDS peak 26.06.1 non include wheel Python; i binding vengono da PyPI (`ids_peak==1.17.0`, `ids_peak_ipl==1.18.0`, extra `ids` in `pyproject.toml`), già installati nella venv. In `camera.py` (C-UASP) `_buffer_to_mono8_numpy()` chiama `ConvertTo("Mono8")` con una stringa, che `ids_peak_ipl` 1.18 rifiuta; l'errore viene ignorato e l'immagine usata così com'è. Va bene perché la camera consegna davvero Mono8 (`PixelFormat` riletto, immagini verificate il 2026-11-16).
- **Camera senza immagini con LED verde: trigger hardware in `UserSet1`** (2026-11-30). Qualcuno ha salvato in `UserSet1` (caricato all'accensione) `TriggerMode=On`, sorgente `Line0`, su `FrameStart` ed `ExposureStart`, più esposizione 1 ms e 300 MB/s. ROI invariato. La camera non trasmetteva, nemmeno in IDS peak Cockpit.
  - Il trigger serve a qualcuno in futuro (indicazione dell'utente): **non salvare `UserSet1`**.
  - Da allora `camera.py` (`_disable_triggers()`) mette `TriggerMode=Off` su tutti i selettori a ogni avvio, verifica la rilettura e fa fallire l'avvio se non ci riesce (`PROVENANCE.md`, cambiamento 6; 4 test nuovi, suite 331 passati + 1 fallimento noto). Verificato con la camera: 62,3 fps partendo dal trigger attivo.
  - Cockpit, dopo aver ricollegato la camera, va sistemato a mano (*Trigger Mode* su *Off* per *Frame Start* ed *Exposure Start*) oppure avviando una volta il runtime o `record_ids.py`.
  - Il processo `python3.13` della sessione Windows 2 (altro account), aperto dal 27/11, non tiene la camera: risultava apribile in Control.
- **Memoria virtuale esaurita da Esplora risorse** (2026-11-11): `explorer.exe`, aperto dal 7 novembre, aveva 101 GB di memoria privata. La memoria virtuale del sistema era esaurita (0,3 GB liberi su 127) e ogni nuovo processo Python falliva all'avvio con `OpenBLAS error: Memory allocation still failed`. Non è un errore del codice. Rimedio: Gestione attività → Esplora risorse → Riavvia (lo fa l'utente; non terminare processi di sistema). Probabile causa: miniature di cartelle con moltissime immagini (dataset, registrazioni).

## ▶ PUNTO DI RIPRESA (aggiornato al 2026-11-16)

**Fasi 0–4 completate.** Il codice è pronto per girare dal vivo con la camera IDS: `cuasp.py` in modalità SiamFC, motori disabilitati di default.

**Prima prova con la camera fatta (2026-11-16)**, con camera collegata a questo PC:
- immagini in `recordings/20261116_11*_prova_camera` e `..._prova_readback`;
- Mono8 corretto, 0 perdite, 43,2 fps, frame 2040x1536, 0,3–0,5 MB per frame;
- scena di prova (una parete) scura: livello medio 26–84 su 255, p99 35–113;
- dettagli su camera, focale, frame rate e guadagno nelle insidie qui sopra.

`record_ids.py` è passato alla v2: dimensione reale dei frame, livelli di grigio, rilettura dei nodi della camera dopo la registrazione, `checks` in `meta.json`. Test: 13 in `test_record_ids.py`.

**Decisioni dell'utente del 2026-11-16, applicate e verificate con la camera** (`recordings/20261116_113901_prova_15ms`: 62,61 fps, 0 perdite, rilettura 300 MB/s, 15 ms, guadagno 1,0, 2040x1536 a (8, 8)):
1. esposizione 15 ms e banda 300 MB/s: nuova impostazione `CV_IDS_LINK_THROUGHPUT_LIMIT_BPS`, applicata da `camera.py`;
2. `CV_IDS_WIDTH`/`HEIGHT` = 2040x1536;
3. guadagno: conversione esplicita da dB a fattore in `camera.py`;
4. calibrazione: resta l'override `_x_test`; in `cuasp.py` è cambiato solo un commento.

Sono documentate in `PROVENANCE.md` (cambiamenti di comportamento 3–5) e nel README. Test nuovi in `tests/test_ids_camera_settings.py` (17). Suite: 281 passati + 1 fallimento noto.

**Prova in sala fatta dall'utente (2026-11-16, 15 ms, guadagno 0 dB)** su `recordings/20261116_115630_prova_sala` e `..._115714_prova_sala`:
- luci spente: media 55, p1–p99 43–74;
- luci accese: media 82, p1–p99 60–117;
- in entrambe 62,6 fps, 0 perdite, nessun avviso. **Guadagno non necessario**; la condizione di esercizio è a luci accese.
- L'inquadratura è la stessa parete delle prove del mattino: chiesto all'utente se è lo sfondo reale di volo.

**Sessioni di registrazione avviate dall'utente il 2026-11-16.**
- **Blocco A (scena vuota) fatto e analizzato**: 12 spezzoni, nessun aggancio né frame affidabile. Box grezzi del detector a zero in 11 spezzoni; in A10 a luci spente box deboli (score ≤ 0,33, contro 0,5 per agganciare) su due macchie chiare della parete. Dettagli in PLAN, punto 4b; risultati in `runs/v4_blockA/`.
- Lo spezzone con oggetti in movimento non è stato fatto, perché l'utente dice che nel caso d'uso non ci saranno. È consigliato per sicurezza (una persona nell'inquadratura), facoltativo.
- **Non analizzare mentre l'utente registra**: sullo stesso portatile si rischiano perdite di frame.
- **Blocco B in corso.** Primo spezzone, B1 con il drone **fermo a terra**: detector 290/290 (score 0,70–0,75), aggancio in 0,27 s, tracking al 100 %. Dettagli in PLAN, punto 4b; risultati in `runs/v4_blockB/`.
  - **Escludere `recordings/20261116_145249_B1_stazionario_a_terra`** (spezzone breve con un oggetto nell'inquadratura, indicazione dell'utente). Non cancellarlo.
  - **B1 in volo stazionario fatto** (2 spezzoni, ore 16:29 e 16:31, tardo pomeriggio quasi buio con luci accese, livello medio 30–35): aggancio in 0,26 s, tracking al 100 %, detector 0,70–0,76 in tutte le rilevazioni. Il buio non pesa e il guadagno non serve.
  - In r2 il box del tracker scivola verso l'alto del drone fino a circa 30 px, prima che la verifica lo corregga (`reinit_iou` 0,5). Da valutare in V4 un `reinit_iou` più alto; non applicato.
  - **B2 fatto di sera** (fuori buio, condizione peggiore e non d'uso), 4 spezzoni:
    - con sfondo chiaro tracking al 100 %;
    - davanti alla fascia scura (r2) e alla porta scura (r4) 81 % e 40 %. Il detector dà score bassi sul drone scuro su sfondo scuro, le verifiche falliscono e il riaggancio tarda 3–11 s;
    - nessun falso bersaglio;
    - schiarendo i frame ×2 il detector torna sopra 0,5 nel 66–100 % dei casi. Dettagli e rimedi (non applicati) in PLAN, punto 4b.
  - **B3–B7 fatti il 2026-11-17 mattina.** Cielo nuvoloso e luci al massimo, livello medio 24–44: la scena scura è una condizione d'uso reale.
    - Sfondi chiari: tracking 89–100 %. Porta o angolo scuro a 0 dB: 34–41 %.
    - **3 spezzoni B6 a +6 dB** sugli stessi sfondi (`CV_IDS_GAIN_DB` portato a 6 con permesso, poi **riportato a 0.0**, file uguale al commit): 87–97 %. Il guadagno risolve gran parte del problema.
    - Nessun falso bersaglio, verificato sulle immagini.
    - B7 al 100 % a 18,9, 21,2 e 23,4 m. Il `meta.json` dello spezzone a 23 m riporta 21,2 per errore (la distanza vera è nelle note). Dettagli in PLAN, punto 4b.
    - **Decisione dell'utente (2026-11-17): `CV_IDS_GAIN_DB = 6.0`** per i blocchi successivi e come impostazione attuale (luce d'uso prevista simile al 16–17 novembre). Aggiornati test, `PROVENANCE.md` (cambiamento 5) e README.
    - La normalizzazione della luminosità prima del detector è salvata come **proposta P5** in PLAN, da valutare in seguito; non è approvata.
    - **Scena vuota a +6 dB (A20–A23) fatta:** nessun aggancio. Box grezzi solo in A20: 11 deboli (≤ 0,26, 38–61 px) al bordo inferiore.
  - **Blocco C fatto** (4 spezzoni, +6 dB; i due "C1_lento" sono in realtà C2):
    - tracking al 100 %; marker letti nell'82–100 % dei frame;
    - centro dei marker contro centro del box SiamFC: 0,03–0,6 mrad di mediana;
    - i marker su asta laterale allargano il bersaglio a circa 500 px. Dettagli in PLAN, punto 4b.
  - Blocco D (facoltativo) rimandato: per ora l'utente non può farlo. **Sessione di registrazione chiusa il 2026-11-17.**
  - **V4 anticipato** rispetto a V3 e V4b (decisione dell'utente del 2026-11-17).
    - **Fase 1 (etichette) completata il 2026-11-18**: 29 registrazioni in `labels/ids/`, rivedute dall'utente. Non rigenerarle mai (`--force`): contengono la revisione. Backup in `runs/v4_labels/backups/`.
    - Convenzione per il drone in parte fuori dal frame in PLAN, "Ordine di esecuzione" punto 5.
    - `review_labels.py` ignora il Bloc Maiusc dal 2026-11-18: prima, con il Bloc Maiusc attivo, funzionava solo lo spazio.
    - **Fase 2 (misura di partenza) fatta il 2026-11-18**: `runs/v4_baseline/`, riepilogo con `tools/v4_report.py ../runs/v4_baseline --empty ../runs/v4_blockA`.
      - Copertura 85,3 %, errore 0,40 mrad di mediana, 0 falsi allarmi sulla scena vuota.
      - Frame persi: quasi tutti per score del detector sotto 0,5 prima dell'aggancio.
      - Episodi pericolosi: tre riprese spontanee da "lost" con confidenza appena sopra 0,25, proposta P6.
    - **Fase 3 avviata il 2026-11-18 con P6** (approvata dall'utente per implementazione e misura).
      - Implementata con valori che non cambiano il comportamento: `CV_SIAMFC_RECOVER_CONF = 0.25`, `CV_SIAMFC_RECOVER_EDGE_PX = None`. Suite: 320 passati + 1 fallimento noto.
      - **Varianti misurate il 2026-11-19** (`runs/v4_p6_*`, confronto in `runs/v4_p6/compare.txt`, dettagli in PLAN, "Proposta P6"). Il bordo a 8 px elimina il drone assente dopo un'uscita (B4 r1, 0,42 s); una soglia di ripresa ≥ 0,35 elimina le riprese sbagliate (0,25–0,27); 0,5 costa copertura. Copertura totale invariata (85,1–85,2 %).
      - Restano episodi brevi (≤ 0,32 s) **senza ripresa**, non toccati da P6: tracker fermo sullo sfondo con drone veloce (B3 r2) e ritardo di uscita. La diagnosi del 2026-11-18 su B3 r2 era in parte sbagliata (corretta in PLAN).
      - **P6 applicata il 2026-11-19, valori scelti dall'utente: `CV_SIAMFC_RECOVER_CONF = 0.35`, `CV_SIAMFC_RECOVER_EDGE_PX = 8.0`** (anche come default di `SessionConfig`, perché il replay usa i default delle dataclass; test `test_replay_defaults_match_the_runtime_settings`). Replica di conferma uguale alla prima misura. Suite: 321 passati + 1 fallimento noto.
      - **Soglia di aggancio misurata e applicata il 2026-11-19, scelta dell'utente 0,5 / 2: `CV_SIAMFC_ACQUIRE_MIN_SCORE = 0.5` (invariato), `CV_DETECTOR_CONFIRM_FRAMES = 2`** (era 3; anche come default di `ConfirmerConfig.frames_required`).
        - Copertura 85,1 → 86,1 %, a 6 dB 95,1 → 96,4 %; riaggancio massimo 3,3 → 2,2 s.
        - 0 falsi allarmi sulla scena vuota; tutti gli agganci del detector sul drone.
        - 0,4 scartato: margine di 0,07 sul box più forte della scena vuota (0,33).
        - Risultati in `runs/v4_acq_*` e `runs/v4_acq/`, dettagli in PLAN ("Ordine di esecuzione", punto 5.3). Suite: 322 passati + 1 fallimento noto.
      - Visto nella variante 0,4 / 2: una ripresa spontanea sbagliata a 0,36, sopra `recover_conf`, per 0,59 s. P6 non modificata.
      - Solo 7 registrazioni con drone sono a 6 dB (B6 6 dB, C): le altre sono a 0 dB, registrate prima della decisione sul guadagno.
      - **Punto di mira (decisione dell'utente del 2026-11-19): centro del box**, `CV_SIAMFC_BBOX_OFFSET_PX = (0, 0)`.
        - Il laser dovrebbe andare leggermente più in basso, di quanto va misurato al banco; poi `(0, +dy)` in px (1 cm a 21 m ≈ 11,5 px).
        - In V7 il riferimento è il punto medio semplice dei marker, senza i 5 cm di `CV_CUAS_TARGET_MIDPOINT_OFFSET_CM`.
        - Dettagli in PLAN, "Decisioni prese con l'utente".
      - **V7 avviato il 2026-11-23** (l'utente vuole chiudere SiamFC prima di SiamMask).
        - Limite di accettazione deciso: scarto medio ≤ 0,5 mrad per asse e 95 % dei frame entro 1,5 mrad. L'utente recupera la dimensione dello spot laser per rivederlo.
        - Strumento `tools/v7_compare.py` con 5 test. Suite: 327 passati + 1 fallimento noto.
        - Anteprima sul blocco C (`runs/v7/`, dettagli in PLAN, sezione "V7"):
          - segni corretti;
          - parte del tracker entro i limiti in tutte e 4 le registrazioni;
          - 3 su 4 non superano il limite per la parte geometrica: i marker danno 22,7–23,5 m, la Z fissa è 21 m.
        - Da chiedere/misurare: lato reale dei marker e distanza tra i loro centri sull'asta; distanza vera al banco.
        - Il braccio camera→laser della calibrazione in uso è 25,6 cm, non 18: commento in `settings.py` e PLAN corretti.
      - **P7 SiamMask, passo 0 (fattibilità) fatto il 2026-11-19**, approvato dall'utente mentre V7/V8 aspettano. Dettagli in PLAN, "Proposta P7".
        - Codice in `cuasp_siamfc/experiments/siammask/`, fuori dal runtime; pesi in `pretrained/siammask/`; sorgenti originali in `reference/siammask_dl/`.
        - Solo box, FP16 con batch norm fuse: 5,9 ms, come SiamFC anche con YOLO in parallelo.
        - Solo tracker sulle 29 registrazioni: fallimenti 13 → 1, deriva 6124 → 284 frame, errore 0,71 → 0,32 mrad, AUC della confidenza 0,54 → 0,85. Senza la verifica, quindi più duro del runtime.
        - I passi 1–2 (integrazione, misura V4) non sono approvati.
        - **Branch `siamMask-python`** creato il 2026-12-03 da `e4e7539` (operazione git fatta da Claude con permesso esplicito dell'utente, solo per quella volta) per lavorare su SiamMask.
        - **Controllo sui simulati e sul reale del 30/11 fatto il 2026-12-03** (`runs/siammask_sim/`, tabella in PLAN, "Proposta P7"; `compare_ids.py` ora accetta `--name/--frames/--gt/--fx`). Solo tracker, 0 fallimenti per entrambi:
          - drone piccolo a 1 km (36x12 px): **SiamFC migliore** (0,7 contro 2,1 px), per il passo 8 di SiamMask;
          - turbolenza: SiamMask elimina lo scivolamento di +4 px di SiamFC;
          - Mavic reale in movimento: SiamFC scivola verso l'alto di 23 px, SiamMask resta centrato (5 px);
          - nelle altre sequenze SiamMask uguale o migliore; il box della maschera non è sempre migliore del box RPN.
        - **Passo 1 (integrazione) fatto il 2026-12-03** (approvato dall'utente), sul branch `siamMask-python`, non committato:
          - `CV_SIAMFC_TRACKER_BACKEND = "siamfc"` (default invariato) o `"siammask"`; `CV_SIAMMASK_WEIGHTS_PATH/_SHA256/_FP16/_PARAMS`;
          - codice in `control/suncubes/siammask/`; replay con `--tracker siammask`; test `tests/test_siammask_backend.py`;
          - suite 353 passati + 3 falliti: il noto più due per le impostazioni `V8 TEMPORARY`.
          - Sorgente completa (`runs/siammask_step1_smoke/`): Mavic reale in movimento 0,51 → 0,33 mrad, stazionario 0,26 → 0,14 mrad; turbolenza 3,2 → 1,9 px; drone a 1 km 1,0 → 2,1 px (peggio). Stessa copertura, 0 frame sbagliati.
          - La confidenza di SiamMask è più alta (p5 0,91–1,00): le soglie tarate su SiamFC vanno riverificate nel passo 2, che non è approvato.
        - **▶ PROSSIMO PASSO quando l'utente riprende: passo 2 di P7**, piano completo in PLAN, "Passo 2 — piano pronto".
          - Chiedere l'approvazione e confermare che l'utente non stia registrando.
          - Lanciare in background `runs/v4_siammask/run_siammask.sh` (29 registrazioni + 16 scene vuote, `--tracker siammask`, circa 35–40 minuti).
          - Poi `v4_report.py` e confronto con `runs/v4_acq_t050_k2` (SiamFC, stesse impostazioni); controllo delle soglie di confidenza.
      - **Validazione del simulatore ottico avviata il 2026-11-27** (richiesta dell'utente; dettagli in PLAN, "Validazione del simulatore ottico").
        - Video di prova: Phantom 3 a 1 km, camera Jaegar MK4 + 800 mm, 1800 frame 960x540 a 30 fps.
        - Dati copiati in `datasets/sim_phantom3_1km/` (hash in `datasets/MANIFEST.md`) dall'altro account del PC, `C:\Users\SunCubes-LAP-03_user\Desktop\Fede V\optical simulations`. Gli originali si leggono soltanto.
        - Ground truth per differenza con lo sfondo fermo, coerente con la traiettoria del simulatore entro 1 px; risultati in `runs/sim_phantom3_1km/`.
        - Copertura 99,8 %, errore 2,1 px (21 µrad), 0 frame pericolosi; scenario facile.
        - Il YAML del progetto non coincide in tutto con il video: da chiarire con l'autore.
        - Visione con `review_labels.py` (ground truth in verde, box SiamFC in blu con `d`): `--labels ..\runs\<run>\review\<nome>.csv --fps <fps> --start 0`, file creati da `runs/<run>/sim_to_review.py`.
        - **Prossimo passo deciso dall'utente:** confronto tra reale e simulato.
          - Si registrano la scena vuota (prima e dopo) e il Mavic fermo su un supporto, più un oggetto di dimensione nota.
          - Il simulatore inserisce il Mavic nel video vuoto.
          - Rimandato per problemi alla camera (2026-11-27). Registrare in PNG con la distanza misurata.
        - **Secondo video, camera in movimento** (`datasets/sim_phantom3_1km_cdyn/`, 100 frame, forse 2 fps):
          - ground truth con filtro passa-alto (la differenza con lo sfondo qui non funziona); risultati in `runs/sim_phantom3_1km_cdyn/`;
          - copertura 96–97 %, errore 1,6–1,8 px, 0 frame pericolosi;
          - confidenza del tracker più bassa (mediana 0,51, minima 0,29) per il cambio di assetto del drone;
          - il moto del drone rispetto al cielo non torna con il CSV: servono dal simulatore il moto della camera e gli istanti dei frame.
        - **Terzo video, camera in movimento e turbolenza leggera** (2026-11-30, `datasets/sim_phantom3_1km_cdyn_turb/`, da `D:\Fede V\V-optics Systems software\simulazioni\`):
          - 4178 frame, circa 30 fps stimati; due aerei estranei dal frame 3785 circa, mai rilevati dal detector;
          - copertura 99,9 %, 0 frame pericolosi, errore 3,2 px;
          - nei frame 1000–3000 il box di SiamFC scivola di 4–10 px a destra e la verifica non lo corregge (IoU con il detector 0,6–0,7, sopra `reinit_iou` 0,5): stesso fenomeno di B1 r2; risultati in `runs/sim_phantom3_1km_cdyn_turb/`.
        - **Primo confronto reale contro simulato (2026-11-30)**: Mavic Mini in volo stazionario a 21,31 m (`recordings/20261130_133118_..._valido_1`) contro `datasets/sim_mavic_21m_ids/`; risultati in `runs/sim_vs_real_mavic_21m/`, dettagli in PLAN.
          - **Reale:** aggancio in 0,16 s, tracking al 100 %, errore 0,26 mrad di mediana, detector 0,78–0,80.
          - **Simulato:** detector con mediana 0,12; aggancio a 4,9 s, poi perso dopo 28 frame.
          - Il drone simulato è bianco saturo; lo sfondo ha contrasto esagerato; risoluzione 1280x962.
          - La mesh è senza eliche: 202 mm di larghezza contro 266 px (≈ mm) del reale, quindi −25 % in larghezza e −19 % in altezza.
          - Traiettorie per il simulatore dei due video con drone (stazionario e in movimento) in `runs/sim_vs_real_mavic_21m/traiettorie/`, con `LEGGIMI.txt`: box vero riproiettato con il modello di camera del simulatore, z costante a 21,31 m.
          - **Seconda simulazione "realistica"** (`datasets/sim_mavic_21m_ids_v2/`, 150 frame, 5 s), con contrasto corretto e posizione presa dal CSV:
            - aggancio in 0,13 s, 146/150 frame affidabili, detector con mediana 0,73 contro 0,79 del reale;
            - restano: niente eliche, sfondo più chiaro del 32 %, centro spostato di circa 8 px a sinistra;
            - confronto in `runs/sim_vs_real_mavic_21m/compare_5s.json`.
          - **Terza iterazione (2026-12-01): repliche di 60 s dei due video con drone**, da `C:\Users\SunCubes-LAP-03_user\Documents\V-optics video drone\` a `datasets/sim_mavic_21m_{stazionario,movimento}_v3/`:
            - SiamFC come sul reale: 1796/1800 frame affidabili, confidenza simile;
            - detector più basso di 0,08–0,10; in movimento 175 istanti sotto 0,5 contro 27 del reale;
            - centro spostato di circa 10–13 px;
            - `compare_v3.json` e video `confronto_v3_*_60s.mp4` in `runs/sim_vs_real_mavic_21m/`.
      - **Simulazione drone a 10 m/s a 1 km** (2026-12-03, `datasets/sim_drone_1km_10ms/`, 300 frame 1280x962 a 30 fps, camera ferma; risultati in `runs/sim_drone_1km_10ms/`):
        - ground truth dalla differenza con lo sfondo, coerente con la traiettoria (24,4 px/m, residuo circa 3 px, forse mezzo frame di sfasamento); drone di circa 36x12 px, 8,1 px/frame;
        - **con le impostazioni attuali nessun aggancio**: il detector vede il drone (80/82 rilevazioni ≥ 0,5), ma tra due rilevazioni il drone si sposta di 1,1–3,1 volte √(w·h) (circa 21 px) e la conferma (`CV_DETECTOR_CONFIRM_MAX_SHIFT = 1.0`) non scatta mai;
        - diagnostica solo nel replay con `--detector confirm_max_shift=1.5` (o 2, 3,5: stesso risultato): aggancio al frame 4, copertura 98,7 %, errore del centro 1,0 px, IoU 0,86, confidenza ≥ 0,86. Impostazione del runtime non cambiata.
      - **Registro CSV per frame in `cuasp.py`** (2026-12-01, richiesta dell'utente per la prova dal vivo di V7 a motori spenti):
        - impostazioni `CV_CUAS_FRAME_LOG = 1` e `CV_CUAS_FRAME_LOG_DIR` (vuoto vuol dire `runs/live/`);
        - la sorgente SiamFC raccoglie un record per frame (`drain_frame_records()`, opzione `frame_log`): box, stato, rilevazione applicata, angoli; il ciclo aggiunge il risultato PBVS;
        - solo osservazione, non cambia decisioni; colonne nel README, sezione 8;
        - test: e2e esteso più `test_frame_log_is_off_unless_requested`; suite 332 passati + 1 fallimento noto.
      - **Prima prova dal vivo V7, motori spenti** (2026-12-01, `runs/live/cuasp_20261201_164716.*`; dettagli in PLAN, "V7 — Prima prova dal vivo"):
        - aggancio, due uscite dal campo con perdita e riaggancio in circa 2,7 s, segni coerenti, verifiche del detector 0,78;
        - **frame elaborati 53/s invece di 62,6**: `Event.wait` nel `_worker_loop` di `camera.py` dura 17 ms invece di 14,3. **Corretto con `time.sleep` il 2026-12-01** (decisione dell'utente; `PROVENANCE.md` cambiamento 7; ciclo a 70,0/s con sorgente finta). Da confermare con la camera;
        - `CV_CUAS_DEBUG_DRAW_HZ` portato da 2 a 10 su richiesta dell'utente.
        - **Prove 2 e 3** (`runs/live/cuasp_20261201_165624.*`, `..._170000.*`; tabella in PLAN):
          - 59 frame elaborati al secondo, saltati 4–6 % invece del 15 %;
          - 20 perdite su 21 al bordo (uscite dall'inquadratura), con nuovo aggancio confermato dalle verifiche;
          - una perdita a metà inquadratura per un movimento molto veloce (circa 2000 px/s, verifiche del detector fallite).
        - **Video della finestra di debug** (2026-12-01, scelta dell'utente "A, attivabile da terminale"):
          - `python cuasp.py --debug-video` scrive `runs/live/cuasp_<data_ora>_debug.mp4` (10 fps, 960 px) con il tempo `t` uguale al `t_s` del registro, più `_debug_index.csv`;
          - impostazione `CV_CUAS_DEBUG_VIDEO = 0`;
          - unica opzione da riga di comando di `cuasp.py`;
          - test e2e con finestra simulata; suite 335 passati + 1 fallimento noto.
          - Nelle prove dal vivo di oggi i frame non sono stati salvati (solo il CSV).
      - **V8 avviato il 2026-12-02** (motori accesi al banco, decisione dell'utente; il confronto numerico V7 con ArUco è rimandato).
        - **IMPOSTAZIONI TEMPORANEE in `settings.py`, marcate `V8 TEMPORARY`:** `CV_CUAS_PBVS_GAIN` (0.3 all'inizio, ora 0.75; nominale 1.0), `CV_CUAS_PBVS_MAX_ERROR_DEG = 1.0` (era 30). `CV_CUAS_ENABLE_MOTOR_COMMANDS` era 1 durante le prove, **ora 0** (2026-12-03).
        - **A fine V8** riportare guadagno e limite ai valori scelti dall'utente (nominali 1.0 e 30).
        - Con i motori a 1, `test_camera_config_routing.py` fallisce sul controllo dei motori a 0 (atteso).
        - **Prime due prove (`runs/live/cuasp_20261202_115945`, `..._120259`): motori disabilitati da soli dopo pochi secondi.** Dai dati la camera non si è mai mossa (sfondo fermo nel video) e il drone è rimasto fermo nell'immagine, con errore costante (az −0,72°, po +0,40° con guadagno 0,3) e circa 45 comandi al secondo. Ogni comando è `abs` = encoder + errore: se l'immagine non cambia, il bersaglio si sposta di continuo e il puntatore corre fino a un limite. Ipotesi scartate dopo il log del terminale: la camera è solidale e il puntatore si è mosso per 2–3 s. **Causa trovata:** l'encoder polare legge circa 180,5°, fuori dal limite software ±19,5° di `motors.py` (azimut 24,7°, limite ±29,5°). Ogni `abs` veniva quindi tagliato a po = 19,5°, cioè una richiesta di circa −161° sull'asse polare (avvisi `MOTORS: position reference clipped ... to (…, 19.5)`), e KAS ha disabilitato gli assi senza mostrare errori. Da chiarire con l'utente perché l'asse polare è a 180°. Proposta di sicurezza (non approvata): non inviare comandi e fermarsi se l'encoder è fuori dai limiti, invece di tagliare il comando verso il limite. `CV_CUAS_ENABLE_MOTOR_COMMANDS` è stato messo a 0 per precauzione, poi **riportato a 1 su richiesta dell'utente** (stesso giorno); guadagno e limite sono ancora quelli di V8. **A fine prova va riportato a 0.**
        - **Prova riuscita con gli assi dentro i limiti** (`runs/live/cuasp_20261202_152021`, guadagno 0,3, limite 1°; prima c'è anche `..._151618`, non analizzato):
          - aggancio da (−28, +26) mrad, sotto 1 mrad in circa 2,8 s, sovraelongazione in azimut di circa 6 mrad, nessuna in polare; a drone fermo errore ≤ 0,1 mrad, senza oscillazioni;
          - drone in movimento: ritardo fino a 19 mrad in azimut (circa 1,1°), drone sempre nell'inquadratura; in discesa lenta −4,5 mrad costanti in polare (ritardo);
          - una perdita all'atterraggio (confidenza 0,17), poi nessun comando accodato; comando massimo 0,39°, il limite di 1° non è mai intervenuto;
          - 58,6 fps elaborati, detector 51 ms di mediana. L'utente giudica le prestazioni paragonabili a quelle con ArUco.
        - **Guadagno riportato a 1.0 su richiesta dell'utente** (stesso giorno), prova `runs/live/cuasp_20261202_153821` (non analizzata); poi **guadagno a 0.6** su richiesta dell'utente (`..._154026`). Limite ancora 1° (`V8 TEMPORARY`), motori ancora a 1.
        - **Confronto dei tre guadagni** (`runs/live/compare_gains.py`, `compare_gains_20261202.json`, `v8_gains_*.png`):
          - 1.0: **oscillazione continua sull'asse polare**, circa 1 Hz, picco-picco mediano 6,3 mrad (come il ciclo limite polare visto in C-UASP);
          - 0.6: oscillazione polare residua di circa 2 mrad picco-picco; all'aggancio in azimut la sovraelongazione è del 50–84 %;
          - 0.3: polare quasi fermo (0,2–0,6 mrad), sovraelongazione circa 20 %, ma ritardo fino a 19 mrad con il drone in movimento;
          - ritardo puro di circa 0,3 s visibile a ogni aggancio;
          - nessun comando accodato durante le perdite; due perdite a metà inquadratura sono dovute alla verifica del detector (movimento veloce o score basso), con nuovo aggancio in circa 0,5 s.
          - Guadagni separati per asse: idea, non proposta né approvata.
        - **L'utente ha cambiato dei parametri nei driver del puntatore (KAS)** (quali: da chiedere). Prove dopo il cambio: `..._175807` a **0,6** (il `.json` lo conferma: il guadagno a 1.0 è entrato dopo), `..._180133` a 1,0, `..._180327` a 0,75.
        - **Confronto prima/dopo il cambio dei driver documentato in PLAN, sezione "V8 — Banco con motori accesi"** (2026-12-03; `runs/live/compare_gains_20261202_all.json`, `v8_gains_drivers_20261202_{steps,timelines}.png`, script `compare_gains.py` con la metrica `fast_residual` e `plot_gains.py`):
          - a 1,0 l'oscillazione è peggiorata: prima ciclo limite regolare sul solo asse polare (±3 mrad), dopo oscillazioni intermittenti su entrambi gli assi (p90 21–26 mrad picco-picco);
          - a 0,6 agganci migliori (sovraelongazione 28–32 % contro 48–84 %, assestamento 2,2 s contro 3,6–8,6 s), ma raffiche polari fino a ±20 mrad prima assenti;
          - 0,75: miglior quota entro 1,5 mrad (39 %), sovraelongazioni alte;
          - perdite tutte sicure (0 comandi accodati): a 0,6 verifiche fallite con drone veloce nell'immagine (probabile sfocatura), a 0,75 confidenza di SiamFC sotto 0,25 con il detector che vede ancora il drone; nuovo aggancio in 0,2–4,3 s;
          - cautela: volo a mano diverso in ogni prova; per un confronto pulito serve lo stesso schema di volo.
        - **V8 in pausa dal 2026-12-03: `CV_CUAS_ENABLE_MOTOR_COMMANDS = 0`.** Restano `V8 TEMPORARY` il guadagno **0,75** e il limite **1°**. Da decidere con l'utente: parametri KAS, guadagno e limite definitivi, proposta di sicurezza sugli encoder fuori limite.
      - **Prossimi passi possibili** (da far scegliere all'utente):
        - resto della fase 3: `reinit_iou`, verifica più frequente a confidenza intermedia, dimensione minima dei box legata alla distanza; nessuno è proposto né approvato;
        - fase 4, validazione finale di V4;
        - facoltativi: nuovo training del detector con i frame IDS, P5, B3/B4 registrati di nuovo a 6 dB;
        - poi V3, V4b, V7 e V8.
    - Il guadagno si cambia solo da `CV_IDS_GAIN_DB` in `settings.py`: `record_ids.py` non ha un'opzione per il guadagno.
    - **2026-11-30: `CV_IDS_GAIN_DB` portato temporaneamente a 0.0 per le registrazioni del giorno e riportato a 6.0 a fine sessione** (decisioni dell'utente; giornata luminosa, a 6 dB fino al 39 % dei pixel era a 255).
      - Registrazioni del giorno per il confronto con il simulatore: `recordings/20261130_*`.
      - Sono a 0 dB quelle da `sfondo_vuoto_3_0db` in poi. Quelle prima (`prova1_png`, `sfondo_vuoto`, `_1`, `_2`) sono a 6 dB, con perdite in scrittura (portatile a batteria).
  - Analisi del blocco B: `tools/replay_siamfc_source.py <rec>/frames --calibration calibration\calibration_legacy_20260921_x_test.yaml --fps 62.6 --out ..\runs\v4_blockB\<nome>.csv` (da `cuasp_siamfc/`). Gli script di controllo (accordo tracker–detector, dettaglio delle perdite, provini con i box, prova del guadagno simulato) erano nella cartella temporanea della sessione: vanno riscritti se servono.

**Prossimo passo: registrare frame IDS nell'ambiente reale e analizzarli (V4)** secondo `RECORDING_PROTOCOL.md`: blocco A scena vuota (priorità massima), B drone a 20–22 m, C con marker ArUco, D camera in movimento. Circa 35–40 minuti di riprese, 45–75 GB.

Quando l'utente ha le registrazioni (cartelle `recordings/<data_ora>_<nome>/`, gitignored):
1. analizzare con `tools/replay_siamfc_source.py` su `recordings/.../frames`: `--calibration` con la calibrazione vera, `--empty-scene` per il blocco A, `--gt` se esistono etichette (da pre-generare con detector e tracker e far correggere all'utente);
2. misurare il divario di dominio (dataset all'aperto contro uso al coperto) e i falsi positivi persistenti della scena, il limite noto della Fase 3;
3. tarare `CV_SIAMFC_ACQUIRE_MIN_SCORE`, le soglie di perdita e la confidenza; se servono, aggiungere i frame etichettati al dataset del detector (PLAN Fase 2, punto 4).

**Stato git (2026-12-03):** sul branch `siamfc-python` tutto committato fino a `e4e7539` "Flight comparison" (`reference/siammask_dl/` compresa). Il branch **`siamMask-python`** è stato creato da `e4e7539` per SiamMask; contiene modifiche **non committate** (P7: controllo sui simulati e passo 1). I commit li fa l'utente.

**Ultima modifica fatta (2026-11-11), opzione A scelta dall'utente:** in `MotorCommandDispatcher` lo stop su perdita viene inviato dal worker `_run()` invece che da un task separato, quindi arriva sempre dopo un `abs_rotate` già in volo. Un comando la cui lettura encoder era in corso al momento della perdita viene scartato. È documentato come cambiamento di comportamento rispetto a C-UASP in `cuasp_siamfc/PROVENANCE.md` e nel README ("Behaviour changes with respect to C-UASP"). In C-UASP la corsa resta, perché quel repository non si modifica. Test end-to-end 30/30, suite 251 passati + 1 fallimento noto.

**Poi, in ordine** (dettagli in `PLAN.md`, "Ordine di esecuzione"):
1. ✅/🟡 V5 fatto il 2026-11-16 (risultati in `runs/v5_2040x1536/`, README, PLAN). A 2040x1536 e 62,6 fps:
   - `read_candidate` ha mediana 6,3 ms e p99 17,6 ms contro un budget di 16 ms;
   - il 2,3 % dei frame sfora, mai due di fila, a circa 5 Hz: è la contesa con la verifica del detector;
   - effetto pratico nullo (comandi motore ≤ 50 Hz). Il rimedio (YOLO senza `predict`) non è applicato: è una proposta.

   Notato nella stessa prova: riprodurre i video DUT più velocemente peggiora il tracking su video15 (copertura 77 % a 50 fps contro 60 % a 62,6 fps, alla risoluzione nativa). È un artefatto: equivale a un drone più veloce rispetto alla logica a tempo del detector. Da verificare sulle registrazioni IDS vere. Per la taratura V4: `CV_SIAMFC_LOST_FRAMES` e `CV_SIAMFC_REF_FRAMES` sono in frame, quindi a 62,6 fps valgono 80 ms invece di 100.
2. V3 (OTB) → V4b (ricerca iperparametri, circa 28 ore su questo PC) → V4 → taratura delle soglie.
3. V7 confronterà gli angoli con il riferimento ArUco, usando la calibrazione scelta (l'override `_x_test`).
4. V7 (banco, motori spenti) → V8 (banco, motori accesi: **ricordare all'utente che i motori sono disabilitati di default** e vanno abilitati esplicitamente; verificare sul banco che dopo lo stop su perdita non arrivino altri comandi).

## Storico dello stato

Sul PC di training (dettagli in `PLAN.md`):
1. ✅ Setup: venv cu130 con Python 3.13, pesi, test, benchmark; latenza V5 di SiamFC nel README (2026-11-06).
2. ✅ Dataset ricostruiti con `datasets/MANIFEST.md` (2026-11-06; hash e conteggi verificati, zip conservati).
3. ✅ Training di YOLO11s, run `yolo11s_uav_gray_1280_e40` (2026-11-06 → 09, 40 epoche, circa 10 minuti l'una):
   - pesi in `runs/detector/yolo11s_uav_gray_1280_e40/weights/best.pt` (epoca 36, SHA256 `3a7c173244899df1ac5185916cbb8196bd0959b3d5626acc9f9cc3976d8040d5`); log in `runs/yolo11s_uav_gray_1280_e40.log`;
   - test complessivo: mAP50 0,949, mAP50-95 0,593, P 0,962, R 0,869;
   - punto debole su Anti-UAV300 sotto i 64 px, dovuto a scene notturne con luci urbane (confidenza mediana 0,11). Non prioritario, perché l'ambiente operativo è al coperto (PLAN, Fase 2, punto 2).
4. ✅ Fase 3 (2026-11-10):
   - `siamfc/detector.py`: 29 ms per frame da 2592x1944, filtri sulla dimensione dei box, conferma temporale;
   - `siamfc_source.py`: sorgente `ids_siamfc` con macchina a stati, verifica sul frame intero, perdita non recuperabile dal tracker se causata dal detector o dal bersaglio uscito dal frame;
   - routing in `camera.py` e `tools/replay_siamfc_source.py`.

   Riproduzione su DUT tracking: drone giusto nel 73–94 % dei frame con drone presente. Limite noto: un falso positivo persistente del detector è indistinguibile da un drone in volo stazionario.
5. ✅ Fase 4 (2026-11-10 / 11):
   - `settings.py`: `CV_TARGET_TRACKER = "siamfc"`, parametri `CV_SIAMFC_*`/`CV_DETECTOR_*`, motori a 0;
   - `cuasp.py`: configurazione, validazione, banner, debug; stop su perdita sequenziato dal worker del dispatcher (corsa ereditata da C-UASP corretta, documentata in `PROVENANCE.md`);
   - test: suite 251 passati + 1 fallimento noto; e2e `cuasp.main()` → server motori simulato 30/30.
