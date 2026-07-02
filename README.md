# Soccer Player Tracker / Soccer Vision Analyzer

固定カメラ1台のサッカー映像から、対象選手の追跡、選手分析、試合分析を行う研究・開発用MVPです。

このREADMEは、GUIを別担当者が開発する前提で、プロジェクト構造、CLI、入出力、開発時に必要な情報をまとめたハンドオフ資料です。

## 現在の位置づけ

- OS: Windows 11 想定
- Python: 3.10以上、3.11推奨
- 入力動画: mp4 / mov などOpenCVで読める動画
- カメラ: 固定カメラ1台
- 処理: オフライン解析
- GUI: PySide6の既存MVPあり。ただし今後のGUIはCLIを呼び出す形で作り直してよい
- SAM: 診断・マスク特徴抽出用途のみ。tracking decisionには使わない
- 精度: 研究・実運用検証用MVP。公式トラッキング精度は目標にしない

## セットアップ

PowerShellまたはCMDで実行します。

```powershell
cd G:\soccervisanalyzer\soccer_player_tracker
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CUDAを使う場合、CPU版PyTorchではGPU推論できません。確認してください。

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

`torch-...+cpu` が出る場合はCPU版です。CUDA版PyTorchを入れ直します。

```powershell
python -m pip uninstall -y torch torchvision torchaudio
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

環境により `cu126` が必要な場合があります。

Windows CMDで日本語ログやMarkdownを見る場合は、必要に応じてUTF-8へ切り替えてください。

```cmd
chcp 65001
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
```

PowerShellでは以下でも構いません。

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
```

## 重要な運用ルール

- 本体処理はCLIを正とする
- GUIはCLIをsubprocessで呼ぶだけでもよい
- `project.json` を中心に1試合を管理する
- 重い8K素材は必ず短区間runで検証してから全尺解析する
- `tracks_raw.csv` は生データとして残す
- 手動補正は `tracks_corrected.csv` に保存する
- 補間結果は `tracks_interpolated.csv` に保存する
- `analyze_track.py --project` は `tracks_corrected.csv` → `tracks_interpolated.csv` → `tracks_raw.csv` の順で読む
- `all_tracks.csv` は全選手候補の研究用データとして使う
- SAMは追跡判断に入れない。現時点では診断用

## ディレクトリ構造

```text
soccer_player_tracker/
  README.md
  requirements.txt
  requirements-sam.txt
  app.py

  create_project.py
  run_tracker.py
  calibrate_pitch.py
  analyze_track.py
  validate_analysis.py
  interpolate_lost.py
  compare_tracks.py
  generate_clips.py
  generate_analysis_report.py

  video_probe.py
  run_8k_test_pipeline.py
  compare_8k_runs.py

  detect_ball.py
  annotate_ball.py
  analyze_match.py
  validate_match_analysis.py
  debug_possession.py
  tune_possession_threshold.py

  standardize_all_tracks.py
  evaluate_tracking.py
  evaluate_match_analysis.py
  import_match_dataset.py
  import_soccernet.py
  align_events.py

  config/
    pitch_config.json
    presets_8k.json

  data/
    input/
    output/

  docs/

  projects/
    <project_name>/
      project.json
      source/
      cache/
      outputs/
      debug/
      runs/
        <run_name>/
          run_config.json
          cache/
          outputs/
          debug/

  src/
    video_io.py
    player_detector.py
    player_tracker.py
    pitch_calibration.py
    visualization.py
    utils.py

    analytics/
      activity.py
      movement.py
      pitch_zones.py
      position_estimation.py
      sprint_detection.py

    core/
      analysis.py
      calibration.py
      detection.py
      mask_analytics.py
      player_identity.py
      role_classifier.py
      sam_mask.py
      team_classifier.py
      tracking.py
      video.py
      visualization.py

    match_analysis/
      ball_detection.py
      common.py
      offside_line.py
      pass_detection.py
      player_tracks.py
      possession.py
      possession_debug.py
      pressing.py
      team_shape.py
      visualization.py

    datasets/
      soccernet_adapter.py

    project/
      project_io.py
      cache.py
      schema.py

    gui/
      main_window.py
      theme.py
      video_preview.py
      widgets.py
      worker.py
```

## project方式

1試合ごとに `projects/<name>/project.json` を持ちます。

作成例:

```powershell
python create_project.py --name match_001 --video "G:/a1/C1385.MP4" --video-alias C1385
```

コピーして管理したい場合:

```powershell
python create_project.py --name match_001 --video "G:/a1/C1385.MP4" --copy-video
```

`project.json` の主な項目:

- `project_name`
- `video_path`
- `original_video_path`
- `video_alias`
- `video_resolution`
- `fps`
- `frame_width`
- `frame_height`
- `total_frames`
- `duration_sec`
- `is_high_resolution_video`
- `model`
- `device`
- `tracker`
- `pitch`
- `target_player`
- `cache_paths`
- `output_paths`
- `runs`

## run方式

設定比較のため、実行ごとに `--run-name` を変えます。

```powershell
python run_tracker.py --project projects/match_001 --run-name quick_test_300 --preset quick_test_300 --device cuda --start-frame 5760
```

保存先:

```text
projects/match_001/runs/quick_test_300/
  run_config.json
  cache/
    tracks_raw.csv
    all_tracks.csv
    lost_frames.csv
    track_log.json
    target_profile.json
  outputs/
    result.mp4
    trajectory.png
  debug/
    frames/
```

## 8K検証ワークフロー

8K動画は重いため、いきなり全尺解析しないでください。

### 1. 動画診断

```powershell
python video_probe.py --project projects/match_001
```

出力:

- `outputs/video_probe_report.json`

確認項目:

- resolution
- fps
- frame_count
- duration_sec
- codec
- estimated_file_size_gb
- recommended_presets
- 4K/8K warning

### 2. ピッチキャリブレーション

```powershell
python calibrate_pitch.py --project projects/match_001 --frame 5760
```

出力:

- `cache/pitch_config.json`
- `outputs/pitch_calibration_overlay.png`
- `outputs/pitch_warp_preview.png`

距離・速度・ヒートマップを見る前に、必ず `pitch_warp_preview.png` を確認します。

### 3. quick test

```powershell
python run_tracker.py --project projects/match_001 --run-name quick_test_300 --preset quick_test_300 --device cuda --start-frame 5760
python analyze_track.py --project projects/match_001 --run-name quick_test_300
python validate_analysis.py --project projects/match_001 --run-name quick_test_300
```

### 4. quality test

```powershell
python run_tracker.py --project projects/match_001 --run-name quality_test_600 --preset quality_test_600 --device cuda --start-frame 5760
python analyze_track.py --project projects/match_001 --run-name quality_test_600
python validate_analysis.py --project projects/match_001 --run-name quality_test_600
```

### 5. high quality test

```powershell
python run_tracker.py --project projects/match_001 --run-name high_quality_1200 --preset high_quality_1200 --device cuda --start-frame 5760
python analyze_track.py --project projects/match_001 --run-name high_quality_1200
python validate_analysis.py --project projects/match_001 --run-name high_quality_1200
```

### 6. run比較

```powershell
python compare_8k_runs.py --project projects/match_001
```

出力:

- `outputs/8k_run_comparison.csv`
- `outputs/8k_run_comparison.png`
- `outputs/8k_run_comparison_report.json`

### 7. full run

短区間で設定が決まってから実行します。

```powershell
python run_tracker.py --project projects/match_001 --run-name full_run_safe --preset full_run_safe --device cuda --start-frame 5760
```

## 8Kプリセット

`config/presets_8k.json` に定義されています。

| preset | 用途 | 主な設定 |
|---|---|---|
| `quick_test_300` | 最初の短区間確認 | 300 frames, imgsz 1280, conf 0.15 |
| `quality_test_600` | 実用寄り短区間 | 600 frames, imgsz 1920, conf 0.12 |
| `high_quality_1200` | 高品質検証 | 1200 frames, imgsz 2560, conf 0.10 |
| `full_run_safe` | 全尺候補 | imgsz 1920, debug保存OFF |

CLIで明示した値はpresetより優先されます。

```powershell
python run_tracker.py --project projects/match_001 --run-name custom_test --preset quality_test_600 --imgsz 2560 --device cuda
```

## Player Tracking CLI

基本:

```powershell
python run_tracker.py --project projects/match_001 --run-name botsort_test --tracker botsort.yaml --model yolov8s.pt --imgsz 1920 --conf 0.05 --device cuda --start-frame 5760 --max-frames 300 --save-debug-frames --initial-roi-match-mode auto
```

主なオプション:

- `--project`: project指定
- `--run-name`: run保存先
- `--preset`: 8K preset指定
- `--start-frame`: ROI選択開始フレーム
- `--model`: `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt` など
- `--device`: `cpu`, `cuda`, `0`
- `--tracker`: `bytetrack.yaml`, `botsort.yaml`
- `--imgsz`: 推論画像サイズ
- `--conf`: 検出confidence
- `--iou`: NMS IoU
- `--strict-target-lock`: 別人へ飛ぶよりlostを優先
- `--min-target-score`: 対象採用スコア
- `--initial-roi-match-mode`: `iou`, `center`, `nearest`, `auto`
- `--initial-roi-max-distance-px`: 初期ROIと検出bboxの距離許容
- `--target-profile`: 既存ROI/profileを再利用
- `--use-sam-mask`: SAM診断用。追跡判断には使わない
- `--sam-score-mode off`: デフォルト。SAMは記録のみ

8K ROI debug出力:

- `outputs/initial_detection_debug.png`
- `outputs/initial_detection_debug.json`

## Player Analysis CLI

```powershell
python interpolate_lost.py --project projects/match_001 --run-name quick_test_300
python analyze_track.py --project projects/match_001 --run-name quick_test_300
python validate_analysis.py --project projects/match_001 --run-name quick_test_300
python compare_tracks.py --project projects/match_001 --run-name quick_test_300
python generate_clips.py --project projects/match_001 --run-name quick_test_300 --pre-sec 3 --post-sec 3
python generate_analysis_report.py --project projects/match_001 --run-name quick_test_300
```

主な出力:

- `outputs/track_analyzed.csv`
- `outputs/summary.json`
- `outputs/analysis_report.json`
- `outputs/analysis_report.md`
- `outputs/validation_report.json`
- `outputs/validation_report.md`
- `outputs/pitch_trajectory.png`
- `outputs/heatmap.png`
- `outputs/heatmap_occupancy.png`
- `outputs/heatmap_movement.png`
- `outputs/speed_graph.png`
- `outputs/direction_map.png`
- `outputs/acceleration_graph.png`
- `outputs/activity_timeline.png`
- `outputs/movement_network.png`
- `outputs/zone_transition.png`
- `outputs/clips/clips_manifest.json`
- `outputs/clips/*.mp4`

## Match Analysis CLI

ボール検出、保持推定、パス候補、チーム形状、プレッシング、簡易オフサイドラインを研究用に出力します。

```powershell
python detect_ball.py --project projects/match_001 --run-name quick_test_300
python annotate_ball.py --project projects/match_001 --run-name quick_test_300
python analyze_match.py --project projects/match_001 --run-name quick_test_300 --max-possession-distance-m 12
python validate_match_analysis.py --project projects/match_001 --run-name quick_test_300
python debug_possession.py --project projects/match_001 --run-name quick_test_300 --threshold-m 12
python tune_possession_threshold.py --project projects/match_001 --run-name quick_test_300
```

主な出力:

- `outputs/ball_tracks.csv`
- `outputs/ball_annotations.csv`
- `outputs/ball_interpolation_report.json`
- `outputs/ball_trajectory.png`
- `outputs/possession_timeline.csv`
- `outputs/possession_report.json`
- `outputs/possession_graph.png`
- `outputs/pass_events.csv`
- `outputs/pass_network.json`
- `outputs/pass_network.png`
- `outputs/team_shape_timeline.csv`
- `outputs/team_shape_report.json`
- `outputs/formation_map.png`
- `outputs/pressing_timeline.csv`
- `outputs/pressing_report.json`
- `outputs/pressing_graph.png`
- `outputs/offside_line_timeline.csv`
- `outputs/offside_line_preview.png`
- `outputs/match_analysis_report.json`
- `outputs/match_analysis_report.md`
- `outputs/match_validation_report.json`
- `outputs/match_validation_report.md`

## Multi Player Tracking / Dataset Layer

`all_tracks.csv` を研究用の全選手トラック形式へ変換します。

```powershell
python standardize_all_tracks.py --project projects/match_001 --run-name quick_test_300
python evaluate_tracking.py --project projects/match_001 --run-name quick_test_300
python evaluate_match_analysis.py --project projects/match_001 --run-name quick_test_300
```

出力:

- `outputs/players_tracks_standardized.csv`
- `outputs/players_tracks_report.json`
- `outputs/player_track_quality.csv`
- `outputs/player_track_quality_report.json`
- `outputs/player_track_quality.png`
- `outputs/all_players_trajectory.png`
- `outputs/team_trajectories.png`
- `outputs/player_presence_timeline.png`
- `outputs/tracking_evaluation_report.json`
- `outputs/tracking_evaluation.md`
- `outputs/match_analysis_evaluation_report.json`
- `outputs/match_analysis_evaluation.md`

## Dataset Import

汎用動画:

```powershell
python import_match_dataset.py --name imported_match --video "D:/footage/match.mp4"
```

SoccerNet風データ:

```powershell
python import_soccernet.py --dataset-root D:/datasets/SoccerNet --game-id sample_game --output-project projects/soccernet_sample
python align_events.py --project projects/soccernet_sample --run-name quick_test_300
```

出力:

- `cache/soccernet_metadata.json`
- `cache/soccernet_events.csv`
- `outputs/event_alignment.csv`
- `outputs/event_alignment_report.json`

## GUI担当者向け情報

GUIは本体ロジックへ直接依存しすぎず、CLIを呼ぶ構成で作るのが安全です。

推奨:

- Python実行ファイルはプロジェクトルートの `.venv\Scripts\python.exe` を優先
- subprocessは `encoding="utf-8"`, `errors="replace"` を指定
- envに `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8` を入れる
- projectは `project.json` を読む
- run一覧は `projects/<name>/runs/*` を読む
- 結果表示は `outputs/*.json`, `outputs/*.png`, `outputs/clips/clips_manifest.json` を読む
- CLI実行ログはstdout/stderrをそのままGUIログへ流す
- 8K素材では必ずpreset選択UIを置く
- SAMは診断用として表示するだけで、追跡判断ON/OFFの主機能にしない

GUIが呼ぶべき代表コマンド:

```powershell
python video_probe.py --project projects/match_001
python run_tracker.py --project projects/match_001 --run-name quick_test_300 --preset quick_test_300 --device cuda --start-frame 5760
python analyze_track.py --project projects/match_001 --run-name quick_test_300
python validate_analysis.py --project projects/match_001 --run-name quick_test_300
python analyze_match.py --project projects/match_001 --run-name quick_test_300
python compare_8k_runs.py --project projects/match_001
```

GUIで最低限表示したい項目:

- Project: video, resolution, fps, duration, current run, high-resolution warning
- Tracking: preset, model, device, start-frame, run-name, result.mp4 status, tracking_success_rate, lost_frame_count
- Calibration: pitch_config status, calibration_quality, overlay/warp preview
- Player Analysis: summary, validation, trajectory, heatmaps, speed graph, movement outputs
- Match Analysis: ball detection rate, possession unknown rate, pass count, team shape, pressing graph
- Runs: runごとの比較、outputs/cache/debugフォルダを開くボタン

## GUI起動

既存GUI MVP:

```powershell
python app.py
```

今後GUIを作り直す場合も、CLI互換を壊さなければ本体処理はそのまま使えます。

## SAM optional setup

SAMは任意依存です。通常運用では不要です。

```powershell
python -m pip install -r requirements-sam.txt
```

注意:

- SAM checkpointはリポジトリにコミットしない
- `checkpoints/` に各自で配置する
- SAM3は未統合。ライセンス・環境要件を確認してから別ブランチで検証する
- 現在SAMはmask診断・特徴抽出・可視化用途。tracking decisionには使わない

## 既知の限界

- 汎用YOLOのsports ballは遠景サッカー映像で検出率が低い
- ボール解析は手動疎アノテーション + 補間が現実的
- 固定カメラ1台のため、重なり・遮蔽・遠景ではID switchが起きる
- ホモグラフィ誤差が距離・速度・possession判定に影響する
- 8Kは処理負荷が高く、GPUメモリとストレージを大きく使う
- 緑ユニフォームは芝と混ざりやすく、色特徴だけでは不安定
- Match Analysisは研究用MVPであり、公式判定には使えない

## 開発時の確認コマンド

```powershell
python -m py_compile run_tracker.py create_project.py calibrate_pitch.py analyze_track.py validate_analysis.py video_probe.py run_8k_test_pipeline.py compare_8k_runs.py
python run_tracker.py --help
python create_project.py --help
python video_probe.py --help
python compare_8k_runs.py --help
```

GUI関連:

```powershell
python -m py_compile app.py src/gui/main_window.py src/gui/widgets.py src/gui/video_preview.py src/gui/worker.py src/gui/theme.py
python app.py
```

## Git運用メモ

現在の統合対象ブランチ:

- `feature/match-analysis-ai`

mainへまとめる場合:

```powershell
git checkout main
git merge feature/match-analysis-ai
```

未コミット変更がある場合は、先にcommitしてください。

```powershell
git status
git add README.md create_project.py run_tracker.py src config *.py
git commit -m "Consolidate analysis platform and 8K workflow"
git checkout main
git merge feature/match-analysis-ai
```

## Backend API for C# Frontend

今後のフロントエンドは別リポジトリのC#アプリを主対象にします。このPythonリポジトリは解析バックエンドとして使います。

既存CLIはそのまま残し、HTTP APIは内部で既存CLIをsubprocess実行します。長時間処理は `job_id` で管理し、C#側から `/run/status` をポーリングします。

### Backend setup

```powershell
.\.venv\Scripts\activate
python -m pip install -r requirements-backend.txt
```

### Backend start

```powershell
python backend_api.py --host 127.0.0.1 --port 8765
```

OpenAPI docs:

- `http://127.0.0.1:8765/docs`
- `http://127.0.0.1:8765/openapi.json`

### Response format

すべてのAPIは基本的に以下の形を返します。

```json
{
  "success": true,
  "message": "...",
  "data": {},
  "error": null,
  "job_id": "..."
}
```

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | backend起動確認 |
| GET | `/projects` | projects一覧 |
| POST | `/projects/create` | project作成job開始 |
| POST | `/project/open` | project.json読み込み |
| POST | `/run/tracking` | tracking job開始 |
| POST | `/run/analyze` | player analysis job開始 |
| POST | `/run/validate` | validation job開始 |
| POST | `/run/match-analysis` | match analysis job開始 |
| GET | `/run/status` | job状態取得 |
| GET/POST | `/outputs/list` | outputs配下のファイル一覧 |

| GET | `/runs/{run_name}/frames/{frame_index}/detections?project=...` | フレームごとの検出結果JSON |
| GET | `/runs/{run_name}/frames/{frame_index}/summary?project=...` | フレーム概要、人数、ball/possession概要 |
| GET | `/runs/{run_name}/frames/{frame_index}/overlay?project=...` | bbox/identity描画済みフレーム画像 |
| GET | `/runs/{run_name}/identities?project=...` | identity / tracklet割当一覧 |
| POST | `/runs/{run_name}/identities/create` | 選手identity作成 |
| POST | `/runs/{run_name}/tracklets/assign` | trackletをidentityへ割当 |
| POST | `/runs/{run_name}/tracklets/unassign` | tracklet割当解除 |
| POST | `/runs/{run_name}/tracklets/merge` | 複数trackletを同一identityへmerge記録 |
| POST | `/runs/{run_name}/tracklets/split` | tracklet split履歴を記録 |
| GET/POST | `/runs/{run_name}/selected-players` | single/multi/team/all解析対象の保存 |
| POST | `/run/standardize-tracks` | all_tracks標準化job開始 |
| POST | `/run/reid-extract` | ReID embedding抽出job開始 |
| GET | `/runs/{run_name}/reid/merge-candidates?project=...` | ReID同一人物候補一覧 |
| POST | `/run/validate-match-analysis` | match analysis検証job開始 |
| POST | `/run/validate-identity` | identity割当検証job開始 |

### Frame / identity data for C#

C#フロントはrun完了後、以下の流れで途中結果や後処理結果を表示できます。

1. `/runs/{run}/frames/{frame}/detections?project=...` でフレーム単位のJSONを取得
2. `/runs/{run}/frames/{frame}/overlay?project=...&return_path=true` で描画済み画像パスを取得
3. `/runs/{run}/identities?project=...` で選手タグとtracklet割当を取得
4. `/runs/{run}/tracklets/assign` で `track_id` を選手名・背番号へ紐付け
5. `/run/reid-extract` 実行後、`/runs/{run}/reid/merge-candidates?project=...` で同一人物候補を表示

`detections` の主なフィールド:

```json
{
  "track_id": 12,
  "tracklet_id": 12,
  "bbox": {"x1": 100, "y1": 200, "x2": 160, "y2": 320},
  "team_label": "team_a",
  "role_label": "player",
  "target_score": 0.73,
  "confidence": 0.81,
  "identity_id": "id_xxxxx",
  "player_name": "田中",
  "jersey_number": "10"
}
```

`identities.json` は `projects/<name>/runs/<run-name>/cache/identities.json` に保存されます。

```json
{
  "identities": [
    {"identity_id":"id_xxxxx","player_name":"田中","jersey_number":"10","team_label":"team_a"}
  ],
  "tracklet_assignments": [
    {"track_id":12,"frame_start":0,"frame_end":300,"identity_id":"id_xxxxx","source":"manual"}
  ],
  "merge_history": [],
  "split_history": []
}
```

`selected_players.json` は将来の単独/複数/チーム解析選択用です。既存の `analyze_track.py` 挙動はまだ変更せず、C#側が選択状態を保存できる土台として扱います。

ReIDはoptionalです。既存tracking decisionには使いません。利用する場合だけ以下を入れてください。

```powershell
python -m pip install -r requirements-reid.txt
```

ReID出力:

- `cache/reid_embeddings.npz`
- `cache/reid_tracklet_features.csv`
- `outputs/reid_similarity_report.json`
- `outputs/reid_similarity_matrix.png`
- `outputs/tracklet_contact_sheet.png`

SAMは引き続き診断/ crop品質改善用途です。`extract_reid_embeddings.py --use-sam-crop` は将来拡張用で、tracking decisionには接続しません。

### curl examples

Health:

```powershell
curl http://127.0.0.1:8765/health
```

List projects:

```powershell
curl http://127.0.0.1:8765/projects
```

Create project:

```powershell
curl -X POST http://127.0.0.1:8765/projects/create `
  -H "Content-Type: application/json" `
  -d '{"name":"match_8k_001","video":"G:/a1/C1385.MP4","video_alias":"C1385"}'
```

Open project:

```powershell
curl -X POST http://127.0.0.1:8765/project/open `
  -H "Content-Type: application/json" `
  -d '{"project":"projects/match_8k_001"}'
```

Run tracking with existing target_profile:

```powershell
curl -X POST http://127.0.0.1:8765/run/tracking `
  -H "Content-Type: application/json" `
  -d '{"project":"projects/match_8k_001","run_name":"quick_test_300","preset":"quick_test_300","device":"cuda","start_frame":5760,"target_profile":"projects/match_8k_001/runs/baseline/cache/target_profile.json"}'
```

Check job:

```powershell
curl "http://127.0.0.1:8765/run/status?job_id=YOUR_JOB_ID&include_logs=true"
```

Analyze:

```powershell
curl -X POST http://127.0.0.1:8765/run/analyze `
  -H "Content-Type: application/json" `
  -d '{"project":"projects/match_8k_001","run_name":"quick_test_300"}'
```

Validate:

```powershell
curl -X POST http://127.0.0.1:8765/run/validate `
  -H "Content-Type: application/json" `
  -d '{"project":"projects/match_8k_001","run_name":"quick_test_300"}'
```

Match analysis:

```powershell
curl -X POST http://127.0.0.1:8765/run/match-analysis `
  -H "Content-Type: application/json" `
  -d '{"project":"projects/match_8k_001","run_name":"quick_test_300","max_possession_distance_m":12}'
```

List outputs:

```powershell
curl "http://127.0.0.1:8765/outputs/list?project=projects/match_8k_001&run_name=quick_test_300"
```

### C# HttpClient example

```csharp
using System.Net.Http.Json;

var client = new HttpClient
{
    BaseAddress = new Uri("http://127.0.0.1:8765")
};

var health = await client.GetFromJsonAsync<ApiResponse<object>>("/health");

var trackingPayload = new
{
    project = "projects/match_8k_001",
    run_name = "quick_test_300",
    preset = "quick_test_300",
    device = "cuda",
    start_frame = 5760,
    target_profile = "projects/match_8k_001/runs/baseline/cache/target_profile.json"
};

var startResponse = await client.PostAsJsonAsync("/run/tracking", trackingPayload);
var start = await startResponse.Content.ReadFromJsonAsync<ApiResponse<object>>();
var jobId = start?.job_id;

while (!string.IsNullOrWhiteSpace(jobId))
{
    await Task.Delay(1000);
    var status = await client.GetFromJsonAsync<ApiResponse<JobStatus>>($"/run/status?job_id={jobId}");
    if (status?.data?.status is "completed" or "failed")
    {
        break;
    }
}

public sealed class ApiResponse<T>
{
    public bool success { get; set; }
    public string? message { get; set; }
    public T? data { get; set; }
    public string? error { get; set; }
    public string? job_id { get; set; }
}

public sealed class JobStatus
{
    public string? job_id { get; set; }
    public string? status { get; set; }
    public int? return_code { get; set; }
    public string? stdout_path { get; set; }
    public string? stderr_path { get; set; }
    public string? error { get; set; }
}
```

### ROI / target player selection from C#

HTTP経由で `/run/tracking` を呼ぶ場合、OpenCVの `selectROI` ウィンドウを出すとC#側のUXと衝突しやすくなります。

推奨フロー:

1. C#側で動画フレームを表示する
2. ユーザーが対象選手bboxをドラッグする
3. C#側またはPython側で `target_profile.json` を作る
4. `/run/tracking` に `target_profile` を渡す
5. Python側はROI選択をスキップして追跡する

どうしても従来のOpenCV ROI選択を使う場合だけ、`allow_interactive_roi=true` を渡します。

### Job logs

job情報とstdout/stderrは以下に保存されます。

```text
logs/backend_jobs/<job_id>.json
logs/backend_jobs/<job_id>.stdout.log
logs/backend_jobs/<job_id>.stderr.log
```


