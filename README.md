# Soccer Player Tracker MVP

Windows 11上で、固定カメラ1台のサッカー試合映像から、ユーザーが最初に選択した1人の選手を半自動で追跡・分析する研究開発用MVPです。

完全自動トラッキングではなく、最初に対象選手を矩形選択し、その後をYOLO + ByteTrackで追跡します。トラッキングが外れたフレームは `track.csv` に `lost_flag=true` として残すため、後からCSVを手動修正して `analyze_track.py` で再分析できます。

## 前提環境

- Windows 11
- Python 3.11以上
- mp4動画
- Sony FX3などの固定カメラ1台
- GPS、IMU、マーカー、ウェアラブルセンサーなし

## セットアップ

PowerShellでこのフォルダに移動して実行します。

```powershell
cd C:\Temp\soccervisanalyzer\soccer_player_tracker
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

GPUを使いたい場合は、環境に合うPyTorchを先に入れてから `requirements.txt` を入れるのがおすすめです。CUDAの組み合わせは変わるため、[PyTorch公式のStart Locally](https://pytorch.org/get-started/locally/) で Windows / Pip / Python / CUDA を選んだコマンドを使ってください。GPUが使えない環境ではCPUで動作します。

GPU確認:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## SAM人物マスク検証 optional

SAM1/SAM2は本体必須機能ではなく、人物マスク検証用のoptional機能として扱います。通常のトラッキング、分析、GUI、run管理は `requirements.txt` だけで動く前提です。

SAM検証を行う場合だけ、別ブランチ・別環境で以下を追加してください。

```powershell
cd C:\Temp\soccervisanalyzer\soccer_player_tracker
.\.venv\Scripts\activate
pip install -r requirements-sam.txt
```

PyTorch/CUDAは環境差が大きいため、先に[PyTorch公式](https://pytorch.org/get-started/locally/)でWindows / Pip / Python / CUDAに合うものを入れてから `requirements-sam.txt` を入れてください。

SAM checkpointはリポジトリにコミットしません。Meta公式のSAM1 checkpointを各自でダウンロードし、`checkpoints/` などローカルの除外済みフォルダに置いてください。

実験例:

```powershell
python experiment_sam_mask.py --project projects/test-001 --run-name botsort_strict --frame 100 --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth
```

`--run-name` は省略できます。run指定時は `projects/<name>/runs/<run-name>/cache/all_tracks.csv` を使い、結果も同じrun配下に保存します。run未指定時はproject直下の `cache/all_tracks.csv` を使います。

出力:

- `outputs/sam_mask_preview.png`
- `cache/sam_mask_features.csv`
- `cache/sam_mask_report.json`

Phase 2のrun_tracker統合実験:

```powershell
python run_tracker.py --project projects/test-001 --run-name sam_mask_test --tracker botsort.yaml --imgsz 1280 --strict-target-lock --use-sam-mask --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth --sam-model-type vit_b --max-frames 300
```

`--use-sam-mask` を付けたときだけSAM optional依存を読み込み、YOLO/BoT-SORTのbboxをSAM1のbox promptへ渡して人物mask特徴を作ります。生成したmaskは `cache/sam_masks/` にnpzとして保存し、再実行時は可能な範囲で再利用します。

SAMあり/なしを正確に比較する場合は、baseline runの `target_profile.json` を再利用してください。既存 `target_profile.json` を `--target-profile` に指定すると、手動ROI選択をスキップし、`initial_frame` と `initial_bbox` から同じ初期trackを選びます。

```powershell
python run_tracker.py --project projects/test-001 --run-name sam_mask_diagnostic_same_roi --tracker botsort.yaml --imgsz 1280 --strict-target-lock --target-profile projects/test-001/runs/botsort_strict/cache/target_profile.json --use-sam-mask --sam-score-mode off --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth --sam-model-type vit_b --max-frames 300
```

追加オプション:

- `--sam-checkpoint`: SAM1 checkpoint
- `--sam-model-type`: `vit_b`, `vit_l`, `vit_h`
- `--sam-cache-dir`: mask cache保存先
- `--sam-frame-step`: SAM実行フレーム間隔
- `--sam-only-low-confidence`: 低confidence候補だけSAM実行
- `--sam-min-mask-quality`: 有効mask扱いする最低quality
- `--sam-weight`: target_scoreへSAM補助を反映する重み。デフォルトは `0.0`
- `--sam-min-person-ratio`: SAM特徴を使う最低mask_person_ratio。デフォルトは `0.45`
- `--sam-score-mode`: `off`, `weak`, `normal`。デフォルトは必ず `off`

SAMありrunでは `tracks_raw.csv`, `tracks_sam_assisted.csv`, `all_tracks.csv` に `mask_available`, `mask_person_ratio`, `mask_quality_score`, `masked_color_similarity`, `masked_team_label`, `masked_role_label`, `masked_role_score`, `sam_model_type`, `sam_used` を追加します。`--use-sam-mask` を付けない通常runは従来通り動作します。

現時点では、SAMは追跡判断には使わず、mask特徴分析用として扱います。デフォルトの `--sam-score-mode off` では、SAM mask生成、masked_color_similarity記録、team/role分類の参考値出力、debug overlay、comparison/reportだけを行い、target_score本体と候補選択はSAMなしロジックと同じになるようにします。改善が見える場合だけ `weak` を試し、`normal` は比較用の実験モードとして扱ってください。

SAMありrunでlostが増える場合は `--sam-score-mode off` に戻してください。実験的にscoreへ入れる場合も、まず `--sam-weight 0.05` のように低くし、`--sam-min-person-ratio 0.45` のように上げてください。

SAMあり/なしの定量比較:

```powershell
python compare_sam_results.py --project projects/test-001 --run-name botsort_strict
```

比較には、通常トラッキングCSVとSAM補助ありトラッキングCSVが必要です。通常側は、run指定時はproject直下の `tracks_corrected.csv`、`tracks_interpolated.csv`、`tracks_raw.csv` を優先して探し、見つからなければrun配下を使います。SAM補助あり側は、run配下またはproject直下の `cache/tracks_sam_assisted.csv`、`cache/tracks_sam_interpolated.csv`、`cache/tracks_sam.csv` を探します。別名で保存している場合は `--baseline-csv` や `--sam-track-csv` で指定してください。

```powershell
python compare_sam_results.py --project projects/test-001 --run-name botsort_strict --sam-track-csv projects/test-001/runs/botsort_strict/cache/tracks_sam_assisted.csv
```

出力:

- `outputs/sam_comparison_report.json`
- `outputs/sam_comparison.png`

比較項目:

- `tracking_success_rate`
- `lost_frame_count`
- `lost_ratio`
- `interpolated_frame_count`
- `average_target_score`
- `average_color_similarity`
- `average_masked_color_similarity`
- `average_mask_quality_score`
- `average_mask_person_ratio`
- `processing_time_sec`
- `fps_processed`
- `sam_used_frame_count`
- `sam_used_detection_count`

グラフでは、target_score推移、lost発生箇所、補間箇所、SAM使用箇所を確認できます。SAM補助ありCSVがまだ無い場合は、何が足りないかを日本語で表示して終了します。`compare_sam_results.py` はSAMモデルをimportしないため、SAM未インストール環境でも実行できます。

SAMありrunで `tracking_success_rate` が低下したり `lost_frame_count` が増えた場合、`sam_comparison_report.json` の `summary.warnings` に警告を出します。

SAM mask品質・チーム分類・レフリー分類の分析レポート:

```powershell
python generate_analysis_report.py --project projects/test-001 --run-name sam_mask_diagnostic_same_roi
```

このレポートは追跡判断を変更しません。`tracks_corrected.csv`、`tracks_interpolated.csv`、`tracks_sam_assisted.csv`、`tracks_raw.csv`、`all_tracks.csv` の順に既存CSVを読み、SAMのmask品質、チーム分類、レフリー分類を後処理で評価します。

出力:

- `cache/mask_analytics.csv`: `mask_area`, `mask_person_ratio`, `mask_bbox_iou`, `mask_quality_score`, `mask_compactness`, `mask_fragment_count`, `team_confidence`, `masked_team_confidence` を含む分析用CSV
- `outputs/team_classification_report.json`: `team_a`, `team_b`, `unknown` 件数と平均confidence
- `outputs/role_classification_report.json`: `player`, `referee`, `unknown` 件数とconfidence統計
- `outputs/analysis_report.json`
- `outputs/analysis_report.md`

現フェーズの方針は、SAMでtracking_success_rateを直接上げに行くのではなく、人物マスクで芝背景を除外した特徴抽出、チーム分類、レフリー分類の信頼度を観察することです。`sam-score-mode off` を基準にし、SAMはmask生成、masked_color_similarity記録、debug overlay、分類評価、レポート生成に限定してください。

SAM1/SAM2はまず検証用途です。SAM3はライセンスと環境要件が重いため、本体統合せず、別ブランチ/別環境で後日検証します。詳細は `docs/sam_experiment_notes.md` と `docs/sam_research_report.md` を参照してください。

## GUIアプリの起動

PySide6を使ったWindows向けGUI MVPを追加しています。現時点では既存CLIを内部でsubprocess実行する操作盤です。プロジェクト作成、トラッキング、キャリブレーション、分析、結果確認を1つの画面から実行できます。

```powershell
cd C:\Temp\soccervisanalyzer\soccer_player_tracker
.\.venv\Scripts\activate
python app.py
```

GUIからCLIを実行する場合、プロジェクトルートの `.venv\Scripts\python.exe` を最優先で使用します。`.venv` がない場合は、`app.py` を起動したPythonを使います。GUI下部のログコンソールには `使用Python: ...` が表示されるため、グローバルPythonを誤って使っていないか確認できます。

GUIの主な構成:

- 左側: `Project`, `Environment`, `Tracking`, `Calibration`, `Analysis`, `Results`
- 右側: 選択中ステップの操作画面
- 下部: 実行コマンド、stdout、stderr、エラーを表示するログコンソール

GUI MVPでできること:

- 新規プロジェクト作成と既存 `project.json` の読み込み
- プロジェクト動画の静止フレームプレビュー
- スライダーで開始フレーム候補を確認し、`start-frame` と `calibration frame` に反映
- 環境診断画面でPython、torch、CUDA、GPU、主要ライブラリを確認
- tracker、imgsz、conf、iou、referee filter、team filter、strict target lock、debug frame保存の設定
- Tracking画面でrun nameを指定し、設定ごとの結果を `runs/` 配下へ保存
- Analysis画面とResults画面でrunを選択して、補間・分析・比較・クリップ生成・結果確認
- Analysis画面で分析レポートを生成し、Results画面でTeam分類、Referee分類、SAM利用率、平均mask quality、平均person ratioをカード表示
- Results画面で推定ポジション、総移動距離、スプリント回数、平均速度、最高速度、滞在ヒートマップ、Movement Heatmapを確認
- `run_tracker.py --project ...` の実行
- `calibrate_pitch.py --project ...` の実行
- Lost補間の実行
- 補間前後の比較レポート生成
- `analyze_track.py --project ...` の実行
- 最高速度、急加速、lost、補間、異常速度シーンのクリップ生成
- `summary.json` / `track_comparison_report.json` の主要値とoutputs内画像の確認

Tracking画面の動画プレビューでは、現在開いているプロジェクトの `video_path` を読み込み、スライダーで任意フレームへ移動できます。現在フレーム番号と時刻秒を確認しながら、「このフレームをstart-frameに設定」または「現在フレームをcalibration frameに設定」を押すと、それぞれTracking画面とCalibration画面の入力欄へ反映されます。動画が存在しない場合は「動画未選択/未検出」と表示されます。

Environment画面では、GUIが実際に使用するPythonで環境診断を実行します。以下を日本語UIで確認できます。

- 使用Python
- torch version
- CUDA available
- GPU name
- ultralytics version
- opencv version
- プロジェクトルート
- `.venv` 存在確認
- requirements主要ライブラリ確認

診断結果はコピーでき、`logs/environment_check.txt` にUTF-8で保存できます。エラーや未インストールのライブラリがあってもGUIは落ちず、診断結果とログに内容を表示します。

Results画面では、`project.json` / `summary.json` / `track_log.json` / `track_comparison_report.json` を読み込み、以下をカード形式で確認できます。

- `tracking_success_rate`
- `total_distance_m`
- `max_speed_km_h`
- `average_speed_km_h`
- `lost_frame_count`
- `total_processed_frames`
- raw/interpolatedのlost数、補間フレーム数、lost削減数

また、`pitch_calibration_overlay.png`, `pitch_warp_preview.png`, `track_comparison.png`, `pitch_trajectory.png`, `interpolated_trajectory.png`, `heatmap.png`, `speed_graph.png`, `trajectory.png` を画面内でプレビューできます。未生成の画像は「未生成」と表示されます。`clips_manifest.json` のクリップ一覧とruns一覧も表示し、`project folder`, `outputs folder`, `cache folder`, `clips folder`, `run folder` をOS標準のエクスプローラーで開くボタンと、`result.mp4` を標準プレイヤーで開くボタンもあります。

GUIはまだMVPです。OpenCVのROI選択やキャリブレーション用クリック画面は、従来どおり別ウィンドウとして開きます。将来的にはsubprocess呼び出しから内部API呼び出しへ移行し、手動修正UIやGUI内でのROI/キャリブレーション点指定へ拡張する想定です。

## Windowsの文字化け対策

GUIとCLIは日本語ログをUTF-8として扱う前提です。`app.py` 起動時とGUIのsubprocess実行時に、以下の環境変数を設定します。

```text
PYTHONIOENCODING=utf-8
PYTHONUTF8=1
```

GUI側のsubprocessは `encoding="utf-8"`、`errors="replace"` でstdout/stderrを読み込みます。ログコンソールの起動時には `UTF-8確認: 日本語ログテスト` を表示するので、文字化けがないかすぐ確認できます。

PowerShell側で文字化けが残る場合は、必要に応じて以下を実行してから起動してください。

```powershell
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
python app.py
```

## アーキテクチャ概要

Adobe Premiere / After Effects のようなプロジェクト中心アプリへ育てるため、CLI互換を保ったまま層を分け始めています。

```text
src/
  core/       # 動画I/O、検出、追跡、選手識別、役割分類、キャリブレーション、分析、可視化の将来配置先
  project/    # project.json、cache/output/debugパス、schemaの将来配置先
  gui/        # PySide6 UI専用
  cli/        # CLI入口やsubprocessコマンド組み立ての薄い補助
```

現在は安全な移行段階のため、既存の `src/video_io.py`, `src/player_detector.py`, `src/player_tracker.py`, `src/pitch_calibration.py`, `src/analytics.py`, `src/visualization.py`, `src/project_io.py` は互換用に残しています。新しい `src/core/*` と `src/project/project_io.py` は、既存実装を参照する薄いラッパーです。今後、CLIスクリプトを薄い入口に保ちながら、実処理を `src/core/` と `src/project/` へ段階的に移します。

## 解析の流れ

プロジェクト方式:

1. `create_project.py` で `projects/<name>/project.json` を作る
2. `run_tracker.py --project <name>` で対象選手を選択して追跡する
3. `calibrate_pitch.py --project <name>` でコート基準点をクリックする
4. 必要に応じて `interpolate_lost.py --project <name>` で短いlost区間を補間する
5. `analyze_track.py --project <name>` で距離、速度、軌跡、ヒートマップを出力する

従来の単体ファイル方式:

1. `data/input/` に `match.mp4` を置く
2. `run_tracker.py` で対象選手を選択して追跡する
3. `calibrate_pitch.py` でコート基準点をクリックしてピッチ座標変換を作る
4. `analyze_track.py` で距離、速度、軌跡、ヒートマップを出力する

## 実行方法

### 0. プロジェクト作成

1試合ごとに `projects/<name>/` を作成し、動画、キャッシュ、出力、デバッグ画像をまとめて管理できます。

```powershell
python create_project.py --name match_001 --video data/input/match.mp4
```

デフォルトは容量節約のため、元動画をコピーせず参照パスだけを `project.json` に保存します。動画もプロジェクト内にコピーしたい場合:

```powershell
python create_project.py --name match_001 --video data/input/match.mp4 --copy-video
```

作成される構成:

```text
projects/match_001/
  project.json
  source/
  cache/
  outputs/
  debug/
    frames/
```

プロジェクト方式の実行例:

```powershell
python run_tracker.py --project match_001
python calibrate_pitch.py --project match_001 --frame 0
python interpolate_lost.py --project match_001
python compare_tracks.py --project match_001
python analyze_track.py --project match_001
python generate_clips.py --project match_001 --pre-sec 3 --post-sec 3
```

`run_tracker.py --project` は `project.json` から動画パス、モデル、デバイス、出力先を読みます。`--model yolov8s.pt` や `--device cpu` を付けると、その実行だけ上書きできます。

プロジェクト方式の主な保存先:

- `projects/match_001/cache/tracks_raw.csv`
- `projects/match_001/cache/all_tracks.csv`: YOLO tracking結果の全人物候補
- `projects/match_001/cache/tracks_corrected.csv`: 手動修正用。存在する場合、分析時に優先されます
- `projects/match_001/cache/lost_frames.csv`
- `projects/match_001/cache/track_log.json`
- `projects/match_001/cache/target_profile.json`: 初期ROIから作る対象選手プロファイル
- `projects/match_001/cache/pitch_config.json`
- `projects/match_001/outputs/result.mp4`
- `projects/match_001/outputs/pitch_calibration_overlay.png`
- `projects/match_001/outputs/pitch_warp_preview.png`
- `projects/match_001/outputs/track_analyzed.csv`
- `projects/match_001/outputs/pitch_trajectory.png`
- `projects/match_001/outputs/heatmap.png`
- `projects/match_001/outputs/speed_graph.png`
- `projects/match_001/outputs/track_comparison.png`
- `projects/match_001/outputs/track_comparison_report.json`
- `projects/match_001/outputs/summary.json`
- `projects/match_001/outputs/clips/`
- `projects/match_001/debug/frames/`: 対象選択フレームとlost時の確認画像
- `projects/match_001/runs/<run-name>/`: 設定比較用のrun別結果

### Run管理

同じ試合でtracker、model、imgsz、conf、strict lock、補間、キャリブレーション設定を比較したい場合は、上書き防止のため `--run-name` を使います。指定しない場合は従来通り `projects/<name>/cache/`, `outputs/`, `debug/` に保存します。

```powershell
python run_tracker.py --project match_001 --run-name botsort_strict --tracker botsort.yaml --imgsz 1280 --strict-target-lock
python calibrate_pitch.py --project match_001 --run-name botsort_strict --frame 0
python interpolate_lost.py --project match_001 --run-name botsort_strict --max-gap-frames 15
python analyze_track.py --project match_001 --run-name botsort_strict
python compare_tracks.py --project match_001 --run-name botsort_strict
python generate_clips.py --project match_001 --run-name botsort_strict
```

作成される構成:

```text
projects/match_001/runs/botsort_strict/
  cache/
  outputs/
  debug/
  run_config.json
```

`run_config.json` には、tracker、model、imgsz、conf、iou、strict_target_lock、min_target_score、max_pixel_jump、referee_filter、team_filter、使用したpitch_config、created_atを保存します。

設定比較の流れ:

1. 基準runを作る: `--run-name baseline`
2. 条件を変えたrunを作る: `--run-name botsort_strict` など
3. 各runでLost補間、分析、比較レポート、クリップ生成を実行
4. GUIのResults画面でrunを切り替えて、summary、比較画像、クリップを確認

run指定時の後続処理は、そのrun配下の `tracks_corrected.csv`、`tracks_interpolated.csv`、`tracks_raw.csv` を優先します。見つからない場合はproject直下のファイルをfallbackとして使います。

### 1. 選手追跡

従来の単体ファイル方式:

```powershell
python run_tracker.py --video data/input/match.mp4 --output data/output/result.mp4 --csv data/output/track.csv
```

最初のフレームでOpenCVのROI選択ウィンドウが開きます。対象選手を矩形で囲み、EnterまたはSpaceで確定します。Escでキャンセルできます。

開始フレームを変える場合:

```powershell
python run_tracker.py --video data/input/match.mp4 --start-frame 1200 --output data/output/result.mp4 --csv data/output/track.csv
```

CPUを明示する場合:

```powershell
python run_tracker.py --video data/input/match.mp4 --device cpu
```

GPUを試す場合:

```powershell
python run_tracker.py --video data/input/match.mp4 --device cuda
```

モデルを変える場合:

```powershell
python run_tracker.py --video data/input/match.mp4 --model yolov8s.pt
```

`yolov8n.pt` は軽量で最初の確認向き、`yolov8s.pt` は少し重い代わりに検出が安定しやすいです。

精度改善設定の例:

```powershell
python run_tracker.py --project match_001 --tracker botsort.yaml --imgsz 1280 --conf 0.25 --iou 0.7
```

- `--tracker`: `bytetrack.yaml` または `botsort.yaml` を指定できます。ByteTrackでIDが飛ぶ場合はBoT-SORTを試してください。
- `--imgsz`: YOLO推論画像サイズです。低画質/遠景で選手が小さい場合は `1280` 以上を試してください。大きくすると遅くなります。
- `--conf`: 検出信頼度しきい値です。検出漏れが多い場合は `0.15` などへ下げて試します。
- `--iou`: NMSのIoUしきい値です。選手が密集して検出が潰れる場合の調整に使います。
- `--disable-referee-filter`: レフリー除外フィルタを無効にします。黒や蛍光色ユニフォームの選手を誤って除外する場合に使います。

初期ROIで選んだ対象選手から `target_profile.json` を作成し、上半身/下半身のHSVヒストグラム、代表色、bboxサイズを保存します。以後はtrack_idだけでなく、色類似度、前フレーム位置、bboxサイズ、レフリー判定を合成した `target_score` で対象候補を選びます。緑ユニフォームは芝と混ざりやすいため、完全自動で安定しない場合はCSV手動補正や次フェーズのReIDが必要です。

別人へ急に飛ぶ場合の安全設定:

```powershell
python run_tracker.py --project match_001 --strict-target-lock --min-target-score 0.55 --max-pixel-jump 80
```

- `--strict-target-lock`: 前フレーム対象位置から遠すぎる候補を絶対に対象にしません。
- `--min-target-score`: 対象採用の最低スコアです。別人に飛ぶ場合は `0.55` などへ上げます。
- `--max-pixel-jump`: 1フレームで許す最大移動量です。別人へ飛ぶ場合は下げます。未指定時は画面幅の約5%です。
- `--max-meter-jump`: `pitch_config.json` がある場合に使うメートル単位の最大移動量です。未指定時は2.0mです。
- `--disable-team-filter`: 対象チーム以外を除外するフィルタを無効にします。チーム分類が不安定な時だけ使います。

追跡が途切れても、別人を追い続けるより `lost_flag=true` の方が安全です。`lost_frames.csv` と `debug/frames` を見ながら、後からCSV修正または開始フレーム変更で補正してください。

### 2. Lost補間

別人に飛ばすより、いったん `lost_flag=true` にして後処理で補間する方が安全です。`interpolate_lost.py` は `tracks_raw.csv` を変更せず、前後フレームと `all_tracks.csv` を使って `tracks_interpolated.csv` を作ります。

```powershell
python interpolate_lost.py --project projects/match_001
```

短いlost区間は前後のTARGET位置から線形補間します。lost区間中に `all_tracks.csv` の候補がある場合は、予測位置への近さ、`target_team` 一致、refereeではないこと、bboxサイズ、`color_similarity` / `target_score` を使って候補を採用します。信頼できない候補は採用せず、線形補間bboxを使います。

```powershell
python interpolate_lost.py --project projects/match_001 --max-gap-frames 15 --smooth-window 5
```

- `--max-gap-frames`: 補間する最大lost長です。25fpsでは15 frame前後から試します。
- `--smooth-window`: 補間後の `foot_x`, `foot_y` に使う簡易平滑化窓です。
- 長いlost区間は推定の信頼度が低いため、自動補間せず手動確認を推奨します。

`analyze_track.py --project` の入力優先順位は `tracks_corrected.csv`、`tracks_interpolated.csv`、`tracks_raw.csv` です。手動補正ファイルがある場合は常に最優先です。

### 3. 補間前後の比較レポート

`compare_tracks.py` は `tracks_raw.csv` と、存在すれば `tracks_interpolated.csv` / `tracks_corrected.csv` を比較し、Lost補間や手動補正でどれだけ改善したかを確認するレポートを作ります。

```powershell
python compare_tracks.py --project projects/match_001
```

出力:

- `projects/match_001/outputs/track_comparison.png`: raw / interpolated / correctedの軌跡、lost区間、補間点、速度グラフ比較
- `projects/match_001/outputs/track_comparison_report.json`: lost数、tracking_success_rate、総距離、最高速度、平均速度、補間フレーム数、異常速度フレーム数、最大ジャンプ距離

`pitch_config.json` がある場合はメートル座標で距離・速度を比較します。ない場合は画像座標で軌跡比較を行い、距離・速度系のメートル指標は未計算になります。

### 4. サッカー分析

`analyze_track.py` は距離・速度だけでなく、対象選手の行動分析、ポジション分析、エリア分析も出力します。

```powershell
python analyze_track.py --project projects/match_001 --run-name botsort_strict
```

追加出力:

- `outputs/zone_statistics.json`: ピッチを `Defensive Third` / `Middle Third` / `Attacking Third` と `Left` / `Center` / `Right` に分けた9ゾーンの滞在時間、滞在率、ゾーン遷移回数
- `outputs/position_estimation.json`: 平均位置、行動範囲、攻守方向からのルールベース推定ポジション。候補は `GK`, `CB`, `LB`, `RB`, `DMF`, `CMF`, `AMF`, `LW`, `RW`, `ST`
- `outputs/sprint_report.json`: スプリント回数、継続時間、最高スプリント速度、平均スプリント速度
- `outputs/activity_report.json`: 総移動距離、高強度走行距離、低強度移動距離、停止時間、平均速度、最高速度
- `outputs/heatmap_occupancy.png`: 滞在ヒートマップ
- `outputs/heatmap_movement.png`: 移動距離で重み付けしたMovement Heatmap

スプリント判定はMVPではルールベースです。必要に応じて以下を調整してください。

```powershell
python analyze_track.py --project projects/match_001 --run-name botsort_strict --sprint-speed-km-h 25 --sprint-min-duration-sec 1.0
```

`generate_clips.py` は `track_analyzed.csv` に `sprint_flag` がある場合、`sprint_events` もクリップ生成対象にします。

```powershell
python generate_clips.py --project projects/match_001 --run-name botsort_strict
```

`generate_analysis_report.py` は、SAM分類レポートに加えて `Position Summary`, `Zone Summary`, `Sprint Summary`, `Activity Summary` を `analysis_report.md` へ統合します。

```powershell
python generate_analysis_report.py --project projects/match_001 --run-name botsort_strict
```

分析結果を信用する前に、妥当性チェックを実行してください。

```powershell
python validate_analysis.py --project projects/match_001 --run-name botsort_strict
```

`validate_analysis.py` は `track_analyzed.csv`, `summary.json`, `zone_statistics.json`, `position_estimation.json`, `sprint_report.json`, `activity_report.json`, `pitch_config.json` を読み、距離・速度・ピッチ範囲外座標・ゾーン滞在時間・スプリント過多・lost率・キャリブレーション品質を検査します。

出力:

- `outputs/validation_report.json`
- `outputs/validation_report.md`

`overall_status` が `warning` または `error` の場合は、距離・速度・ポジション推定をそのまま解釈せず、`speed_graph.png`, `pitch_warp_preview.png`, `track_analyzed.csv` の外れ値、lost率を確認してください。特に `calibration_quality` が `bad` の場合、ゾーン・距離・速度は参考値として扱ってください。

### 4. ピッチキャリブレーション

プロジェクト方式:

```powershell
python calibrate_pitch.py --project match_001 --frame 0
```

従来の単体ファイル方式:

```powershell
python calibrate_pitch.py --video data/input/match.mp4 --frame 0
```

デフォルトではフルコートを `105m x 68m` として、以下の順に4点をクリックします。4点方式は簡易版です。

1. ピッチ左上
2. ピッチ右上
3. ピッチ右下
4. ピッチ左下

精度を上げる場合は、点名プリセットを使って8点以上をクリックしてください。点が多い場合は `cv2.findHomography(..., RANSAC)` を使い、クリック誤差や外れ点に少し強くなります。

```powershell
python calibrate_pitch.py --project match_001 --frame 0 --preset-points "top_left_corner,top_right_corner,bottom_right_corner,bottom_left_corner,center_spot,halfway_top_touchline,halfway_bottom_touchline,left_penalty_area_top_right,left_penalty_area_bottom_right,right_penalty_area_top_left,right_penalty_area_bottom_left"
```

利用可能な点名を確認する場合:

```powershell
python calibrate_pitch.py --list-points
```

おすすめのクリック点:

- ゴールポスト
- ペナルティエリア角
- ゴールエリア角
- センターラインとタッチラインの交点
- センタースポット

斜め撮影では、クリック点を画面全体に広く散らしてください。片側のゴール付近だけに点が集まると、反対側の座標変換が不安定になります。

少年用コートなどでサイズを変える場合:

```powershell
python calibrate_pitch.py --video data/input/match.mp4 --pitch-width-m 80 --pitch-height-m 50
```

4点より多い基準点を使う場合は、クリック順と同じ実座標を指定します。

```powershell
python calibrate_pitch.py --video data/input/match.mp4 --world-points "0,0;105,0;105,68;0,68;52.5,34"
```

キャリブレーション後は以下を確認してください。

- `outputs/pitch_calibration_overlay.png`: 元映像上のクリック点、再投影点、誤差線
- `outputs/pitch_warp_preview.png`: 上から見た2Dピッチへのワープ結果
- `pitch_config.json` の `calibration_quality`, `reprojection_error_mean`, `reprojection_error_max`

`pitch_warp_preview.png` でラインが大きく曲がる、ゴールやペナルティエリアの位置が明らかにずれる場合は、点の順序やクリック位置を見直してください。歪みが強い広角レンズでは、単一ホモグラフィだけでは補正に限界があります。

### 5. 分析と可視化

プロジェクト方式:

```powershell
python analyze_track.py --project match_001
```

`projects/match_001/cache/tracks_corrected.csv` が存在する場合は、それを最優先して分析します。存在しない場合は `tracks_interpolated.csv`、最後に `tracks_raw.csv` を使います。

従来の単体ファイル方式:

```powershell
python analyze_track.py --csv data/output/track.csv --pitch-config config/pitch_config.json --output-dir data/output
```

`track.csv` を手で修正した後も、同じコマンドで再分析できます。

### 6. 自動クリップ生成

`generate_clips.py` は `project.json` の `video_path` を元動画として使い、追跡CSVから重要シーンを短いmp4として切り出します。入力CSVは `tracks_corrected.csv`、`tracks_interpolated.csv`、`tracks_raw.csv` の順で自動選択します。

```powershell
python generate_clips.py --project projects/match_001
```

前後に含める秒数を変える場合:

```powershell
python generate_clips.py --project projects/match_001 --pre-sec 3 --post-sec 3
```

生成するイベント:

- `max_speed`: 最高速度シーン
- `acceleration`: 急加速シーン
- `lost_events`: `lost_flag=true` の連続区間
- `interpolated_events`: `interpolated_flag=true` の連続区間
- `speed_outliers`: `speed_outlier_flag=true` または `speed_km_h >= 40` の連続区間

`track_analyzed.csv` がある場合は、速度・異常速度の列を補助的に使います。最高速度、急加速、異常速度クリップを確認したい場合は、先に `analyze_track.py --project ...` を実行しておくのがおすすめです。

クリップ名にはイベント種別、source frame、速度やlost長が入ります。例: `max_speed_frame_1234_28.4kmh.mp4`, `lost_frame_3100_len_12.mp4`。クリップ映像には event type、frame、time、value、project name、可能な場合は対象選手bboxをoverlay表示します。

## 出力ファイル

プロジェクト方式では、同じ種類のファイルが `projects/<name>/cache/` と `projects/<name>/outputs/` に保存され、主要パスとsummaryは `project.json` に反映されます。

`run_tracker.py`:

- `data/output/result.mp4`: 対象選手の枠、track_id、フレーム番号、lost警告、軌跡ライン付き動画
- `data/output/track.csv`: フレームごとの追跡結果
- `data/output/all_tracks.csv`: 全人物候補のtrack_id、bbox、足元、role/team、target_score、gate状態
- `data/output/lost_frames.csv`: `lost_flag=true` のフレーム一覧
- `data/output/track_log.json`: fps、処理フレーム数、lost数、tracking_success_rateなどのログ
- `data/output/target_profile.json`: 対象選手プロファイル
- `data/output/trajectory.png`: 映像座標上の移動軌跡

`interpolate_lost.py`:

- `projects/<name>/cache/tracks_interpolated.csv`: lost補間後の追跡CSV
- `projects/<name>/cache/interpolation_log.json`: lost区間ごとの補間方法、confidence、前後フレーム
- `projects/<name>/outputs/interpolated_trajectory.png`: 元の追跡点と補間点を区別した軌跡画像
- `projects/<name>/debug/interpolation/`: lost区間ごとの確認画像

`compare_tracks.py`:

- `projects/<name>/outputs/track_comparison.png`: raw / interpolated / correctedの比較画像
- `projects/<name>/outputs/track_comparison_report.json`: 補間前後のlost数、成功率、距離、速度、最大ジャンプ距離などの比較レポート

`generate_analysis_report.py`:

- `projects/<name>/cache/mask_analytics.csv`: SAM mask品質と分類confidenceを追加した分析用CSV
- `projects/<name>/outputs/team_classification_report.json`: チーム分類サマリー
- `projects/<name>/outputs/role_classification_report.json`: レフリー/選手分類サマリー
- `projects/<name>/outputs/analysis_report.json`: tracking/interpolation/team/role/SAM/position/zone/sprint/activityの統合レポート
- `projects/<name>/outputs/analysis_report.md`: 人が読みやすいMarkdown版レポート

`validate_analysis.py`:

- `projects/<name>/outputs/validation_report.json`: 分析結果の妥当性チェック結果
- `projects/<name>/outputs/validation_report.md`: 人が読みやすいMarkdown版の検証レポート

`generate_clips.py`:

- `projects/<name>/outputs/clips/*.mp4`: イベント前後を含む確認用クリップ。event情報と対象bboxをoverlay表示
- `projects/<name>/outputs/clips/clips_manifest.json`: クリップ名、イベント種別、開始/終了フレーム、時刻、source_frame、value、出力パス、source_track_file、fps、frame_width、frame_height、pre_sec、post_sec、created_at、has_overlay

`calibrate_pitch.py`:

- `config/pitch_config.json`: 画像座標、実座標、点名、ホモグラフィ行列、ピッチサイズ、再投影誤差、quality、RANSAC inlier/outlier数
- `projects/<name>/outputs/pitch_calibration_overlay.png`: クリック点、点名、再投影点、誤差線
- `projects/<name>/outputs/pitch_warp_preview.png`: 上から見た2Dピッチへのワープ確認画像

`analyze_track.py`:

- `data/output/track_analyzed.csv`: ピッチ座標、速度、距離を追加したCSV
- `data/output/pitch_trajectory.png`: ピッチ上の移動軌跡
- `data/output/heatmap.png`: ヒートマップ
- `data/output/speed_graph.png`: 速度グラフ
- `data/output/summary.json`: 総移動距離、最高速度、平均速度、active time、lost数、成功率
- `data/output/lost_frames.csv`: `lost_flag=true` のフレーム抽出

## CSVの主な列

追跡CSV:

- `frame_index`
- `time_sec`
- `track_id`
- `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`
- `bbox_center_x`, `bbox_center_y`
- `foot_x`, `foot_y`
- `confidence`
- `lost_flag`
- `frame_width`, `frame_height`, `fps`
- `role_label`, `role_score`
- `team_label`, `team_score`
- `color_similarity`, `position_similarity`, `size_similarity`, `target_score`
- `direction_similarity`, `gate_pass`, `gate_reason`
- `tracker_name`, `imgsz`, `conf_threshold`, `iou_threshold`

全選手CSV `all_tracks.csv`:

- `frame_index`, `time_sec`, `track_id`
- `bbox`, `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`
- `foot_x`, `foot_y`, `confidence`
- `role_label`, `team_label`
- `color_features`
- `pitch_x_m`, `pitch_y_m`: `pitch_config.json` がある場合のみ
- `target_score`, `gate_pass`, `gate_reason`

分析後CSVで追加される列:

- `pitch_x_m`, `pitch_y_m`
- `speed_m_s`, `speed_km_h`
- `raw_speed_km_h`, `speed_outlier_flag`
- `distance_from_prev_m`
- `total_distance_m`

補間後CSV `tracks_interpolated.csv` で追加される列:

- `interpolated_flag`
- `interpolation_method`
- `interpolation_confidence`
- `source_track_id`
- `original_lost_flag`

ピッチ座標変換にはbbox中心ではなく、足元位置 `foot_x`, `foot_y` を使います。`analyze_track.py` は `speed_km_h >= 40` を外れ値として扱い、前後の値から補間して距離と速度を再計算します。

## 実動画で最初に確認するチェックリスト

- まず5秒から30秒程度の短い区間で試す: `--max-frames 300` などを使う
- 対象選手が大きく映り、他選手と重なりにくい `--start-frame` を選ぶ
- ROIは対象選手の頭から足元まで少し余裕を持って囲む
- `data/output/result.mp4` で枠が対象選手に乗り続けているか確認する
- `data/output/lost_frames.csv` が空、または許容できるフレーム数か確認する
- `data/output/track_log.json` の `tracking_success_rate` を確認する
- lostが多い場合は `--conf 0.15` など少し下げて再実行する
- ID入れ替わりが多い場合は `--model yolov8s.pt` を試す
- ByteTrackでIDが飛ぶ場合は `--tracker botsort.yaml` を試す
- 遠景で検出漏れが多い場合は `--imgsz 1280` 以上を試す
- レフリーへ枠が移る場合はreferee filterが有効か確認する
- 別人へ飛ぶ場合は `--strict-target-lock` をONにする
- まだ飛ぶ場合は `--min-target-score` を上げ、`--max-pixel-jump` を下げる
- 対象チーム以外に飛ぶ場合はteam filterが有効か確認する
- lostが短い区間は `interpolate_lost.py` で補間してから分析する
- 補間後は `compare_tracks.py --project projects/<name>` でrawとの差分を確認する
- 重要シーン確認には `generate_clips.py --project projects/<name>` でイベントクリップを生成する
- 長いlost区間は自動補間の信頼度が低いので `tracks_corrected.csv` で手動補正する
- GPUで不安定な場合は `--device cpu` でまず正しく動くか確認する
- キャリブレーション点の番号順と実座標順が一致しているか確認する
- キャリブレーションは4点だけでなく、8点以上を画面全体に散らしてクリックする
- `pitch_warp_preview.png` でピッチ外枠、センターライン、ペナルティエリア、ゴールエリアの見え方を確認する

## 推奨撮影条件

- FX3をサイドライン中央付近に設置
- なるべく高い位置から撮影
- 4K/60fps推奨
- 三脚固定
- パン・ズームなし
- 露出固定
- ホワイトバランス固定
- フォーカス固定
- シャッター速度は1/125前後
- S-Logよりも解析しやすい通常のピクチャープロファイル推奨
- コートラインが見えるように撮影

## 精度上の限界

- 単眼固定カメラのため、奥行きや接地位置の推定には限界があります。
- 選手同士が重なる場面ではIDが入れ替わることがあります。
- bbox下辺中央を足元として使うため、姿勢、影、遮蔽、検出bboxの揺れで誤差が出ます。
- 緑ユニフォームは芝と色が近く、色特徴だけでは対象選手の再同定が不安定になることがあります。
- レフリー除外はルールベースの色判定なので、黒や蛍光色ユニフォームの選手は誤除外される場合があります。
- Lost補間は前後フレームからの推定なので、長い欠損や画面外移動では信頼度が下がります。
- ホモグラフィは平面近似なので、カメラの歪みやピッチ外の高さ方向の情報は補正できません。
- 速度はフレーム間距離からの推定で、検出ブレを平滑化しているため公式計測の精度ではありません。

## ダミーデータで分析側を試す

実動画がない場合でも、分析CSVと可視化の流れだけ確認できます。

```powershell
python create_dummy_data.py
python analyze_track.py --csv data/output/dummy_track.csv --pitch-config config/dummy_pitch_config.json --output-dir data/output/dummy_analysis
```

ダミー動画はYOLO追跡精度の確認用ではなく、`analyze_track.py` の処理確認用です。

## トラブルシュート

- 動画が読めない: mp4のコーデックをH.264などOpenCVで読みやすい形式に変換してください。
- YOLOモデルが読めない: 初回は `yolov8n.pt` のダウンロードが必要です。ネットワークが使えない場合は `.pt` を手動配置して `--model path\to\model.pt` を指定してください。
- GPUで落ちる: `--device cpu` で再実行してください。
- キャリブレーションに失敗する: 点の順番、同一直線上に点が並んでいないか、4点以上あるかを確認してください。
- 追跡が外れる: `track.csv` の該当フレームを修正するか、`--start-frame` を変えて再実行してください。
- レフリーを追ってしまう: referee filterを有効にし、必要に応じて `debug/frames` の `target_score` 表示を確認してください。

## 今後追加すべき機能

- lostフレームを動画で確認してクリック修正する専用UI
- チーム色や背番号を使った対象選手の再同定
- BoT-SORT/ReID設定ファイルの調整
- レンズ歪み補正
- ピッチライン自動検出によるキャリブレーション補助
- 複数区間の手動ROI再指定
- 速度外れ値検出と補間方法の改善
- 複数選手対応

## 参考

- [Ultralytics YOLO Tracking](https://docs.ultralytics.com/modes/track/)
- [PyTorch Start Locally](https://pytorch.org/get-started/locally/)
"# soccervisanalyzer" 

## Windows CMDでの文字化け対策

MarkdownやJSONの日本語が `邱冗...` のように文字化けする場合は、表示前にUTF-8コードページへ切り替えてください。

```cmd
chcp 65001
type projects\test-001\runs\sam_mask_diagnostic_same_roi\outputs\validation_report.md
```

PowerShellやVS Codeで開く場合も、文字コードはUTF-8として扱ってください。各レポート生成スクリプトはUTF-8でファイルを書き込みます。
