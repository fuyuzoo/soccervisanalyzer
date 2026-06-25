# Soccer Player Tracker MVP

Windows 11上で、固定カメラ1台のサッカー試合映像から、ユーザーが指定した1人の選手を半自動で追跡・分析する研究開発用MVPです。

現時点ではプロスポーツ公式トラッキングのような精度ではなく、以下を目的にしています。

- 対象選手のbbox追跡
- ピッチ座標への変換
- 距離・速度・ヒートマップ・スプリントなどの分析
- lost区間の後処理補間
- run単位の設定比較
- PySide6 GUIからの操作
- SAM人物マスクのoptional検証

## 前提

- Windows 11
- Python 3.11以上
- 入力動画はmp4想定
- 固定カメラ1台
- GPS、IMU、マーカー、ウェアラブルセンサーなし
- オフライン解析

## セットアップ

PowerShellで実行します。

```powershell
cd C:\Temp\soccervisanalyzer\soccer_player_tracker
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

GPUを使う場合は、環境に合うPyTorchを先に入れてください。

- PyTorch公式: https://pytorch.org/get-started/locally/

GPU確認:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

CPUでも動作するようにしています。CUDAが使えない場合は `--device cpu` を指定してください。

## GUI起動

```powershell
.\.venv\Scripts\activate
python app.py
```

GUIは既存CLIをsubprocessで呼び出すMVPです。左サイドバーから以下を操作できます。

- Project: プロジェクト作成・読み込み
- Environment: Python / CUDA / GPU / 主要ライブラリ診断
- Tracking: 動画プレビュー、start-frame指定、追跡実行
- Calibration: ピッチ基準点指定、品質確認
- Analysis: Lost補間、分析、比較、クリップ生成
- Results: 解析結果ダッシュボード、画像・レポート確認

GUIからCLIを実行する場合、プロジェクトルートの `.venv\Scripts\python.exe` を優先して使います。ログ欄に `使用Python: ...` が表示されます。

## 基本ワークフロー

### 1. プロジェクト作成

```powershell
python create_project.py --name match_001 --video data/input/match.mp4
```

動画をプロジェクト内へコピーしたい場合:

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
  runs/
```

### 2. トラッキング

```powershell
python run_tracker.py --project match_001 --tracker botsort.yaml --imgsz 1280 --device cuda
```

短い実験:

```powershell
python run_tracker.py --project match_001 --run-name botsort_strict --tracker botsort.yaml --imgsz 1280 --strict-target-lock --max-frames 300
```

主なオプション:

- `--run-name`: `projects/<name>/runs/<run-name>/` に結果保存
- `--start-frame`: ROI選択を始めるフレーム
- `--model`: `yolov8n.pt`, `yolov8s.pt` など
- `--device`: `cpu`, `cuda`
- `--tracker`: `bytetrack.yaml`, `botsort.yaml`
- `--imgsz`: 遠景では1280以上を試す
- `--conf`, `--iou`: YOLO推論しきい値
- `--strict-target-lock`: 別人へ飛ぶよりlostを優先
- `--min-target-score`: 対象候補採用の最低スコア
- `--max-pixel-jump`: ワープ防止ゲート

### 3. ピッチキャリブレーション

GUIまたはCLIで、映像上のピッチ基準点をクリックしてホモグラフィを作ります。

```powershell
python calibrate_pitch.py --project match_001 --frame 0
```

4点方式は簡易版です。実動画では8点以上を推奨します。

```powershell
python calibrate_pitch.py --project match_001 --frame 0 --preset-points "top_left_corner,top_right_corner,bottom_right_corner,bottom_left_corner,center_spot,halfway_top_touchline,halfway_bottom_touchline,left_penalty_area_top_right,left_penalty_area_bottom_right,right_penalty_area_top_left,right_penalty_area_bottom_left"
```

点名一覧:

```powershell
python calibrate_pitch.py --list-points
```

確認ファイル:

- `outputs/pitch_calibration_overlay.png`
- `outputs/pitch_warp_preview.png`
- `cache/pitch_config.json`

`pitch_warp_preview.png` でピッチ外枠、センターライン、ペナルティエリア、ゴールエリアの位置を確認してください。

### 4. Lost補間

別人へ飛ばすより、一度lostにして後処理で補間する方が安全です。

```powershell
python interpolate_lost.py --project match_001 --run-name botsort_strict
```

出力:

- `cache/tracks_interpolated.csv`
- `cache/interpolation_log.json`
- `outputs/interpolated_trajectory.png`

### 5. 分析

```powershell
python analyze_track.py --project match_001 --run-name botsort_strict
```

入力CSVの優先順:

1. `tracks_corrected.csv`
2. `tracks_interpolated.csv`
3. `tracks_raw.csv`

主な出力:

- `outputs/track_analyzed.csv`
- `outputs/summary.json`
- `outputs/pitch_trajectory.png`
- `outputs/heatmap.png`
- `outputs/heatmap_occupancy.png`
- `outputs/heatmap_movement.png`
- `outputs/speed_graph.png`
- `outputs/zone_statistics.json`
- `outputs/position_estimation.json`
- `outputs/sprint_report.json`
- `outputs/activity_report.json`

### 6. 妥当性チェック

分析結果を信用する前に実行してください。

```powershell
python validate_analysis.py --project match_001 --run-name botsort_strict
```

出力:

- `outputs/validation_report.json`
- `outputs/validation_report.md`

チェック内容:

- 総移動距離が過大でないか
- 最高速度が人間として異常でないか
- `speed_km_h` にNaN/infがないか
- ピッチ範囲外座標が多すぎないか
- ゾーン滞在時間が解析時間と近いか
- スプリント数が短時間runで過剰でないか
- lost率が高すぎないか
- `calibration_quality` がbadでないか

### 7. 比較レポート

```powershell
python compare_tracks.py --project match_001 --run-name botsort_strict
```

出力:

- `outputs/track_comparison.png`
- `outputs/track_comparison_report.json`

### 8. 自動クリップ生成

```powershell
python generate_clips.py --project match_001 --run-name botsort_strict --pre-sec 3 --post-sec 3
```

生成イベント:

- `max_speed`
- `acceleration`
- `lost_events`
- `interpolated_events`
- `speed_outliers`
- `sprint_events`

出力:

- `outputs/clips/*.mp4`
- `outputs/clips/clips_manifest.json`

## run管理

設定比較したい場合は `--run-name` を使います。

```powershell
python run_tracker.py --project match_001 --run-name imgsz1280_botsort --tracker botsort.yaml --imgsz 1280
python run_tracker.py --project match_001 --run-name imgsz1600_botsort --tracker botsort.yaml --imgsz 1600
```

run指定時の保存先:

```text
projects/match_001/runs/<run-name>/
  cache/
  outputs/
  debug/
  run_config.json
```

指定しない場合は従来通りproject直下の `cache/`, `outputs/`, `debug/` を使います。

## Results画面の見方

GUIのResults画面は解析結果ダッシュボードです。

上部:

- Tracking Quality
- Lost Frames
- Validation
- Estimated Position
- Total Distance
- Max Speed
- Average Speed

中央:

- Pitch Trajectory
- Occupancy Heatmap
- Movement Heatmap
- Speed Graph

下部:

- SAM / Team / Role Summary
- Track comparison
- report files
- clips list

未生成ファイルは控えめに「未生成」と表示されます。

## SAM optional検証

SAMは本体必須ではありません。まずは診断・特徴抽出用途です。追跡判断へ直接入れるのは現時点では推奨しません。

追加セットアップ:

```powershell
pip install -r requirements-sam.txt
```

SAM checkpointはリポジトリにコミットしません。`checkpoints/` などローカルに置いてください。

実験:

```powershell
python experiment_sam_mask.py --project projects/test-001 --run-name botsort_strict --frame 100 --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth
```

run_tracker統合診断:

```powershell
python run_tracker.py --project projects/test-001 --run-name sam_mask_diagnostic --tracker botsort.yaml --imgsz 1280 --strict-target-lock --use-sam-mask --sam-score-mode off --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth --sam-model-type vit_b --max-frames 300
```

重要:

- デフォルトは `--sam-score-mode off`
- SAMはmask生成、masked color特徴、team/role分類の参考、debug overlay、report用途
- tracking_success_rateが悪化する場合はscoreに使わない
- SAM3は本体統合せず、別ブランチ/別環境で後日検証

比較:

```powershell
python compare_sam_results.py --project projects/test-001 --run-name botsort_strict
```

統合レポート:

```powershell
python generate_analysis_report.py --project projects/test-001 --run-name sam_mask_diagnostic
```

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
- S-Logより通常のピクチャープロファイル推奨
- コートラインが見えるように撮影

## 実動画で最初に確認するチェックリスト

- まず `--max-frames 300` など短い範囲で試す
- 対象選手が見やすい `--start-frame` を選ぶ
- ROIは頭から足元まで少し余裕を持って囲む
- `result.mp4` で枠が対象選手に乗り続けるか確認
- `lost_frames.csv` の数を確認
- `track_log.json` の `tracking_success_rate` を確認
- ByteTrackでIDが飛ぶ場合は `--tracker botsort.yaml`
- 遠景で検出漏れが多い場合は `--imgsz 1280` 以上
- 別人へ飛ぶ場合は `--strict-target-lock`
- まだ飛ぶ場合は `--min-target-score` を上げる
- `--max-pixel-jump` を下げる
- 短いlost区間は `interpolate_lost.py`
- 分析後は `validate_analysis.py`
- キャリブレーションは8点以上を画面全体に散らす
- `pitch_warp_preview.png` を必ず確認

## 精度上の限界

- 単眼固定カメラなので奥行き推定に限界があります。
- 選手同士が重なるとIDが入れ替わることがあります。
- bbox下辺中央を足元として使うため、検出bboxの揺れが距離・速度に影響します。
- 緑ユニフォームは芝と混ざりやすく、色特徴だけでは不安定です。
- レフリー除外・チーム分類はルールベースのため誤判定があります。
- Lost補間は短い欠損向けです。長いlost区間は手動補正を推奨します。
- ホモグラフィは平面近似です。広角歪みや高低差は補正しきれません。

## 文字化け対策

CLI/GUIはUTF-8前提です。Windows CMDでMarkdownやJSONを見る場合は以下を実行してください。

```cmd
chcp 65001
type projects\match_001\outputs\validation_report.md
```

PowerShellでは必要に応じて:

```powershell
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
python app.py
```

## トラブルシュート

- `python` が見つからない: `.venv\Scripts\activate` 後に実行してください。
- `cv2` がない: `pip install -r requirements.txt` を確認してください。
- GPUで落ちる: `--device cpu` で再実行してください。
- YOLOモデルが読めない: `--model yolov8n.pt` またはローカルの`.pt`パスを指定してください。
- キャリブレーションがbad: 点数を増やし、画面全体に散らしてください。
- 追跡が別人に飛ぶ: `--strict-target-lock`, `--min-target-score`, `--max-pixel-jump` を調整してください。

## 今後の候補

- GUI内ROI選択
- 手動補正UI
- レンズ歪み補正
- ピッチライン自動検出
- 複数選手トラッキング
- ReIDモデルの導入
- SAM/SAM2の限定区間補助

## 参考

- Ultralytics YOLO Tracking: https://docs.ultralytics.com/modes/track/
- PyTorch Start Locally: https://pytorch.org/get-started/locally/

## Research Edition: Movement Analytics

`analyze_track.py` は、従来の距離・速度・ヒートマップに加えて、研究用のMovement Analyticsを出力します。

```powershell
python analyze_track.py --project match_001 --run-name botsort_strict
python generate_analysis_report.py --project match_001 --run-name botsort_strict
python validate_analysis.py --project match_001 --run-name botsort_strict
```

追加出力:

- `outputs/movement_timeline.csv`
- `outputs/speed_profile.json`
- `outputs/movement_network.json`
- `outputs/position_stability.json`
- `outputs/zone_transition.json`
- `outputs/direction_map.png`
- `outputs/activity_timeline.png`
- `outputs/acceleration_graph.png`
- `outputs/movement_network.png`
- `outputs/zone_transition.png`

主な追加指標:

- Acceleration / Deceleration
- Direction Change / Turning Angle
- Stop Count
- Standing / Walking / Jogging / Running / Sprint などのActivity分類
- Fatigue Index `0-100`
- Position Stability
- Zone Transition Matrix
- Movement Network

注意:

- SAMは引き続き診断用途です。tracking decisionには使いません。
- Movement Analyticsは `track_analyzed.csv` と `summary.json` を拡張しますが、`tracks_raw.csv` は変更しません。
- 既存runは `analyze_track.py --project ... --run-name ...` を再実行すれば再解析できます。
- 研究用途では、解析後に必ず `validate_analysis.py` を実行して、速度・加速度・方向変化・ゾーン遷移の妥当性を確認してください。
