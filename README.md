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

## 解析の流れ

プロジェクト方式:

1. `create_project.py` で `projects/<name>/project.json` を作る
2. `run_tracker.py --project <name>` で対象選手を選択して追跡する
3. `calibrate_pitch.py --project <name>` でコート基準点をクリックする
4. `analyze_track.py --project <name>` で距離、速度、軌跡、ヒートマップを出力する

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
python analyze_track.py --project match_001
```

`run_tracker.py --project` は `project.json` から動画パス、モデル、デバイス、出力先を読みます。`--model yolov8s.pt` や `--device cpu` を付けると、その実行だけ上書きできます。

プロジェクト方式の主な保存先:

- `projects/match_001/cache/tracks_raw.csv`
- `projects/match_001/cache/tracks_corrected.csv`: 手動修正用。存在する場合、分析時に優先されます
- `projects/match_001/cache/lost_frames.csv`
- `projects/match_001/cache/track_log.json`
- `projects/match_001/cache/pitch_config.json`
- `projects/match_001/outputs/result.mp4`
- `projects/match_001/outputs/track_analyzed.csv`
- `projects/match_001/outputs/pitch_trajectory.png`
- `projects/match_001/outputs/heatmap.png`
- `projects/match_001/outputs/speed_graph.png`
- `projects/match_001/outputs/summary.json`
- `projects/match_001/debug/frames/`: 対象選択フレームとlost時の確認画像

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

### 2. ピッチキャリブレーション

プロジェクト方式:

```powershell
python calibrate_pitch.py --project match_001 --frame 0
```

従来の単体ファイル方式:

```powershell
python calibrate_pitch.py --video data/input/match.mp4 --frame 0
```

デフォルトではフルコートを `105m x 68m` として、以下の順に4点をクリックします。

1. ピッチ左上
2. ピッチ右上
3. ピッチ右下
4. ピッチ左下

少年用コートなどでサイズを変える場合:

```powershell
python calibrate_pitch.py --video data/input/match.mp4 --pitch-width-m 80 --pitch-height-m 50
```

4点より多い基準点を使う場合は、クリック順と同じ実座標を指定します。

```powershell
python calibrate_pitch.py --video data/input/match.mp4 --world-points "0,0;105,0;105,68;0,68;52.5,34"
```

### 3. 分析と可視化

プロジェクト方式:

```powershell
python analyze_track.py --project match_001
```

`projects/match_001/cache/tracks_corrected.csv` が存在する場合は、それを優先して分析します。存在しない場合は `tracks_raw.csv` を使います。

従来の単体ファイル方式:

```powershell
python analyze_track.py --csv data/output/track.csv --pitch-config config/pitch_config.json --output-dir data/output
```

`track.csv` を手で修正した後も、同じコマンドで再分析できます。

## 出力ファイル

プロジェクト方式では、同じ種類のファイルが `projects/<name>/cache/` と `projects/<name>/outputs/` に保存され、主要パスとsummaryは `project.json` に反映されます。

`run_tracker.py`:

- `data/output/result.mp4`: 対象選手の枠、track_id、フレーム番号、lost警告、軌跡ライン付き動画
- `data/output/track.csv`: フレームごとの追跡結果
- `data/output/lost_frames.csv`: `lost_flag=true` のフレーム一覧
- `data/output/track_log.json`: fps、処理フレーム数、lost数、tracking_success_rateなどのログ
- `data/output/trajectory.png`: 映像座標上の移動軌跡

`calibrate_pitch.py`:

- `config/pitch_config.json`: 画像座標、実座標、ホモグラフィ行列、ピッチサイズ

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

分析後CSVで追加される列:

- `pitch_x_m`, `pitch_y_m`
- `speed_m_s`, `speed_km_h`
- `raw_speed_km_h`, `speed_outlier_flag`
- `distance_from_prev_m`
- `total_distance_m`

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
- GPUで不安定な場合は `--device cpu` でまず正しく動くか確認する
- キャリブレーション点の番号順と実座標順が一致しているか確認する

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
