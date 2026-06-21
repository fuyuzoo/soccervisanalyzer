# SAM人物マスク検証メモ

作成日: 2026-06-21

## 方針

SAM検証は本体の通常トラッキング、分析、GUI、run管理には直接組み込まない。まずは `feature/sam-mask-experiment` ブランチ上で、YOLO/BoT-SORTが出した人物bboxをSAM1のbox promptに渡し、bbox色特徴と人物マスク内色特徴を比較する。

この段階の目的は、追跡ロジックを置き換えることではなく、以下を確認すること。

- bbox内の芝背景をSAM人物マスクでどの程度除外できるか
- 緑ユニフォームと芝の混在が、mask内色特徴でどの程度改善するか
- referee / team分類に使う色特徴が安定するか
- 遠景・低解像度の選手でSAM maskが実用的な品質になるか

## SAM1/SAM2の扱い

- SAM1/SAM2はまず検証用途として扱う。
- SAM1を優先し、YOLO/BoT-SORTのbboxをbox promptとして使う。
- SAM2はlost区間や重なり区間の動画補助として将来検証する余地を残す。
- 本体の `requirements.txt` にはSAMを入れない。
- SAM検証時だけ `requirements-sam.txt` を使う。

## SAM3について

SAM3はまだ本体統合しない。

理由:

- SAM3はSAM Licenseであり、SAM1/SAM2のApache-2.0とは扱いが異なる。
- Python 3.12以上、PyTorch 2.7以上、CUDA 12.6以上など、既存MVPより重い環境要件がある。
- checkpoint accessやHugging Face認証が必要になる可能性がある。
- 商用利用、アプリ配布、checkpoint同梱の可否はライセンス確認が必要。

SAM3を試す場合は、別ブランチ・別venv・別レポートで検証する。

## モデル重みの管理

SAM checkpointはリポジトリにコミットしない。

以下は `.gitignore` で除外する。

- `checkpoints/`
- `*.pth`
- `*.pt`
- `*.onnx`
- `*.engine`
- `projects/*/cache/sam_masks/`
- `projects/*/runs/*/cache/sam_masks/`

モデル重みは、ユーザーがMeta公式GitHubや公式案内に従って各自でダウンロードする。実験スクリプトでは `--sam-checkpoint` でローカルのcheckpointパスを指定する。

## 実験スクリプト

```powershell
python experiment_sam_mask.py --project projects/test-001 --run-name botsort_strict --frame 100 --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth
```

`--run-name` はoptional。指定した場合は `projects/<name>/runs/<run-name>/` 配下の `all_tracks.csv` を使い、結果も同じrun配下に出力する。指定しない場合はproject直下の `cache/` と `outputs/` を使う。

出力:

- `outputs/sam_mask_preview.png`
- `cache/sam_mask_features.csv`
- `cache/sam_mask_report.json`

## 評価観点

- `mask_available` が十分な割合でtrueになるか
- `mask_person_ratio` が極端に小さすぎないか、大きすぎないか
- `bbox_dominant_hsv` と `mask_dominant_hsv` の差が芝背景除外として妥当か
- 緑ユニフォームで `mask_color_hist` が芝に引っ張られすぎないか
- referee候補で上半身色が見やすくなるか
- 処理時間とVRAM使用量がRTX 3090で現実的か

## 本体統合判断

本体へ統合するかは、以下を確認してから判断する。

1. 少なくとも複数試合・複数ユニフォーム色でmask品質を確認する
2. SAMなし/ありでteam分類とreferee分類のサンプル正解率を比較する
3. run管理で処理時間と出力品質を比較する
4. SAM optional依存のまま維持できる設計にする
5. checkpointを同梱しない配布方式を確認する
