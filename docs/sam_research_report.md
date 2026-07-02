# Segment Anything / SAM2 / SAM3 導入調査レポート

作成日: 2026-06-21

## 目的

現在のサッカー選手トラッキングMVPは、YOLO + BoT-SORT + target scoring + lost補間を中心に、固定カメラ1台の録画済みmp4から対象選手を追跡している。

現状の主な課題は以下。

- 画角が広いと選手が低解像度になり、人物検出とID維持が不安定になる
- 緑ユニフォームが芝と近く、色特徴が弱くなる
- bbox内に芝背景が多く入り、上半身/下半身の色ヒストグラムが汚れる
- 選手が重なるとBoT-SORT/ByteTrackのIDが飛ぶ
- レフリーや別選手に対象が飛ぶことがある

この改善策として、MetaのSegment Anything系モデルを「人物マスク生成」「色特徴抽出の改善」「重なり/lost区間の補助」「将来的なテキスト/例示プロンプトによる対象抽出」に使えるかを調査した。

## 参考URL

- SAM1 GitHub: https://github.com/facebookresearch/segment-anything
- SAM1 LICENSE: https://raw.githubusercontent.com/facebookresearch/segment-anything/main/LICENSE
- SAM2 GitHub: https://github.com/facebookresearch/sam2
- SAM2 LICENSE: https://raw.githubusercontent.com/facebookresearch/sam2/main/LICENSE
- SAM2 paper: https://arxiv.org/abs/2408.00714
- SAM3 GitHub: https://github.com/facebookresearch/sam3
- SAM3 README: https://raw.githubusercontent.com/facebookresearch/sam3/main/README.md
- SAM3 LICENSE: https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE
- SAM3 official page: https://ai.meta.com/research/sam3/
- SAM3 paper: https://arxiv.org/abs/2511.16719

## 比較表

| 項目 | SAM1 | SAM2 | SAM3 |
|---|---|---|---|
| 正式名称 | Segment Anything Model | Segment Anything Model 2 | Segment Anything Model 3 / Segment Anything with Concepts |
| 主対象 | 画像セグメンテーション | 画像 + 動画セグメンテーション | 画像 + 動画の概念ベース検出・セグメンテーション・追跡 |
| 動画対応 | なし。フレーム単位処理は可能 | あり。動画セッションとメモリを使う | あり。検出器 + トラッカー構成 |
| 主なプロンプト | 点、box、マスク、全自動マスク生成 | 点、box、マスク、動画上のインタラクティブ指定 | テキスト、box、点、マスク、画像例示、概念プロンプト |
| サッカー用途の強み | YOLO bboxから人物マスクを作り、芝背景を除外しやすい | 初期指定後の動画マスク伝播、重なり/lost区間補助に向く | 「player in green」「referee」など概念単位の抽出可能性がある |
| サッカー用途の弱み | 動画ID維持は別途必要。遠景の小さい人物には限界 | 重い。既存トラッカーとの同期設計が必要 | 新しく重い。Windows/配布/ライセンス確認コストが高い |
| 依存関係目安 | Python >= 3.8、PyTorch >= 1.7、torchvision >= 0.8 | PyTorch/CUDA環境、SAM2.1 checkpoint | Python >= 3.12、PyTorch >= 2.7、CUDA 12.6以上、checkpoint access |
| RTX 3090での現実性 | 現実的。ViT-B/L中心なら検証しやすい | 現実的。ただし全フレーム高解像度処理は重い | 検証は可能性あり。ただし848M parametersで高負荷。環境分離推奨 |
| Windows 11対応 | Python/PyTorchとしては可能。公式手順はLinux寄り | 可能性はあるが、一部依存やビルドは注意 | 公式要件がCUDA 12.6+など新しめ。Windowsでは特に検証コスト高 |
| ライセンス | Apache-2.0 | Apache-2.0中心。GitHub表示では一部BSD-3-Clauseもあり | SAM License。Apache-2.0ではない |
| 本プロジェクトでの優先度 | 高 | 高 | 低〜中。別ブランチ検証向き |

## 各モデルの概要

### SAM1

SAM1は画像向けのプロンプト可能なセグメンテーションモデル。公式READMEでは、点やboxなどの入力プロンプトから高品質な物体マスクを生成でき、画像内の全物体マスク生成にも使えると説明されている。

本プロジェクトでは、YOLOが出した人物bboxをSAM1のbox promptに渡し、bbox内部から人物部分だけのマスクを取り出す使い方が最も現実的。

期待できる改善:

- bbox内の芝背景を除外できる
- 上半身/下半身の色ヒストグラムを「人物マスク内だけ」で計算できる
- 緑ユニフォームでも芝画素の混入を減らせる
- referee / team分類の入力特徴が安定する

限界:

- SAM1自体は動画トラッカーではない
- 毎フレーム全候補にSAM1をかけると重い
- 遠景で人物が非常に小さい場合、マスク品質が落ちる可能性がある
- 重なった2選手を常に分離できるとは限らない

### SAM2

SAM2は画像と動画の両方を対象にしたSegment Anything系モデル。SAM1を動画へ拡張し、動画上のインタラクティブなプロンプトとメモリを使った追跡に対応する。

本プロジェクトでは、以下の2つの使い方が有効。

1. YOLO bboxから初期フレームの対象選手マスクを作る
2. lost区間や重なり区間だけ、SAM2の動画伝播で対象マスクを補助する

期待できる改善:

- 対象選手のマスクを時間方向に維持できる
- IDが飛びやすい重なり区間で、bbox追跡とは別の補助信号を持てる
- lost補間の前処理として「その区間だけSAM2で再推定」できる
- 全フレームではなく問題区間だけに使えば処理時間を抑えられる

限界:

- サッカーの遠景映像では、対象選手が小さすぎるとSAM2のマスク伝播も不安定になり得る
- 初期プロンプトが誤っていると、その誤りが伝播する
- 全候補・全フレームに適用すると処理が重い
- 既存のtracks_raw.csv / all_tracks.csv / runs構造と、SAM2の出力マスク/IDをどう同期するか設計が必要

### SAM3

SAM3は「Segment Anything with Concepts」として公開されている新しいモデル。公式READMEでは、画像・動画に対して、テキストや視覚プロンプトを使い、対象概念に合う全インスタンスの検出・セグメンテーション・追跡を行えると説明されている。

SAM3の大きな違いは、単に「クリックした物体を切る」だけでなく、短いテキストや例示画像で指定した概念に合う対象を網羅的に探せる点。

サッカー用途で魅力的な点:

- "player in green"、"referee"、"goalkeeper" などの概念指定を試せる可能性
- レフリー除外やチーム分類に直接効く可能性
- SAM3 READMEでは、近いテキストプロンプトを識別するpresence tokenや、detector-tracker分離構造が説明されており、ユニフォーム色による分類と相性がよい可能性がある
- 画像と動画の両方で、検出・セグメンテーション・追跡を一体的に扱える

ただし、2026-06-21時点では本プロジェクトの本流へすぐ統合するにはリスクがある。

- Python 3.12以上、PyTorch 2.7以上、CUDA 12.6以上など要件が新しい
- README上の例ではPyTorch 2.10 + CUDA 12.8 wheelを使う手順が示されている
- checkpointはHugging Face上でアクセス申請/認証が必要
- モデルは848M parametersと説明されており、RTX 3090でも処理時間・VRAM設計が必要
- ライセンスがApache-2.0ではなくSAM License
- アプリ配布や商用利用では、法務確認なしに同梱・再配布するべきではない

## 現在のシステムに組み込むならどこか

現在の処理を壊さず導入するなら、以下の順が安全。

### 1. player_identity.py の色特徴抽出前

現在はbboxを上半身/下半身に分けてHSVヒストグラムを計算している。ここに `person_mask` を追加し、マスク内画素だけで色特徴を計算する。

想定データ:

- `mask_area`
- `mask_iou_with_bbox`
- `upper_body_masked_hist`
- `lower_body_masked_hist`
- `dominant_colors_hsv_masked`
- `mask_quality_score`

効果:

- bbox内の芝背景を削れる
- 緑ユニフォームと芝の混在を減らせる
- referee / team分類の安定化が期待できる

### 2. role_classifier.py / team_classifier.py の入力改善

レフリー除外やチーム分類は、bbox全体の色ではなく、人物マスク内の上半身・下半身画素を使うべき。

特に以下の改善が見込める。

- 黒/蛍光色/水色/ピンクのレフリー判定が芝背景に引っ張られにくくなる
- team_a / team_b のHSVクラスタリングが安定する
- 緑ユニフォームでも「芝 + ユニフォーム」ではなく「人物部分のみ」を見るため、今よりましになる

ただし、緑ユニフォームが本当に芝と同色に近い場合、マスク化だけでは完全解決しない。背番号、ソックス色、パンツ色、時系列位置、ReID特徴との併用が必要。

### 3. run_tracker.py の候補スコアリング補助

各候補にSAM/SAM2マスク品質とマスクベース色類似度を追加し、`target_score` の一要素にする。

追加候補列:

- `mask_available`
- `mask_area`
- `mask_confidence`
- `masked_color_similarity`
- `mask_person_ratio`
- `sam_model`
- `sam_mode`

注意:

- SAMのスコアだけで対象選手を決めない
- ワープ防止ゲート、team filter、strict lockを優先する
- SAMは「候補の識別を補助する信号」として扱う

### 4. lost補間 / compare / debug出力

lost区間やID入れ替わりが起きた区間だけSAM2/SAM3を使う設計が実用的。

具体例:

- `interpolate_lost.py` の前処理として `recover_lost_with_sam2.py` を追加
- lost前後の有効bbox/マスクをプロンプトにする
- lost区間中の候補マスクを作り、all_tracks候補と照合する
- debug画像に `YOLO bbox`、`SAM mask`、`selected/rejected` を表示する

## bboxではなく人物マスクを使う効果

人物マスクを使う最大の利点は、bbox内に入る芝背景を色特徴から外せること。

現在のbboxベース特徴では、広角固定カメラで選手が小さいほど、bbox内の背景比率が大きくなる。特に足元や左右余白には芝が入りやすい。その結果、緑ユニフォームの選手は「ユニフォームが緑」なのか「bbox背景が芝」なのかを区別しづらい。

マスクベースにすると以下が可能。

- bbox内の人物画素だけを抽出
- 上半身/下半身の分割を人物領域内に限定
- 芝画素のHSVヒストグラム混入を削減
- チーム色・レフリー色の比較を安定化
- debugで「この候補はマスク品質が低い」と判断できる

ただし、以下の限界は残る。

- 低解像度で人物が数十px程度しかない場合、マスク境界の誤差が大きい
- 重なった選手のマスク分離は常に成功するわけではない
- 影、手足、ソックス、芝色の反射で色特徴はまだ揺れる
- 4K/60fps全フレーム全候補にSAMを適用すると処理時間が大きい

## 緑ユニフォーム問題への評価

SAM/SAM2導入で、緑ユニフォーム問題は「改善する可能性が高い」が「完全解決ではない」。

改善する理由:

- bbox内の芝背景を除外できる
- 上半身/下半身の色特徴が人物領域中心になる
- チーム分類のHSVクラスタが芝に寄りにくくなる

残る問題:

- ユニフォーム自体が芝と近いHSVの場合、マスク化しても色差が小さい
- 遠景で選手が低解像度だと、ユニフォーム領域の画素数が少ない
- 影や圧縮ノイズでHSVが変動する
- 同チーム選手間の個人識別には色だけでは不足

したがって、緑ユニフォーム対策は以下の組み合わせが必要。

- SAM/SAM2マスクで背景除去
- パンツ/ソックス色を別特徴として扱う
- bboxサイズ、位置、移動方向、速度ゲートを強く使う
- lost時は別人へ飛ばさずlostにする
- 必要に応じてReID特徴や手動補正を追加する

## レフリー除外・チーム分類への評価

SAM/SAM2のマスクは、現在のルールベース分類の入力品質を上げる用途に向く。

レフリー除外:

- 黒、蛍光黄色、ピンク、水色などの上半身色判定をマスク内だけで行える
- 芝背景が黒/緑方向に混ざる問題を減らせる
- REFEREE候補の誤判定をdebugで確認しやすくなる

チーム分類:

- team_a / team_b の初期クラスタリングをマスク内色で行える
- 対象選手のtarget_profileもマスクベースにできる
- color_similarityをbboxベースとmaskベースの両方で比較できる

ただし、SAM自体は「この人物が同一人物か」を保証するReIDモデルではない。チーム分類やレフリー除外には有効だが、同チーム内の個人識別には、位置・速度・方向・サイズ・履歴との統合が必要。

## Windows 11 / RTX 3090での実用性

### SAM1

Windows 11 + Python 3.11 + PyTorch CUDAで検証しやすい。現在のMVP環境に最も入れやすい。

推奨:

- まずは `vit_b` または軽量寄りモデルで検証
- YOLOで検出済みの対象候補bboxだけにSAMを適用
- 毎フレームではなく、Nフレーム間隔、lost前後、低confidence区間から始める

RTX 3090なら、オフライン解析用途では現実的。

### SAM2

RTX 3090なら検証価値は高い。動画対応があるため、現在のlost補間や重なり区間対策と相性がよい。

推奨:

- 全動画をSAM2で追うのではなく、問題区間だけ使う
- `runs/<run-name>/cache/sam2_masks/` のようにマスクキャッシュを保存
- `tracks_raw.csv` は変更せず、`tracks_sam_assisted.csv` や `tracks_interpolated.csv` に反映する

注意:

- Windowsでの依存ビルドやCUDA拡張が詰まる可能性がある
- まずは別venvまたは別ブランチで検証する

### SAM3

RTX 3090でも検証対象にはなるが、本格導入は慎重にすべき。

理由:

- Python 3.12以上、PyTorch 2.7以上、CUDA 12.6以上が前提
- 既存MVPはPython 3.11以上を想定しており、環境を分ける必要がある
- checkpoint accessがHugging Face認証前提
- 848M parametersで処理が重い
- SAM Licenseの確認が必要

推奨:

- 既存アプリ本体にはまだ入れない
- `feature/sam3-experiment` のような別ブランチで検証
- SAM3はコア依存にせず、外部実験スクリプトとして扱う
- 商用利用やアプリ配布前にライセンス確認を行う

## ライセンス整理

### SAM1

SAM1のGitHubとLICENSEはApache License 2.0。研究利用・商用利用・アプリ組み込みの自由度は比較的高い。

注意:

- Apache-2.0の著作権表示・ライセンス文書同梱・NOTICEが必要な場合の確認を行う
- SA-1B datasetは別途Research Licenseなので、データセットを使う場合は別扱い
- 学習済みcheckpointの配布方法も確認する

### SAM2

SAM2 READMEでは、model checkpoints、demo code、training codeはApache 2.0と説明されている。GitHubのライセンス表示ではApache-2.0と一部BSD-3-Clauseが含まれる。

注意:

- コード、checkpoint、demoフォント、cc_torch等の周辺依存を分けて確認する
- アプリ配布時は同梱する依存ライブラリのライセンス一覧を作る
- checkpointをアプリに同梱するか、ユーザーが別途ダウンロードする方式にするか検討する

### SAM3

SAM3はApache-2.0ではなく、SAM License。LICENSEには、SAM Materialsに対する限定ライセンス、再配布条件、法令・輸出規制・プライバシー法遵守、特定用途制限、サポートなし、保証なし、Metaによるライセンス変更可能性などが含まれる。

特に注意すべき点:

- 研究利用でも、成果公開時にはSAM Materialsの利用を明記する必要がある
- 配布時はSAM Licenseの条件で配布し、ライセンス文書を添付する必要がある
- Trade Controlや禁止用途に関する条項がある
- Metaはライセンスを変更できる条項を持つ
- Apache-2.0とは違い、企業アプリや商用配布では法務確認が必要
- checkpoint accessが認証/申請前提のため、アプリに同梱できるかは別途確認が必要

本プロジェクトでは、SAM3をすぐ本体依存にするべきではない。研究検証は可能だが、商用利用・アプリ配布・顧客提供を考える段階では、必ず最新LICENSEとHugging Faceモデル利用条件を確認する。

## 6/28撮影データが中止になった場合の代替検証案

実撮影が中止になっても、SAM導入可否はある程度検証できる。

### 既存動画での検証

手元に過去の試合映像がある場合、以下の条件を満たす短い区間を切り出す。

- 対象選手が小さく映る遠景
- 緑ユニフォームまたは芝と近い色のユニフォーム
- レフリーが近くを通る区間
- 選手が重なる区間
- 既存YOLO trackingでlostまたはID飛びが起きた区間

検証単位は30秒〜2分で十分。

### 公開動画での検証

YouTube等の公開サッカー映像は権利面に注意し、研究・ローカル検証の範囲に留める。公開動画を再配布したり、リポジトリに含めたりしない。

候補:

- YouTube上のアマチュア/育成年代の固定カメラ試合映像
- Wikimedia Commons等の利用条件が明確なスポーツ動画
- Roboflow UniverseやKaggle等の公開スポーツデータセット
- SoccerNetなどの研究用サッカー動画データセット

検証では動画そのものを保存・共有せず、以下だけを残す。

- フレーム番号
- 解析設定
- マスク品質指標
- track比較レポート
- 自作のdebug画像。ただし公開可否は元動画ライセンスに従う

### ダミー/合成検証

本番精度は測れないが、実装の入出力確認には使える。

- 既存のdummy動画生成を拡張し、緑背景 + 緑/白/黒の矩形人物を配置
- bbox内に背景が多く入るケースを作る
- SAMなし/ありの色ヒストグラム差を比較
- ただしSAMモデルの実力評価には不十分

## 検証指標

SAM導入の効果は、体感ではなく以下で比較する。

| 指標 | 内容 |
|---|---|
| mask_person_ratio | bbox面積に対する人物マスク面積の比率 |
| masked_color_similarity | マスク内色特徴でのtarget類似度 |
| bbox_color_similarity | 従来bboxベース色特徴でのtarget類似度 |
| role_accuracy_sample | 手動確認したレフリー/選手分類の正解率 |
| team_accuracy_sample | 手動確認したteam_a/team_b分類の正解率 |
| lost_frame_count | lostフレーム数 |
| id_switch_count_sample | 目視サンプルでのID入れ替わり回数 |
| tracking_success_rate | 追跡成功率 |
| processing_time_sec | 処理時間 |
| vram_usage_gb | GPUメモリ使用量 |

## 本プロジェクトでの推奨導入方針

### Phase 1: YOLO bbox → SAM/SAM2で人物マスク生成 → 色特徴抽出を改善

最初にやるべきは、SAM1またはSAM2 image predictorを使った人物マスク生成。

実装方針:

- YOLO/BoT-SORTの全候補bboxに対して、必要なフレームだけSAMを適用
- `src/core/segmentation.py` を追加
- `target_profile.json` にマスクベース特徴を追加
- `tracks_raw.csv` または別CSVに `mask_*` 列を追加
- debug_framesでbboxとmask overlayを確認

このPhaseはライセンス・環境・処理時間のリスクが比較的小さく、既存構造を壊しにくい。

### Phase 2: lost区間や重なり区間のみSAM2で補助

次に、SAM2の動画対応を使い、lostやID飛びが起きた区間だけ補助する。

実装方針:

- `interpolate_lost.py` の後処理候補としてSAM2補助を追加
- lost前後の有効bbox/マスクをプロンプトにする
- SAM2の出力を `tracks_sam_assisted.csv` または `tracks_interpolated.csv` に反映
- run管理で `--run-name sam2_lost_recovery` のように比較する

全動画をSAM2で追うより、問題区間だけ使う方がMVPとして現実的。

### Phase 3: SAM3を別ブランチで検証

SAM3は魅力的だが、まず別ブランチ・別環境で検証する。

検証項目:

- "soccer player" で全選手を取れるか
- "player in green" で緑チームを分けられるか
- "referee" でレフリー候補を取れるか
- 既存YOLO + target scoringよりID飛びが減るか
- RTX 3090で処理時間が許容できるか
- Windows 11で依存関係が安定するか

### Phase 4: SAM3ライセンス確認後、本格統合を判断

SAM3はSAM Licenseであり、Apache-2.0ではない。研究用検証と、アプリ配布・商用利用は分けて判断する。

本格統合前に確認すること:

- 最新のSAM License
- checkpointの利用条件
- Hugging Faceのモデルカード/利用条件
- アプリにcheckpointを同梱できるか
- ユーザーにダウンロードさせる方式にするか
- 商用利用・顧客納品・社外配布で問題がないか

## 結論

本プロジェクトにすぐ効果が出やすいのは、SAM1またはSAM2を「人物マスク生成器」として限定導入し、bboxベース色特徴をマスクベース色特徴に置き換えること。

最初からSAM3へ飛ぶより、まずは以下の順が安全。

1. SAM1/SAM2 image predictorでYOLO bbox内の人物マスクを作る
2. マスク内の上半身/下半身色特徴でtarget_profile、team分類、referee分類を改善する
3. lost/重なり区間だけSAM2動画補助を使う
4. SAM3は別ブランチで、テキスト/例示プロンプトによるチーム・レフリー抽出を検証する

つまり、短期的には「bboxを置き換える」のではなく「bbox候補をSAMマスクで精製する」のが最も現実的。別人へ飛ぶ問題に対しては、SAM単体で解決しようとせず、現在のstrict target lock、team filter、max jump gate、lost補間と組み合わせて使うべき。
