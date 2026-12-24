# video-clip-pipeline

YouTube 切り抜き動画の取得・文字起こし・字幕校正・焼き込み出力を一貫管理する自動化パイプラインのモノレポです。

## 全体アーキテクチャ

1. **管理キュー（Google スプレッドシート `動画切り抜き管理表`）**
   - `キュー` タブ（A〜R 列）でリクエスト・カット区間・2分割区間・テロップ文言・YouTube 投稿用動画タイトル・ステータスを一元管理
   - `用語辞書` タブ（A 列: 正表記）で Whisper の `initial_prompt` 用語を管理
2. **取得ワーカー（Raspberry Pi / `systemd timer` 5分おき）**
   - `src/clip_pipeline/pi_worker.py`（エントリーポイント `pi/poll_worker.py`）
   - `未処理` → `DL中` → `DL完了`（パターン A: 部分 DL ＋ 軽量 MP3 音声抽出）または `区間抽出待ち`（パターン B: 日本語 VTT 字幕取得）
   - 外付け USB メモリ（`/mnt/usb_work/work`）で一時処理し、`rclone move` で `01_raw/{clip_id}_raw.mp4` と `02_srt/{clip_id}_audio.mp3` へ転送後ローカル自動削除
3. **文字起こし・一次校正・焼き込み**
   - Gemini 定期タスクは `DL完了` の行を対象に、Drive 上の `02_srt/{clip_id}_audio.mp3` と `用語辞書` から字幕ドラフトを作成します。ドラフトの確認と承認後に `{clip_id}_checked.srt` を保存し、字幕ファイル名をシートに記入して `焼き込み待ち` に更新します。
   - 焼き込みは Pi のタイマーから Colab を起動し、既定で High-RAM CPU ランタイム（8 vCPU）を使って `焼き込み待ち` のジョブを処理
   - 開発・検証・フォールバック用のローカル GPU CLI（RTX 4060 Ti 8GB 対応）: `clip-gpu` / `clip-transcribe` / `clip-render`
   - 現行 Colab ノートブック（フォールバック用）: `colab/clip_pipeline_prod.ipynb`
   - 共通ロジック: `src/clip_pipeline/{schema,sheets,presets,srt,ass,cuts,se,render,runtime,transcribe,render_cli,mask_preview,cli}.py`

## ディレクトリ構成

```text
video-clip-pipeline/
├── config/
│   ├── mask_presets.yaml          # マスク座標（IIDX/DDR等）と 4 スタイル字幕定義
│   └── gemini_proofread_rules.md  # Gemini 定期タスク用ルール正本（Drive 直下へ同期）
├── fonts/                         # 同梱 Google Fonts (OFL, 4書体 .ttf)
├── licenses/fonts/                # 同梱フォントの OFL ライセンス文書
├── se/                            # ローカルで用意する効果音
├── src/clip_pipeline/
│   ├── schema.py                  # シート列・ステータス定数・バリデーション（単一ソース）
│   ├── sheets.py                  # gspread 共通ラッパー
│   ├── presets.py                 # mask_presets.yaml ローダー
│   ├── srt.py                     # SRT フォーマット生成
│   ├── ass.py                     # タグ付き SRT → 4 スタイル ASS 変換・句読点正規化
│   ├── cuts.py                    # カット区間パース・残存区間算出・字幕時刻自動シフト
│   ├── render.py                  # ffmpeg 焼き込み・ぼかし・カット結合・比率変換コマンド生成
│   └── pi_worker.py               # Raspberry Pi ポーリングワーカー本体
├── pi/
│   └── poll_worker.py             # Pi の systemd から呼ばれる互換エントリーポイント
├── colab/
│   └── clip_pipeline_prod.ipynb   # 現行 Colab 本番ノートブック（Drive から取り込み）
├── deploy/
│   ├── systemd/                   # Pi 用 service / timer / install スクリプト
│   └── deploy_pi.ps1              # ローカル → Pi への反映スクリプト
└── tests/                         # ユニットテスト
```

## ステータス遷移

- Gemini 運用では `未処理` → `DL中` → `DL完了` → ドラフト確認・承認 → `焼き込み待ち` → `完了` の順に進みます。
- 字幕取得ルートのダウンロード後は `区間抽出待ち` になります。ローカル GPU CLI と Colab ノートブックの文字起こしでは `DL完了` から `文字起こし済` に更新します。処理に失敗した場合は `エラー` になります。

## ローカル開発・テスト

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,gpu]"
pytest
```

## ローカル GPU CLI（RTX 4060 Ti）での実行

`.env` に `SPREADSHEET_ID` と `SERVICE_ACCOUNT_JSON` を設定します。`PIPELINE_BASE_DIR` は素材と成果物の保存先で、未設定時はホームディレクトリの `video-clip-pipeline` を使います。Windows では `pip install -e ".[gpu]"` により CUDA 12 の cuBLAS / cuDNN DLL も `.venv` 内に導入され、実行時に自動登録されます。字幕焼き込みはリポジトリ同梱の 4 書体（`fonts/`、OFL）と `ass` フィルタ（`fontsdir` 指定）を使用するため、ローカル・Colab 間で追加フォント導入なしに同一の見た目で出力されます。`.srt` 先頭の `[叫び]` / `[小声]` / `[強調]` タグでスタイルを切り替えられ、タグなしの既存 `.srt` もそのまま利用できます。

`.srt` の字幕先頭に `[se:pop]`（`[se:ポップ]`）や `[se:whoosh]`（`[se:シュッ]`）を付けると、そのキューの開始時刻に効果音が鳴ります。スタイルタグとの併用や、タグだけのキューも使えます。既存の `.srt` に廃止されたタグがある場合は、焼き込み前にタグを削除するか付け替えてください。音源は [`se/`](se/README.md) に配置し、ローカルでは `--se-dir` で場所を変更できます。

冒頭テロップはカット後の 0.3 秒から表示され、同じ時刻に `pop` が鳴ります。設定で `sound_effects.auto_intro_pop: false` にすると自動 `pop` を停止できます。O 列または `--cut` で指定したカット境界への `whoosh` 自動挿入は既定で無効です。`sound_effects.auto_cut_whoosh: true` で有効にした場合、繋ぎ目の前後 100 ms 以内に手動 `whoosh` があれば手動指定を優先します。自動用の音源がなければ警告して焼き込みを続けます。手動タグには対応する音源が必要です。ローカルの `--no-se` は手動・自動の両方を無効にします。

### 冒頭テロップ・常時タイトル・動画タイトル

`キュー` の P 列（冒頭テロップ）と Q 列（常時タイトル）に承認済みの文言を入力します。空欄や欠損列は表示を省略します。単発焼き込みでは `--intro-text "冒頭の文言" --title-text "常時表示する文言"` で指定できます。

冒頭テロップはカット後の 0.3〜4.3 秒に表示します。`16:9` で両方を指定すると、冒頭テロップ終了後に常時タイトルへ切り替わります。`9:16` では、常時タイトルを開始時から最後まで上帯に枠なしで表示し、枠付き冒頭テロップを開始時のレイアウトに合わせて映像内に重ねます。配色・配置・時間は `config/mask_presets.yaml` で設定できます。

L 列（公開テキスト）には、承認済みの YouTube 投稿用動画タイトルを入力します。使用しない場合や未確定のまま見送る場合は、空欄または既存値を維持します。文言の作成・確認手順は [Gemini 校正ルール](config/gemini_proofread_rules.md) を参照してください。

効果音の既定音量は `pop` が `-4.0 dB`、`whoosh` が `-10.0 dB` です。`config/mask_presets.yaml` の各プリセットの `volume_db` で調整できます。

Colab 焼き込みでは、Pi が自動挿入分も含めてクリップで使う音源をジョブに同梱します。Pi で素材尺を取得できない場合は候補を同梱し、Colab が焼き込み時に実際の繋ぎ目を判定します。ローカルの `--dry-run` でも素材尺が未確定のため、コマンドに自動効果音の候補が含まれることがあります。

### 9:16 縦ショートの2分割区間

`9:16`（1080×1920）は、ぼかし背景の中央に選曲・リザルト画面を全体フィットで表示します。G 列の `IIDX` では `config/mask_presets.yaml` の実測座標でゲーム画面を切り出します。2分割時は譜面を上段、手元カメラを下段に配置します。

シートで使う場合は R1 に `2分割区間` を追加し、プレー区間を `00:05-00:30, 00:35-00:48` のように元素材（O 列のカット前）の時刻で記入します。`all` または `00:00-end` で全編を2分割にできます。焼き込み時に O 列の削除分を反映し、残った区間だけを2分割にします。R 列が空欄・未追加の場合や、2分割用の座標がないゲームでは全体フィットになります。

ローカルの `clip-render` / `clip-gpu render` では `--split-ranges "00:05-00:30"` で指定できます。シート焼き込み時は CLI が R 列に優先し、`--split-ranges=` で全体フィットを指定できます。

```powershell
# キューの現状確認
clip-gpu status

# DL完了 の行を一括文字起こし (DL完了 -> 文字起こし済)
clip-transcribe --dry-run
clip-transcribe

# 焼き込み待ち の行を一括焼き込み・ぼかし・比率変換 (焼き込み待ち -> 完了)
clip-render --dry-run
clip-render

# 文字起こし → 焼き込みをまとめて実行
clip-gpu run

# 特定の clip_id だけ再実行（ステータス不問で強制）
clip-transcribe --clip-id test_001 --force
clip-render --clip-id test_001 --force

# シート非接続の単発ファイル処理（--cut で間延び区間カット＋字幕時刻自動シフトも指定可）
clip-transcribe --input .\sample.mp4 --output .\sample.srt
clip-render --input .\sample.mp4 --srt .\sample.srt --aspect 16:9 --mask IIDX --out-dir .\out
clip-render --input .\sample.mp4 --srt .\sample.srt --aspect 16:9 --mask IIDX --cut "00:11.5-00:14.5, 00:17.7-00:21.3" --out-dir .\out

# マスク座標の目視確認 PNG 出力（Colab セル 2 相当）
clip-gpu preview-mask test_001_raw.mp4 --timestamp 00:00:10 --mask IIDX
```

## Raspberry Pi へのデプロイ

Pi 上のワーカーディレクトリに `.venv`、`.env`、`service_account.json` を準備します。Windows の PowerShell 7 で `deploy/.env.deploy.example` を `deploy/.env.deploy` にコピーし、接続先 `PI_HOST`、秘密鍵のローカルパス `PI_SSH_KEY`、Pi 上の絶対パス `PI_REMOTE_DIR` を引用符なしの `KEY=VALUE` 形式で設定します。値は項目ごとにコマンド引数（`-PiHost`、`-SshKey`、`-RemoteDir`）、環境変数（`PI_HOST`、`PI_SSH_KEY`、`PI_REMOTE_DIR`）、設定ファイルの順で採用されます。

```powershell
.\deploy\deploy_pi.ps1
```

初回のタイマー登録は、デプロイ後に Pi 上で行います。

```bash
cd ~/video-clip-worker  # PI_REMOTE_DIR に指定したディレクトリへ移動
bash systemd/install_systemd.sh
```

インストーラーは実行ユーザー（`sudo` 経由なら呼び出し元）のアカウントと主グループ、`systemd/` の親ディレクトリでサービス定義を生成します。変更する場合は `PI_USER`、`PI_GROUP`、`WORKER_DIR` を環境変数で指定します。`.env`、`service_account.json`、`deploy/.env.deploy` は Git の除外対象です。

### Pi の Colab ワーカー

Pi の `.venv` に `google-colab-cli==0.8.1` を導入し、タイマーと同じユーザーで Colab の計算ユニットを持つ Google アカウントを承認します。`gcloud` の場所は Pi のインストール先に合わせます。表示された URL を手元のブラウザで開き、発行されたコードを端末に直接入力します。

```bash
cd ~/video-clip-worker
export CLOUDSDK_CONFIG="$HOME/.config/video-clip-colab"
unset GOOGLE_APPLICATION_CREDENTIALS
umask 077
~/.local/share/clip-pipeline-tools/google-cloud-sdk/bin/gcloud auth application-default login \
  --no-launch-browser --disable-quota-project \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
.venv/bin/colab --auth adc sessions
.venv/bin/python poll_worker.py --colab --dry-run
```

既存のタイマーで有効にするには、Pi の作業ディレクトリで `touch colab.enabled` を実行します。有効化前の単発実行は `.venv/bin/python poll_worker.py --colab` で行います。自動起動は `colab.enabled` を削除すると停止します。

- ポーリングはシートの行順で一回につき一件を処理します。`焼き込み待ち` には既定で High-RAM CPU ランタイム（8 vCPU）を割り当てます。標準 CPU を使う場合は Pi の `.env` で `COLAB_RENDER_HIGH_MEM=false` を設定します。GPU が必要な場合は `COLAB_RENDER_GPU=T4` を設定でき、High-RAM も指定する場合は `COLAB_RENDER_HIGH_MEM=true` を設定します。`DL完了` の文字起こし・一次校正は `02_srt/{clip_id}_audio.mp3` を使って Gemini 定期タスクが担当します。Pi のファイルロックを取得できなかった場合はスキップします。
- Pi が rclone と Sheets を使い、Colab にはコードと素材・字幕を一時転送します。rclone の素材フォルダーと同じ階層にある `02_srt` と `03_output` に成果物を保存してから、シートを更新します。
- 字幕焼き込みは同梱フォント（`fonts/*.ttf`）と ASS 変換を使います。Colab 標準の FFmpeg では `libx264` でエンコードするため、CPU ランタイムを使うと T4 の計算ユニットを節約できます。T4 でエンコードが速くなるのは、NVENC 対応のカスタム FFmpeg を導入して `h264_nvenc` を利用できる場合です。
- 処理・転送後にランタイムを解放します。異常終了で残ったセッションは次のポーリングで先に解放を試みます。処理失敗時はシートのエラー詳細を確認し、原因を解消して元の待機ステータスに戻すと再実行します。
