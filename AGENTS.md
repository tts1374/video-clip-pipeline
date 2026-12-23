# AGENTS.md

個人用の YouTube 切り抜き自動化パイプライン（`video-clip-pipeline`）を、軽量フローと最小差分で安全に開発するための基準です。

## 進め方

- 指定 Issue・要件をスコープ境界にし、目的外のリファクタや過剰な抽象化を混ぜない。
- 仕様・契約・外部連携（Google Sheets / Drive / Pi / Colab）の挙動が変わる未確定点だけ人間に確認する。
- 結果は日本語で、変更内容・検証コマンドと結果・残る制約を簡潔に報告する。

## 構成と正本（SSOT）

- 全体像・運用手順: `README.md`
- Google Sheets キュー列定義（`キュー` A〜O 列）・ステータス遷移・バリデーション: `src/clip_pipeline/schema.py`
- マスク座標・4 スタイル字幕・出力比率（`16:9` / `9:16`）・効果音（SE）プリセット: `config/mask_presets.yaml`
- Gemini 定期タスク向け字幕校正ルール正本（Drive 同期対象）: `config/gemini_proofread_rules.md`
- 字幕変換・カット・SE・焼き込みコア: `src/clip_pipeline/{srt,ass,cuts,se,presets,render,render_cli,mask_preview,cli}.py`
- Raspberry Pi 取得ワーカー / Colab 実行制御: `src/clip_pipeline/{pi_worker,colab_worker,colab_job,runtime}.py`, `pi/poll_worker.py`
- Pi デプロイ・systemd 定義: `deploy/deploy_pi.ps1`, `deploy/systemd/*`

## 開発環境セットアップと必須検証

新規 worktree に `.venv` がない場合は、以下のいずれかで軽量テスト環境（`[dev]`）を作成する（GPU 依存 `[gpu]` はローカル文字起こし・`mask_preview` 実機確認時のみ必要）。

```powershell
# 推奨（uv が使える場合・高速）
uv venv .venv
uv pip install --python .venv -e ".[dev]"

# 標準 venv
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
```

変更時の必須検証（CI と同一）:

```powershell
.\.venv\Scripts\ruff.exe check src tests pi
.\.venv\Scripts\pytest.exe -q
```

- 字幕・カット・SE の FFmpeg 結合テスト（`test_ass_subtitles.py` / `test_cuts.py` / `test_se.py`）は `ffmpeg` / `ffprobe` が PATH にあれば自動実行される。FFmpeg フィルタ・焼き込みを変更した場合は `ffmpeg` あり環境での実行結果を確認し、スキップされた場合は明記する。
- 一時検証物・テスト出力・プレビュー PNG はリポジトリ直下の `tmp/`（Git 除外対象）へ隔離し、完了前に削除する。

## 保護領域・高リスク変更（慎重に扱う／独立レビュー対象）

以下の変更は既存運用や本番ワーカーへ直接影響するため、契約互換・失敗時の挙動・秘密情報マスクを必ず確認する。

- **Sheets スキーマ・ステータス遷移**: `src/clip_pipeline/schema.py`, `src/clip_pipeline/sheets.py`（既存シート列 A〜O や Gemini 定期タスクとの整合）
- **Pi 常駐ワーカー・Colab 実行・ロック・クリーンアップ**: `src/clip_pipeline/pi_worker.py`, `src/clip_pipeline/colab_worker.py`, `src/clip_pipeline/colab_job.py`, `pi/poll_worker.py`（ファイルロック、`rclone move` 後の削除安全性、Colab ランタイム解放、エラーメッセージからのトークン／URL 秘密マスク）
- **デプロイ・CI**: `deploy/deploy_pi.ps1`, `deploy/systemd/*`, `.github/workflows/*`
- **字幕・SE・校正ルール契約**: `config/mask_presets.yaml`, `config/gemini_proofread_rules.md`（同梱フォント `fonts/` の OFL ライセンス・スタイルタグ互換・`[se:...]` タグ互換）

## 安全境界と Git ルール

- **秘密情報・ローカル素材を絶対にコミット／ログ出力しない**: `.env`, `service_account.json`, `deploy/.env.deploy`, `rclone.conf`, `se/*`（`se/README.md` 除く）, 動画・音声・一時ファイル。
- **外部環境への実操作は明示許可なしで行わない**: Pi へのデプロイ（`deploy/deploy_pi.ps1`）、本番 Google Sheets の書き換え、Colab ランタイム起動は依頼・承認範囲外のとき実行しない。
- **Git 衛生**:
  - 既定ベースは `main`。作業前に `git status --short` と基点 SHA を確認し、他タスクの worktree・WIP・stash に触れない。
  - 文字コードは UTF-8（BOM なし）、改行は LF を維持する（Windows 環境で意図せず CRLF 化しない）。
  - `merge`・`force-push`・`deploy`・Issue 手動 close は明示許可なく行わない。
