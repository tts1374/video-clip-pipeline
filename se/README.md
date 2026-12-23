# 効果音のセットアップ

利用条件を確認した音源を手元の `se/` に配置してください。音源は Git の除外対象です。公開リポジトリにはコミットしないでください。

| ローカル配置先 | 用途 | SRT タグ | 採用候補 | 初期音量 |
| --- | --- | --- | --- | --- |
| `se/pop.<ext>` | テロップ出現 | `[se:pop]` / `[se:ポップ]` | 効果音ラボ「カーソル移動1」 | `-18.0 dB` |
| `se/whoosh.<ext>` | カットの繋ぎ目（自動） | `[se:whoosh]` / `[se:シュッ]` | 効果音ラボ「パンチの素振り3」 | `-16.0 dB` |

拡張子は `.wav`、`.mp3`、`.m4a`、`.ogg`、`.flac` の順で自動検索します。私用の控えは Google Drive の `video-clip-pipeline/00_se/` に置き、素材名と配布ページを控えておくと再配置できます。Colab で使う場合は Pi 側の `se/` にも配置してください。通常の Pi デプロイ時にはローカルの `se/` にある対応形式の音源が同期されます。

候補の音源は効果音ラボの配布ページで試聴できます。[ボタン・システム音](https://soundeffect-lab.info/sound/button/)・[戦闘](https://soundeffect-lab.info/sound/battle/)

商用利用は無料で、YouTube での収益化が可能です。クレジット表記は任意です。素材単体や加工した素材の再配布、素材を使った楽曲の Content ID 登録、素材の AI 学習への利用は禁止されています。配布元から入手する際に最新の条件を確認してください。[効果音ラボの利用規約](https://soundeffect-lab.info/agreement/)

## 音量の最終確認

1. 試聴用の SRT に `[se:pop]` を入れ、会話とゲーム音を含む素材に対して、途中のカット区間を指定してローカルで焼き込みます。

   ```powershell
   clip-render --input .\tmp\sample.mp4 --srt .\tmp\sample.srt --cut "11.5-14.5" --codec libx264 --out-dir .\tmp\out
   ```

2. 普段の再生音量で会話・ゲーム音と聴き比べます。`pop` は `-16〜-22 dB`、`whoosh` は `-14〜-20 dB` を目安に `config/mask_presets.yaml` の各 `volume_db` を調整し、焼き直して確認します。
