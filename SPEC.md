# zotero-local-rag: current implementation specification

Status: active implementation contract as of 2026-07-27.  This document
supersedes historical plans where they conflict. Design evidence and rollout
records are tracked in `TASKS.md`. Local audit reports under `evaluations/` may
contain private Zotero identifiers and paths, so generated reports are not
versioned.

## Active data plane

The only supported search and ingestion plane is V3:

| component | active value |
|---|---|
| Chroma chunks | `zotero_paragraphs_v3` |
| manifest | `data/manifest_v3.json` |
| lexical index | `data/lexical_v3.sqlite3` |
| structured ingestion | `INGEST_STRUCTURED_V3_ENABLE=1` |
| hierarchical retrieval | `HIERARCHICAL_SEARCH_V2_ENABLE=1` |

An attachment is processed transactionally.  Canonical chunks retain source
locator, zone, extraction provenance, policy, and structure-node metadata.
The manifest, Chroma IDs, and FTS IDs must agree; pending/inflight state or an
unvalidated HNSW index fails the cutover gate. A live indexing lock blocks reads
of that same generation, and an explicitly unvalidated manifest continues to block them after a
failed writer has released its process lock; a partial clean-rebuild generation
must never become the active retrieval source.  Notes are searchable annotations
but are not canonical document structure.

FTS upserts replace exactly the supplied chunk IDs in one transaction. Since
FTS5 does not index equality on the UNINDEXED ID column, deletion must use
bounded ID sets rather than one whole-corpus scan per ID. Duplicate old rows
are removed, unrelated rows are preserved, and insertion failure rolls back
both deletion and insertion.

MCP and Citation Graph can use a separately published V3 search snapshot. It
contains Chroma, the lexical index, the structure database and the manifest,
and is pinned per query process by `data/search_snapshot.json`. Snapshot creation
holds the canonical writer lock and validates native queries and close/reopen
before publication. Reader paths and locks are separate from the indexing plane;
maintenance children must restore canonical paths instead of inheriting reader
paths. Invalid snapshot certificates fail closed, without falling back to a
possibly updating indexing plane. Initial pinning may preserve the current
query-ready corpus while outstanding PDFs remain explicitly unindexed; it does
not certify a full DB audit. Subsequent refresh requires the unchanged full DB
audit to pass, then publishes a new pointer and restarts query services. A failed
update or snapshot validation retains the previous search generation.
Management workflows keep audit-time publication so newly indexed body text is
available while summaries are being generated. After successful summary indexing,
`--publish-search` refreshes the search snapshot using the same audit report.
Standalone publication revalidates the audited inputs under the writer lock.
Publication directly after a successful or partially passing audit can reuse the
fresh certificate while retaining the same writer lock, checking its audit files
and canonical paths before copying. Both routes validate the new search copy and
apply the existing partial-publication allowlist when present.

Summary index reconciliation reuses a vector when its embedded text and model
fingerprint match. Changes limited to metadata update that metadata, and stale
IDs are removed within the requested scope. Entries without model fingerprints
are embedded once to record their provenance.

## Extraction and quality routing

EPUB and HTML use DOM-aware block extraction.  Structural boundaries, zones,
footnotes, and cross-file note links are retained.  Fixed-layout image EPUBs
are rendered to pages and return to their source EPUB spine locators after OCR.

PDF routing is evidence- and policy-based:

1. A reliable embedded text layer and compatible outline use PyMuPDF;
   long unstructured PDFs can use the AI outline fast path when explicitly
   enabled.
2. A scanned PDF without an OCR layer goes straight to Docling below 30 pages.
   At 30 pages or more it is deferred to the Mistral OCR Batch queue when the
   feature is explicitly enabled. A scanned PDF with an OCR layer is adopted only when
   the stage-2 quality gate accepts it; every other verdict follows the same
   30-page rule.
3. RapidOCR is not an ordinary PDF route (it remains available for fixed-layout
   EPUB and explicit re-OCR work). Mistral Batch deferral is non-canonical; a
   staged result is adopted only after deterministic quality checks and an
   explicit per-item commit.

The U0–U4 gates are implemented for new/reingested material: deterministic
defects are re-extracted, page-level OCR corruption can be repaired, known
corruption is opt-in searchable, and uncertain text remains searchable with
quality provenance.  U5 is an operational reingest decision, not an implicit
rewrite of existing sources.

Text language metadata recognizes Japanese, Chinese, English, and Thai. Thai
script detection uses Unicode block U+0E00–U+0E7F, while Zotero language hints
`th`, `tha`, `Thai`, `ไทย`, and `ภาษาไทย` take precedence. Paragraphs requiring
splitting use Thai sentence segmentation; an individual overlong Thai sentence
is divided at Thai word boundaries, and retrieval overlap remains word-aligned. Original internal whitespace,
including spaces in mixed Thai/English text, is retained.
This changes future extraction only; existing chunks are not rewritten
automatically.

## Summaries and LLM use

Document summaries are V3 node summaries built bottom-up (leaf, parent, item
root).  Inputs observe retrieval policy, source fingerprints, prompt versions,
and a bounded input scope.  Current summaries skip without an API call when
their source/prompt state is current.  Only accepted/candidate LLM summaries
are searchable in `zotero_paragraphs_v3__sum_node`; extractive summaries are
displayable fallbacks but never summary-index candidates.

Native summary-only calls retain their sentence-level evidence-verification
counts with the summary.  A result that passes the verifier is `accepted`; a
non-empty result with only partial verified coverage is `candidate`.  Both use
only the sentences that survived evidence verification, and Citation Insights
must distinguish verified, limited, and older summaries without verification
records.  Zero verified sentences and meta responses are not LLM summaries.

DeepSeek is the standard hosted summarization provider: `LLM_CHEAP` uses
`deepseek-v4-flash`; `LLM_STANDARD` and `LLM_REVIEW` use `deepseek-v4-pro`
unless an explicitly configured compatible provider overrides them.  Summary
workers may run concurrently by item because each item has an independent DB
transaction; rate limits and failed work are recorded in the artifact ledger.
LLM and OCR calls occur only when their feature is enabled and the corresponding
paid step is explicitly approved.

## Retrieval

Normal retrieval is hybrid vector plus FTS search, filtered by retrieval policy.
Hierarchical retrieval routes through eligible V3 node summaries and fuses
leaf-restricted, same-item, and global direct searches with RRF.  Direct global
search remains mandatory as the availability fallback if routing or the summary
collection is unavailable.  Returned results preserve source/provenance fields
for verification.

`search_mode="case"` remains a direct full-text/chunk retrieval strategy with
context; it does not depend on a generated case database.

External textual-resource discovery is a read-only proposal path, not an
ingestion path. It may query supported public catalogs and compare a candidate
with Zotero metadata, but it must not download source files, create Zotero
items, persist candidates, or update V3. Missing citation data is unknown rather
than negative evidence, and degree, venue, affiliation, and citation count are
not standalone quality gates. Any future import requires a separate explicit
user-approved operation.

Paragraph evidence results expose a path-free `evidence_reference` contract for
handoff to independent research-workspace systems. The contract identifies the
provider, schema version, Zotero item/attachment or note, chunk, human locator,
and quoted text; local filesystem paths are never part of the handoff.

## State, references, and retired features

`artifact_processing_status` and its event ledger are the authoritative process
state.  Valid artifact types are extraction, structure, summary, summary index,
references, and embeddings.  `pending`, `running`, `success`, `empty`,
`degraded`, `blocked`, `failed`, `stale`, and `excluded` remain distinct.

Citation/reference extraction, work identity, review queues, and GROBID
enrichment remain separate from ingestion commits.  GROBID is optional
review-only enrichment for qualifying English scholarly PDFs and never blocks
canonical indexing.

The structured-case generation/database/MCP/UI pipeline has been retired. Its
historical evaluation material (including Gold Case QA) is retained only as
evaluation evidence; it is not a production quality gate. V3 node summaries
and the V3 summary index are the only supported summary data plane. There is
no supported runtime rollback to a legacy collection, manifest, FTS, or summary
store; recovery uses a V3 backup or a clean rebuild from source files.


## ブラウザ管理画面の工程選択

- 工程をチェックして1ジョブとして実行する。既定は従来クイック実行のライブラリ差分、構造、監査、Citation更新。監査直前の差分再確認も保持する。
- 文書構造の前提はライブラリ差分。階層要約・Citation更新は単独選択できる。階層要約は実行時に既存本文・構造の監査とDB世代を検証する。選択依存の前提未選択の工程は未選択・無効として理由を表示する。依存関係と実行順はサーバーを正本とし、要求の順番には依存しない。
- 更新確認、OCR、ライブラリ、構造、監査、要約、Citationの順に選択工程を実施する。工程失敗時は後続を実行しない。任意コマンドを受け取らず、選択した工程IDと同意を履歴に保存する。
- ブラウザ操作の確認語入力は廃止する。課金の可能性がある工程には毎回未チェックの同意欄を表示し、同意チェック後に実行可能とする。APIでも厳密なbooleanの同意を検証する。CLIの既存確認方法は変更しない。


## 管理画面の簡易更新確認

通常の更新確認はZotero一括取得済み書誌を添付・ノート処理で共有し、原本stat・Zotero version・引用台帳を比較する。構造・要約は保存状態・欠落・失敗・要約の構造指紋をSQLで簡易確認し、全チャンク再構築と要約索引全件照合は行わない。簡易確認を監査合格や索引整合の証明として表示しない。従来の詳細照合はcheck_admin_update_status.py --detailedで選択でき、全DB監査の条件は変更しない。
ローカル照合結果の再利用はmanifest・DBとWAL・実装・保存設定・対象資料集合が同一の場合だけとし、照合中の入力変更時は再利用可能な署名を保存しない。工程選択欄は画面幅によらず実行順の縦1列リストとする。

## Zotero取り込みの書誌入力検証

- 外部候補の確認・取り込み準備・実書き込み直前で同じ入力検証を使用する。未知の欄名・型違い・資料種別により雑誌項目を落とす入力はエラーとし、Zoteroへ送らない。
- 確認と取り込み準備は実書き込み予定の親アイテムをzotero_previewとして返す。著者は文字列または明示的な姓名/単一名オブジェクトを受け、推測による姓名分割はしない。完全重複のみ整理する。language・extraを保存する。
- 手入力候補も同じ検証を通せば受け付ける。既存書誌を自動修復せず、metadataモードのSource URLリンク添付は維持する。具体的入力契約・検証手順はdeveloper/zotero-import.mdを参照。

## 原本PDFの紙面確認MCP

- get_source_pageは検索chunk_idまたは添付IDと1始まりPDFページ順から、原本紙面をMCP画像として返す読み取り専用ツール。任意ファイルパス・URLは受けず、Zotero添付のローカル原本のみ参照する。未同期時は対処法を示す。
- 範囲指定と時計回り回転を提供し、ページ順・PDFページラベル・総ページ数・範囲・画像署名を返す。PDFページラベルを印刷ノンブルと同一視しない。画像はメモリ内生成、長辺1800px・6MiB上限、永続キャッシュなし。有料OCR/LLMやDB更新を行わない。
- 読取り結果は原本確認の証拠でありOCR自動上書きではない。重大な崩れは既存の品質報告へ接続する。実装・制約・検証はdeveloper/source-page-tool.mdを参照。

## Mistral OCRの資料単位送信除外

- Zoteroの親資料または添付のno-mistral-ocrタグは、その添付のMistral OCR送信を禁止する。品質合格を意味せず、通常取込・検索・品質監査・階層要約の対象除外とは独立する。
- Batch準備で除外し、アップロード前・課金ジョブ作成前に最新タグを再照会する。直接OCRのrefetchも禁止し、照会失敗時は送信しない。保存結果の再利用と採用は送信を伴わないため許可する。送信済みジョブの取消は行わない。利用方法はdocs/daily-use.md、実装契約はdeveloper/mistral-send-policy.mdを参照。

## 外部OCR処理済みPDFの再OCR禁止

- 親資料またはPDF添付のocr-completeタグは、既存文字層の取込を許可し、全OCRエンジンによる再処理・自動Batch待機・明示再OCR経路を禁止する。no-mistral-ocrの意味はMistral送信禁止のまま維持する。
- 文字層抽出のTesseract fallbackも禁止し、空/欠落/品質不足の記録とsource coverage監査条件は維持する。Batch候補と最新タグの送信前検査にも適用する。利用方法はdocs/daily-use.md、契約詳細はdeveloper/mistral-send-policy.mdを参照。

## Citation Networkのコレクション選択

- コレクション一覧と所属資料はZotero Local APIからページング取得し、Zotero SQLiteを直接開かない。親コレクションの階層pathと空コレクションを返し、API障害は起動・通信設定の案内付き503とする。

## 公開前の世代照合と処理失敗の表示

- 検索世代の通常公開はwriter lock内で全DB監査のfingerprintを現世代へ再照合する。監査後の別writer更新は公開を拒否する。
- 原本の同期待ち判定と取込でHTML保存フォルダの解決を共用する。工程の子プロセス起動失敗は理由と対処をログへ残し、failedで後工程を止める。

## 部分監査の検索公開

- 全ライブラリ監査gateの合否条件は維持する。別のindexed_gateは、管理記録のみで本文0件のOCR待機添付とそのcoverage不足を分離でき、その他の全体不整合がない場合に作成する。余分な本文・説明できない欠落・索引内容不一致・HNSW未検証・inflight等は部分公開を許可しない。
- 部分集合は個別監査passedの資料だけとし、未索引OCR待機添付を持つ親資料と個別不合格資料を除く。原本/Zotero監査証跡とDB fingerprint照合は全件合格と同じく必須。旧報告・世代変更は公開を拒否する。
- 管理工程は安全な部分集合がある場合、Chroma/全文索引/構造DB/manifestの隔離検索コピーをその集合だけで作り、検索へ公開できる。元の索引DBは変更しない。画面には部分公開・利用可能件数・除外件数を表示し、全gateは不合格のまま。部分コピーのfingerprint検証または公開に失敗した場合、旧検索世代を保持する。異常終了した監査の部分報告は使用しない。
- 部分公開CLIは`--allow-partial-index`で明示する（`--allow-pending-ocr`は互換alias）。部分公開後も失敗資料の修復・再監査が必要。全gate合格時は全資料を含む通常世代へ切り替える。
- 要約の書込みは共通indexing lock下で検証から埋め込みまで実行し、索引作成との競合を拒否する。課金同意は維持する。

## 資料デバッグと編集履歴

管理画面から別ページ `/admin/debug/` を開き、管理対象PDFの品質・構造・抽出問題を一覧し、物理ページの紙面画像とcanonicalチャンクを比較する。全読取りは管理認証、保存・復元・反映は追加でsame-origin検査を要求する。原本はZotero Local APIで添付IDから解決し、任意パスは受け取らない。

下書きは本文修正・目次境界・原本文書hash・索引version・修正前の本文/目次とともに独立DBへ追記保存する。保存日時・保存者・版番号を残し、既存版の更新/削除APIを設けない。復元も新しい下書きとして記録する。楽観ロックで別画面の変更を拒否し、原本差替え/索引更新後の古い下書きは自動反映しない。

明示的な反映は固定管理jobとして共有writer lock内で実行し、既存監査gateと原本/索引/版の一致を検証する。書込み前に対象資料の本文・変更ベクトル・関連構造/状態・manifestの検証済み差分journalを1世代保存し、失敗時に補償復旧する。変更本文のみローカル再埋め込みし、構造/全文索引を整合させ、要約をstaleにする。全DB監査を後続実行し、検索公開は既存の全gate条件を維持する。有料OCR/LLMは呼ばず、原本は変更しない。強制再取込後の手動修正の自動再適用は行わず、履歴から人間が再確認する。

資料デバッグの作業領域はviewport固定とし、本文・目次・注/参考文献・差分・履歴はタブで切り替える。PDFは初期に縦横とも全体を収め、倍率/幅指定時のはみ出しはviewer内だけでスクロールする。ページ送りは左右端のoverlay矢印・物理ページ入力・入力欄を除く左右キーで行う。保存とPDF操作は常時画面内に置く。

画面上は「目次・見出し構造」と呼び、「ここを節の開始位置にする」は本文欄のカーソル/選択先頭を指定する。チャンク途中の位置はUnicode文字単位のoffsetと指定時本文で保持し、本文変更時は再指定を要求する。同一チャンク内の複数見出しはoffset順に許可し、重複/逆順/範囲外/空チャンクとなる分割を拒否する。分割前後の文字列連結は完全一致させ、前半は元ID、後半は自然順を保つ新IDを使う。下書き/差分へ分割プレビューを表示し、DB反映時だけ変更箇所をローカル再埋め込みしてFTS/構造も更新する。履歴の復元は同じ分割元の連続チャンクに限定し、後続再分割/欠損は拒否する。復旧journalに追加ID/削除ID/変更前vectorを含め、失敗時は追加行の削除・削除行の再挿入も補償する。目次は紙面の目次ページの有無に依存せず、見出し名・階層・開始物理ページ・任意のページ内anchorを直接編集する。ページ内anchorの候補には空白を整えた本文先頭160文字を表示し、選択中の書き出しも別途表示する。ページ指定は既存チャンクへ解決し、未抽出の位置は下書きのみ許可、反映前に拒否する。注/参考文献は本文とZONE_POLICIESの分類をページ範囲またはチャンク単位で修正できる。分類の前後も履歴に保持する。明示分類と既存構造保護検査が不一致なら書込み前に拒否し、黙って分類を変えない。参考文献/注に関係する本文・実効分類の変更はreferencesをstale、Citation Networkをpendingへ戻し、同状態もjournalで復旧できるようにする。外部再処理は自動起動しない。

資料デバッグの構造からの再チャンク化は、page/para/part由来を検証し、既存の生成処理を再現して全partが一致する場合だけ元段落を復元する。生成overlap以外の反復は削除しない。手動見出しを復元本文へ付与してから、既存の言語別チャンク化/短片結合を節・分類・ページ境界内で実行する。短片除外は無効にし、由来不明/矛盾したoverlap校訂/分類混在は要確認として反映を拒否する。既存本文の埋め込み方式とFTSの照合基準は維持する。

保存前previewは認証/Origin/原本・索引versionを照合する読取り専用APIとし、表示は先頭200件と全体件数/hashを返す。rechunk付き新revisionは前後レイアウトとplan hashを既存2MiB上限内で保存し、反映時に同じ計画を再現できなければ停止する。生成方式versionとsource/layout hashをmetadataへ記録する。旧版は保持して再保存を要求し、未解決の再編案も理由付き下書きとして保存できる。レイアウト復元は履歴由来の対象だけを許可し、通常リクエストで任意のレイアウトを受けない。source SHA、layout hash、ID一意性、添付集合を検査し、復元も新revisionを作る。異なるlayout_generationへ古い本文履歴を直接重ねない。参考文献/図版等の分類校訂は別に確認し、自動修復としない。

目次の階層は数値入力せず、アウトラインの字下げとTab/Shift+Tabまたは左右ボタンで変更する。子見出しも同じ差分で移動し、先頭の字下げ・階層飛越・8段超過は拒否する。Tabの階層操作は見出し名入力中だけに限定し、Escで開始位置欄へ移動できる。ページ番号・倍率・範囲指定は数値spinboxを使用せず、ホイールで値を変えずに通常のスクロールを維持する。

目次の追加は一覧の先頭・各見出し間・末尾の挿入位置で行う。挿入位置はhover/focusで「＋」を表示し、タッチでは常時表示する。操作後は指定位置に追加して見出し名へフォーカスする。挿入欄は目次の行indexに含めず、編集と階層操作を既存の行へ正確に対応させる。保存時に目次を自動で並べ替えず、本文順の整合は既存検査で要求する。


資料デバッグの紙面は認証済み原本PDFをPDF.jsで直接表示し、文字層の選択/コピーを可能にする。
SDKと表示資産は固定版・hash・license付きで同梱し、外部ビューア/CDNへ資料を送らない。
同一文書handleを再利用して前後の紙面/チャンクを先読みする。描画とチャンクの保持は3ページまで、
canvasは各400万pixel以下とし、資料切替えで破棄する。旧描画の完了で新ページを上書きしない。
PDFはGET/HEAD/single byte Rangeに対応し、原本とSQLite/WAL/manifest世代を検査する。
原本差替え・索引更新中・索引時source fingerprintとの不一致は旧チャンクと混在させず拒否する。
表示キャッシュを保存/反映の根拠にせず、その時点の完全な原本/索引/下書き版検証を維持する。
PDFの文字層は書き換えず、画像のみのPDFへの追加OCRも行わない。


Source verification with only attributable lost-page failures remains a failed full audit,
but may proceed to the completeness audit to determine a partial publication scope.
Source-failed attachments must resolve to unique item owners; every such item is
excluded from body, summary, lexical, and relation search copies. The failed source
report and exact exclusion set are bound by SHA256 and revalidated only for partial
use. Global, unknown, ambiguous, stale, or changed audit evidence blocks publication.

Routine DB audits may reuse per-page source character counts from their preceding
source report only after checking the PDF's current SHA256 and measurement
implementation and parser version. The audit compares against live indexed text
and checks all index invariants on every run. The source audit reads only the
required body and metadata keys in one SQLite scan, retaining rows without
metadata so orphan detection remains complete. A fresh-source run recalculates all
PDF page counts. Limited checks do not seed the full-audit cache. The original
PDF must be readable and remain unchanged during measurement or cache lookup.


Normal library updates resume existing OCR Batch results before indexing:
status retrieval, collection, and adoption of quality-passing results send no new
OCR job and force hosted extraction/LLM features off during adoption. Paid OCR
submission/retry remains a separate explicit action. A rejected completed result
is not counted as a new queue entry and cannot cause repeated paid submission.
A changed Batch identity during adoption must not be marked as applied.

Batch failures remain immutable history. Admin status separates unresolved
issues from resolved history only when an audited published snapshot includes
the attachment with ocr-complete policy, the live and published source signatures,
mtime, size and pipeline identity agree, and the current file stat still matches.
A tag alone, unpublished extraction or an unaudited initial snapshot is insufficient.
Resolved history must not recommend paid resubmission; this display classification
never changes audit criteria, Batch reports or the paid-retry review guard.
Processing and maintenance views do not render resolved Batch notices. A collected
Batch with no unresolved issues or pending adoption is omitted from current metrics;
active, unresolved and adoption-pending Batches remain visible. Historical records
and the resolved_issues API field are retained.
