---
name: one-issue-one-pr
description: >-
  GitHub issue の対応・修正や、複数の issue／タスクからブランチと PR を作る際に使う。
  1 issue = 1 ブランチ = 1 PR を守り、並行作業、依存するスタック PR、調査だけの依頼を扱う。
  このスキル自体はコミット・push・PR 作成を許可しない。
---

# 1 issue = 1 ブランチ = 1 PR

複数の issue・タスクをまとめて依頼されても、issue ごとに専用ブランチを切り、PR を1件ずつ作る。無関係な issue の変更を同じ PR に入れない。レビュー単位を小さくし、issue 単位で追跡・マージ・revert・再作業ができるようにするため。

## issue ごとの手順

1. 作業開始時・再開時は `git fetch origin` を実行し、`git symbolic-ref --short refs/remotes/origin/HEAD` でデフォルトブランチを確認する。`git rev-list --left-right --count HEAD...origin/<デフォルトブランチ>` の右側が 0 でなければ、ユーザーに報告し、追従してから着手する。PR のベースが別に指定されている場合は、そのベースの最新状態も確認する。
2. 最新のデフォルトブランチ、または指定された作業ベースから issue 専用のブランチを切る。ブランチ名には issue 番号を1つだけ含める。例: `fix/issue-244-admin-free-seat-reset`。`fix/issues-244-246-247-251` のように番号を並べない。
3. その issue に必要な変更だけを扱う。コミットが許可されている場合は、その変更だけをコミットする。PR を作る場合は、最後のコミットメッセージに `Closes #<番号>` を1行入れる。必須の署名・attribution があれば、その前に置く。
4. プロジェクト所定の検証を通す。`lint` と `build` が定義されている npm プロジェクトでは `npm run lint` と `npm run build` を実行する。そうでなければ、そのリポジトリに定められたチェックを使う。このリポジトリでは `pytest` と `uv run ruff check .` が該当する。
5. PR 作成が許可されている場合は、PR 本文末尾に `Closes #<番号>` を1つだけ書く。必須の attribution があれば、その前に置く。
6. PR 作成直後に、Development 欄の issue との紐付けを API で確認する。`issue-pr-independent-agents` が利用できる場合は「issue との紐付け」に従う。利用できない場合は `gh pr view <PR番号> --json closingIssuesReferences` で対象 issue を確認する。紐付いていなければ PR のベースを確認し、必要な手動リンクを行って再確認する。確認できなければ、キーワードを書いたことだけで紐付け済みとせず、未確認と報告する。
7. 次の issue は、直前の issue のブランチではなく、元の作業ベースから切り直す。前の issue の変更を引き継がないため。

## 独立した issue を並行で進める場合

`EnterWorktree` などを使い、ブランチごとに独立した git worktree を用意する。1つの作業ツリーで複数の issue を同時に扱わない。

## 依存する issue（スタック PR）

親 PR が未マージで、子 issue が親の変更に依存する場合は、親ブランチから子ブランチを切り、子 PR のベースを親ブランチにしてよい。PR はここでも issue ごとに分ける。

- 子 PR 本文の冒頭に `依存PR: #<親PR番号>` と書く。
- 親 PR のマージ直後に `gh pr list --base <親ブランチ> --state open` で子 PR を探し、`gh pr edit <子PR番号> --base dev` で本来のベースへ戻す（通常ベースが `dev` 以外ならそのブランチを指定する）。親ブランチがマージ後に削除されない設定（`delete_branch_on_merge=false`）では、子 PR のベースは自動で戻らない。
- 親ブランチをベースにした子 PR をマージする前は、`gh pr view <親PR番号> --json state` で親の状態を確認する。親がマージ済みなら、先に子 PR のベースを付け替え、差分が子 issue の変更だけであることを確認する。子ブランチに `dev` を取り込んでも PR のベースは変わらない。
- 付け替え後の差分確認や、機能が本来のベースに届いているかの調査には、利用できる場合は `issue-pr-independent-agents` の「スタック PR」節を参照する。

## 例外・調査のみ

- 複数の issue を1つの PR にまとめられるのは、同じコードに依存して分割すると片方が壊れる場合、またはユーザーが明示的に「まとめて1つの PR で」と指示した場合に限る。どちらの場合も、まとめる前にユーザーに確認する。
- 「すでに解消しているか確認して」など調査だけの依頼では、修正が不要ならブランチも PR も作らず、結果だけ報告する。修正が必要と判明した場合は、修正に着手するときに専用ブランチを切る。調査の依頼だけを、修正や PR 作成の許可とは見なさない。

## 関連スキル

以下は利用できる場合に参照する。

- `issue-pr-independent-agents`: worktree の最新追従、issue の紐付け、スタック PR のベース付け替え・マージ前確認・到達確認。
- `github-sub-issue-linking`: 親 issue から子 issue を切り出したら、本文の `親: #<番号>` だけで済ませず、GitHub のサブ issue 機能で紐付ける。
- `no-auto-commit`: 許可なくコミットや PR 作成をしない。本スキルは許可された作業の分け方を定める。
- `ui-rough-draft`: 画面構成に事前合意が要る場合は、親 issue の下にラフ用サブ issue を作り、合意後に実装用サブ issue を切る。実装用サブ issue は本スキルに従う。
