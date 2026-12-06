# CrewAI実践入門 — 事業企画評価CLIを作る

WindowsのPowerShellとPython 3.12を使い、Ollamaの `qwen3:14b` で事業アイデアを評価するCLIを作ります。入力例は「AIを活用した家計簿アプリを開発したい」です。単一エージェントで接続を確かめ、事業分析担当から事業評価担当への引き継ぎを実装します。次に、同じCLIにローカルツール、Pydantic、Flowを順に追加します。

参照元は [CrewAI学習ツール作成相談](chatgpt-conversation://6b1446c0-8028-83ee-819d-22accb57ac72) です。教材では事業分析・評価の2役と `context=[analysis_task]` を引き継ぎ、接続確認と各段階の合格条件を加えました。外部調査をするまでは、分析・評価に含まれる市場や収益の見立ては検証前の仮説として扱います。

## 学習ロードマップ

PythonとOllamaの基本操作を知っている場合、演習・振り返りを含めて8〜12時間が目安です。インストール、モデルのダウンロード、推論の待ち時間は環境によって変わります。

| 段階 | 手を動かす内容 | 到達点 |
| --- | --- | --- |
| 1 | [環境構築](#environment)と[単一エージェント](#single) | OllamaとCrewAIの接続をそれぞれ確認できる |
| 2 | [2体の事業企画評価CLI](#crew) | Agent・Task・Crew・Processの役割を説明し、分析結果を引き継げる |
| 3 | [Tools](#tools) | 入力の型を指定したPython関数をエージェントから呼べる |
| 4 | [構造化出力](#structured)と[Guardrails・Memory](#quality) | 型と内容を検査し、タスク間の引き継ぎと記憶の違いを説明できる |
| 5 | [Flows](#flows)と[階層型実行](#hierarchical) | 条件分岐をPythonで実装し、Crew内の実行方式を選べる |
| 6 | [総合演習](#practice)と[AI_Companyへの応用](#application) | 品質と時間を比較し、役割分担が必要か判断できる |

<a id="environment"></a>
## 1. Windowsで環境を作る

### Pythonと依存関係

Python 3.12をインストールし、Windows版Ollamaを起動します。本教材はCrewAIのドキュメントが参照している版に合わせ、`1.15.50` を指定します。PyPIの同版は Python `>=3.10,<3.14` を対象としています。`ollama/` プロバイダーに必要なLiteLLMを追加するため、インストール名に `[litellm]` を付けます。[Python 3.12](https://docs.python.org/3.12/) · [CrewAIの配布情報](https://pypi.org/project/crewai/1.15.50/) · [CrewAIのLLM設定](https://docs.crewai.com/v1.15.50/en/concepts/llms) · [Ollama for Windows](https://docs.ollama.com/windows)

```powershell
New-Item -ItemType Directory crewai-learning
Set-Location crewai-learning
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe --version
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install 'crewai[litellm]==1.15.50'
& .\.venv\Scripts\python.exe -m pip check
```

`py` が見つからず、`python --version` が `Python 3.12.x` なら、仮想環境の作成に `python -m venv .venv` を使えます。以降のコマンドは `.venv` のPythonを直接呼ぶため、PowerShellで環境を有効化する操作は省けます。

再インストール用に、`requirements.txt` に `crewai[litellm]==1.15.50` を1行記録します。依存ライブラリまで照合したい場合は `& .\.venv\Scripts\python.exe -m pip freeze` の出力も記録します。Gitを使う場合の `.gitignore` には `.venv/`、`__pycache__/`、`.env`、`review.json` をそれぞれ1行ずつ追加します。

### Ollama単体で推論する

```powershell
ollama --version
ollama pull qwen3:14b
ollama list
Invoke-RestMethod http://localhost:11434/api/version
ollama run qwen3:14b '日本語で短い挨拶を1文だけ返してください。'
ollama ps
```

`ollama list` にタグがあり、APIがバージョンを返し、最後に挨拶が生成されれば接続準備は完了です。配布ページでモデルの容量を確認し、実行直後の `ollama ps` でCPU/GPUへの配置を確認します。14Bの応答が学習に使いにくいほど遅ければ、`ollama pull qwen3:4b` の後で `$env:CREWAI_OLLAMA_MODEL = 'qwen3:4b'` を設定できます。以降のサンプルはこの変数を読み、未設定時は14Bを使います。モデルを変えた比較結果は別に記録します。[qwen3:14b](https://ollama.com/library/qwen3:14b) · [qwen3:4b](https://ollama.com/library/qwen3:4b) · [Ollama CLI](https://docs.ollama.com/cli)

<a id="single"></a>
## 2. 単一エージェントを動かす

以下をUTF-8の `single.py` として保存します。短い固定入力で、Ollama単体の確認に続いてCrewAI経由の生成を確かめます。

```python
# single.py
import os

from crewai import LLM, Agent, Crew, Process, Task


def build_llm() -> LLM:
    model = os.getenv("CREWAI_OLLAMA_MODEL", "qwen3:14b")
    return LLM(
        model=f"ollama/{model}",
        base_url="http://localhost:11434",
        temperature=0.3,
        timeout=180,
    )


def main() -> None:
    analyst = Agent(
        role="事業分析担当",
        goal="検証可能な需要仮説を作る",
        backstory="顧客インタビューの企画を担当している。",
        llm=build_llm(),
        allow_delegation=False,
        max_iter=4,
    )
    task = Task(
        description="企画案『{idea}』から、想定顧客と需要仮説を1つずつ日本語で挙げてください。",
        expected_output="想定顧客と需要仮説を各1行。",
        agent=analyst,
    )
    crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential)
    result = crew.kickoff(inputs={"idea": "AI家計簿アプリ"})
    print(result.raw)


if __name__ == "__main__":
    main()
```

```powershell
& .\.venv\Scripts\python.exe single.py
```

完了の目安は、想定顧客と需要仮説を読み取れる返答が表示されることです。想定顧客に「支出の手入力が続かない利用者」、仮説に「入力の手間が減れば継続率が上がる」などが出ます。生成文は実行ごとに変わり得ます。

| 要素 | コードでの役割 |
| --- | --- |
| `LLM` | モデル名、接続先、生成の設定を持つ |
| `Agent` | `role`・`goal`・`backstory` で担当と視点を与える |
| `Task` | `description` に作業、`expected_output` に成果物の要件、`agent` に担当を指定する |
| `Crew` | エージェントとタスクをまとめ、`kickoff()` で実行する |
| `Process` | Crew内の実行方式を決める。`sequential` はタスク一覧の順に実行する |

`kickoff(inputs=...)` のキー `idea` が `description` の `{idea}` に入ります。`expected_output` はモデルへの指示です。型として検証する方法は第5章で扱います。[Agents](https://docs.crewai.com/v1.15.50/en/concepts/agents) · [Tasks](https://docs.crewai.com/v1.15.50/en/concepts/tasks) · [Crews](https://docs.crewai.com/v1.15.50/en/concepts/crews)

<a id="crew"></a>
## 3. 2体の事業企画評価CLIを作る

`single.py` と同じフォルダーに `main.py` を保存します。接続設定は `single.py` の `build_llm()` を使います。空入力のときはモデルを呼ばずに終了します。

```python
# main.py
from crewai import Agent, Crew, Process, Task

from single import build_llm


def build_crew() -> Crew:
    llm = build_llm()
    analyst = Agent(
        role="事業分析担当",
        goal="顧客と収益の仮説を具体化する",
        backstory="新規事業の企画と顧客課題の分析を担当している。",
        llm=llm,
        allow_delegation=False,
        max_iter=4,
    )
    reviewer = Agent(
        role="事業評価担当",
        goal="重要な不確実性を見つけて検証計画を提案する",
        backstory="限られた予算で事業の実現可能性を検証している。",
        llm=llm,
        allow_delegation=False,
        max_iter=4,
    )
    analysis_task = Task(
        description=(
            "事業案『{idea}』を日本語で分析してください。"
            "想定顧客、課題、需要仮説、収益モデルを示してください。"
            "裏付けのない市場データは推測で補わず、検証が必要と明記してください。"
        ),
        expected_output="想定顧客、課題、需要仮説、収益モデルを含む短い分析メモ。",
        agent=analyst,
    )
    review_task = Task(
        description=(
            "引き継いだ事業分析を日本語で評価してください。"
            "分析の仮説を1つ引用し、判断理由、重要なリスク、改善案、"
            "1週間でできる検証を示してください。"
        ),
        expected_output="引用した仮説、総合評価と理由、リスク、改善案、次の検証。",
        agent=reviewer,
        context=[analysis_task],
    )
    return Crew(
        agents=[analyst, reviewer],
        tasks=[analysis_task, review_task],
        process=Process.sequential,
    )


def main() -> int:
    idea = input("事業アイデアを入力してください > ").strip()
    if not idea:
        print("事業アイデアを入力してください。")
        return 2

    result = build_crew().kickoff(inputs={"idea": idea})
    print("\n## 分析メモ")
    print(result.tasks_output[0].raw)
    print("\n## 評価レポート")
    print(result.raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

```powershell
& .\.venv\Scripts\python.exe main.py
```

`tasks=[analysis_task, review_task]` が実行順を、`context=[analysis_task]` が評価タスクで参照する先行タスクを表します。順次実行では `context` を省いても先行出力が渡り得ます。複数の先行タスクから一部の結果だけを使う場合に、`context` の指定が効きます。`result.raw` は最終タスクの生テキスト、`result.tasks_output` は個々のタスク出力です。[Tasksの依存関係](https://docs.crewai.com/v1.15.50/en/concepts/tasks) · [Crewの出力](https://docs.crewai.com/v1.15.50/en/concepts/crews)

たとえば、分析メモが「手入力の負担が減れば記録を続けやすくなる」と述べた場合、評価レポートでは「自動入力の誤りを直す手間が大きいと、この仮説は成立しない」と指摘できます。次の検証は「対象者5人に同じレシートを手入力と自動入力の両方で記録してもらい、確認・修正込みの作業時間を比較する」と具体化できます。

**演習** 家計簿アプリを入力し、評価レポートが引用した仮説を分析メモで探します。次に分析タスクに「最初に検証する顧客層を1つだけ示す」を加え、評価側がその顧客層を踏まえた検証を提案するか確認します。空白だけを入力し、PowerShellの `$LASTEXITCODE` が `2` になることも確認します。

<a id="tools"></a>
## 4. Toolsで決まった計算を任せる

`BaseTool` では `args_schema` が入力の型と範囲を定め、`_run()` に実際の処理を書きます。学習用に、想定有料ユーザー数と月額単価から月間売上を計算するツールを作ります。[CrewAI Tools](https://docs.crewai.com/v1.15.50/en/concepts/tools)

```python
# revenue_tool.py
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class RevenueInput(BaseModel):
    paying_users: int = Field(ge=0, description="想定有料ユーザー数")
    price_yen: int = Field(ge=0, description="1ユーザーあたりの月額単価（円）")


class MonthlyRevenueTool(BaseTool):
    name: str = "monthly_revenue"
    description: str = "有料ユーザー数と月額単価から月間売上（円）を計算する。"
    args_schema: type[BaseModel] = RevenueInput

    def _run(self, paying_users: int, price_yen: int) -> str:
        return f"{paying_users * price_yen:,}円/月"


if __name__ == "__main__":
    print(MonthlyRevenueTool().run(paying_users=100, price_yen=500))
```

まず `& .\.venv\Scripts\python.exe revenue_tool.py` で `50,000円/月` を確認します。Crewにつなぐには、`main.py` に `from revenue_tool import MonthlyRevenueTool` を追加し、分析担当の `Agent(...)` に `tools=[MonthlyRevenueTool()]` を渡します。分析タスクの `description` の末尾に「有料ユーザー100人、月額500円という練習用の仮定で `monthly_revenue` を呼び、月間売上を示してください。」を追加し、`expected_output` にも「仮定に基づく月間売上」を加えます。分析担当かCrewの `verbose=True` を設定すると、ツール呼び出しを追いやすくなります。

**演習** 月額を800円に変え、呼び出し時の引数と `80,000円/月` の出力を照合します。計算が正しくても、実行ログに呼び出しがなければモデルが自力で計算した可能性があります。ツール単体とエージェントからの呼び出しをそれぞれ記録します。

外部調査に進む場合は、まず手元の固定データを参照する読み取り専用ツールで、出典の受け渡しを練習できます。Web検索を足す演習では、取得したURLと日付を結果に含め、検索結果から得た事実と事業仮説を別の項目として扱います。

<a id="structured"></a>
## 5. Pydanticで評価結果を構造化する

`output_pydantic` で最終タスクの出力型を指定すると、変換に成功したモデルを `result.pydantic` で取得できます。辞書が必要な場合は `output_json` と `result.json_dict` の組み合わせを使います。ここでは `output_pydantic` を選び、保存用JSONには `model_dump_json()` を使います。同じタスクではどちらか一方を指定します。[Task Output](https://docs.crewai.com/v1.15.50/en/concepts/tasks) · [Pydantic Models](https://docs.pydantic.dev/latest/concepts/models/)

以下を独立した `review_schema.py` に保存します。文字列の空白を除いてから検証し、リスクを最低1件、スコアを0〜100に制限します。スコアは学習用の優先度で、事業の成功確率を表す値ではありません。

```python
# review_schema.py
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BusinessReview(BaseModel):
    hypothesis: NonBlank = Field(description="分析メモから引用した仮説")
    score: int = Field(ge=0, le=100, description="検証に進む優先度")
    reason: NonBlank = Field(description="優先度の判断理由")
    risks: list[NonBlank] = Field(min_length=1, description="重要なリスク")
    improvements: list[NonBlank] = Field(min_length=1, description="改善案")
    next_test: NonBlank = Field(description="1週間で実施する具体的な検証")
```

`main.py` を次のように更新します。

1. インポートに `from pathlib import Path` と `from review_schema import BusinessReview` を追加します。
2. `review_task` の `expected_output` を `"hypothesis、score、reason、risks、improvements、next_test を持つJSON。scoreは0〜100の整数。"` に変更し、`output_pydantic=BusinessReview` を追加します。評価タスクの `description` に「全項目を埋め、JSONを返してください。」を加えます。
3. `main()` の `print(result.raw)` と成功時の `return 0` を次のコードに置き換えます。

```python
    review = result.pydantic
    if not isinstance(review, BusinessReview):
        print("評価結果を構造化できませんでした。今回のJSONは保存しません。")
        print(result.raw)
        return 1

    payload = review.model_dump_json(indent=2)
    Path("review.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0
```

`review.json` は成功時に現在のフォルダーへ保存し、次の成功時に上書きします。失敗後に残っているファイルは前回の結果である可能性があります。構造化の処理中に例外が出た場合は、第9章の手順でどこまで成功したか確認します。

**演習** 正常実行後に `Get-Content -Raw -Encoding utf8 .\review.json | ConvertFrom-Json` で項目を確認します。次に `BusinessReview` をPythonから直接生成し、`score=101` や `risks=[]` で `ValidationError` が出ることを確認します。型に合格した仮説についても、元の分析メモとの一致は別に点検します。

<a id="quality"></a>
## 6. GuardrailsとMemory

### Guardrailsで内容の合格条件を決める

Pydanticは空欄や範囲を検査できます。Guardrailには、例えば「次の検証には対象者、実施方法、合格条件が必要」という業務ルールを持たせます。以下は評価タスクの生出力に、記入欄のラベルが揃うかを検査する練習です。`main.py` のインポートに `from crewai.tasks.task_output import TaskOutput` を加え、次の関数を `build_crew()` の前に置きます。

```python
def require_test_labels(output: TaskOutput) -> tuple[bool, str]:
    labels = ("対象者：", "方法：", "合格条件：")
    missing = [label for label in labels if label not in output.raw]
    if missing:
        return False, "next_test に次のラベルを追加してください。" + "、".join(missing)
    return True, output.raw
```

`review_task` に `guardrail=require_test_labels`、`guardrail_max_retries=1` を追加し、`description` で `next_test` に全角コロンを含む3つのラベルを指定します。実際にモデルが返す改行や表記で挙動を確認してください。この判定が確認するのはラベルの存在です。検証計画の妥当性は人が確認します。[タスクのGuardrails](https://docs.crewai.com/v1.15.50/en/concepts/tasks#task-guardrails)

### Memoryで複数の実行にまたがる情報を扱う

`context` は今回の分析メモを評価タスクに渡すために使います。Memoryは、過去に保存した企画や検証結果を後から検索して参照する用途に向いています。初回のCLIはMemoryを無効のまま使い、発展演習では「先週の家計簿アプリのインタビュー結果」を保存して別の入力で想起できるか試します。利用する埋め込みモデルと保存先、再実行時の読み込み、削除方法を先に確認します。ローカル構成にする場合、生成LLMに加えてMemoryの埋め込みにもOllamaの対応モデルを設定します。[CrewAI Memory](https://docs.crewai.com/v1.15.50/en/concepts/memory)

<a id="flows"></a>
## 7. Flowで評価後の処理を分岐する

Crewに分析・評価を任せ、Flowで入力、状態、条件分岐を管理します。`@start()` で評価を起動し、`@router` で検証案を提出するか再整理に回すかを決め、`@listen` で各結果を処理します。第5章まで変更した `main.py` と `review_schema.py` を使います。[CrewAI Flows](https://docs.crewai.com/v1.15.50/en/concepts/flows)

```python
# evaluation_flow.py
from typing import Literal

from crewai.flow.flow import Flow, listen, router, start
from pydantic import BaseModel

from main import build_crew
from review_schema import BusinessReview


class EvaluationState(BaseModel):
    idea: str = ""
    review: BusinessReview | None = None


class EvaluationFlow(Flow[EvaluationState]):
    @start()
    def evaluate(self) -> None:
        idea = self.state.idea.strip()
        if not idea:
            raise ValueError("事業アイデアが空です。")
        result = build_crew().kickoff(inputs={"idea": idea})
        if not isinstance(result.pydantic, BusinessReview):
            raise ValueError("事業評価を構造化できませんでした。")
        self.state.review = result.pydantic

    @router(evaluate)
    def choose_route(self) -> Literal["check_plan", "revise"]:
        review = self.state.review
        if review is None:
            raise RuntimeError("事業評価がありません。")
        if review.score >= 70:
            return "check_plan"
        return "revise"

    @listen("check_plan")
    def submit_plan(self) -> str:
        return "検証案を人の確認に回す"

    @listen("revise")
    def request_revision(self) -> str:
        return "顧客課題と需要仮説を整理し直す"


if __name__ == "__main__":
    idea = input("事業アイデアを入力してください > ")
    outcome = EvaluationFlow().kickoff(inputs={"idea": idea})
    print(outcome)
```

```powershell
& .\.venv\Scripts\python.exe evaluation_flow.py
```

70は挙動を学ぶための仮の境界値です。まずスコア69と70を用意し、モデルの生成を待たずに両方の分岐を確認します。一時的に `evaluate()` 内の評価処理を固定した `BusinessReview(...)` を `self.state.review` に代入する処理へ変えると、Flow全体の分岐を確認できます。両方を試したら本来の `evaluate()` に戻します。上のコードは状態を実行中に保持し、分岐先の文章を返します。実際の承認入力や状態の永続化は発展演習です。

<a id="hierarchical"></a>
## 8. 階層型実行を選ぶ場面

`Process.sequential` は「分析してから評価する」という決まった手順に合います。`Process.hierarchical` では `manager_llm` または `manager_agent` を明示して、タスクの割り振りや成果物の確認をマネージャーに任せます。担当者の追加や分担に関する判断が必要になった時点で試し、逐次版と同じ企画案で、委譲内容、出力品質、所要時間を比べます。Flowによる条件分岐は、階層型Crewを採用していてもPython側で定義できます。[CrewAI Processes](https://docs.crewai.com/v1.15.50/en/concepts/processes)

<a id="troubleshooting"></a>
## 9. トラブルシューティング

| 症状 | 切り分けと対応 |
| --- | --- |
| `py` が見つからない、Pythonの版が違う | `Get-Command py,python -ErrorAction SilentlyContinue` と `python --version` で確認し、3.12で仮想環境を作る。作成後は `.venv` のPythonを直接使う。 |
| `ModuleNotFoundError`、LiteLLMの読み込みエラー | `.venv` のPythonで `-m pip show crewai litellm` と `-m pip check` を実行する。必要なら第1章の `[litellm]` 付きインストールを実行する。 |
| 接続拒否、APIが応答しない | WindowsのOllamaアプリを起動し、`Invoke-RestMethod http://localhost:11434/api/version` を再実行する。Ollamaは同じポートで1つ起動していればよい。 |
| `model not found`、モデルの404 | `ollama list` のタグを確認し、なければ `ollama pull` する。`$env:CREWAI_OLLAMA_MODEL` には `qwen3:14b` のようなタグだけを設定する。コード内で `ollama/` が付く。 |
| 推論が遅い、タイムアウトする | まず `ollama run` 単体と `ollama ps` で配置と応答を確認する。同じ入力を短くするか、小さいモデルで接続を確かめる。単体で完了するがCrewAIの制限に届く場合は `timeout` を調整する。 |
| レポートが分析メモを踏まえていない | タスク順序、`context=[analysis_task]`、`tasks_output[0].raw` を確認し、評価の指示に参照すべき項目を入れる。 |
| 数値は合っているがツールの呼び出しが見えない | ツール単体を動かし、`tools` の登録先とログを確認する。呼ぶ理由と引数をタスクに示す。実際に呼ばれるかはモデルと接続方式にも依存する。 |
| `result.pydantic` が空、検証エラーで終了する | キー名と期待する型をタスクで指定する。`result.raw` または例外と実行ログを確認する。まず短いJSONで試し、スキーマ単体でも正常値と不正値を検査する。 |
| ローカル構成なのにAPIキーを求められる | 全Agentへの `llm=...` の指定を確認する。Memoryや階層型実行を追加した場合は、埋め込みやマネージャーの設定を確認する。 |
| 日本語が文字化けする | `.py` と `.md` をUTF-8で保存する。PowerShellでJSONを読むときは `Get-Content -Raw -Encoding utf8` を使う。 |

調査中だけ `Crew(..., verbose=True)` を使い、同じ短い入力で再現します。Python・CrewAI・Ollamaのバージョン、モデルタグ、発生した段階、例外の末尾を控えます。ログには入力や中間結果が含まれ得るため、記録用の試行には架空の企画を使います。

<a id="practice"></a>
## 10. 総合演習と完了チェック

### 単一エージェントと2体を比較する

1. 同じモデル、温度、企画案で比較します。単一エージェント版のタスクに分析から最終評価までを依頼し、2体版と同じ成果物の要件を渡します。第2章の接続確認用タスクのまま比較すると、実施する作業が異なります。
2. 家計簿アプリと別の企画案をそれぞれ複数回試します。PowerShellの `Measure-Command` で測る場合は入力待ちを含めないよう、固定入力をパイプで渡します。初回のモデル読み込みを含む回にはその旨を記録します。
3. 各レポートを「想定顧客が具体的」「課題と需要仮説がつながる」「リスクが仮説に対応する」「次の検証に対象・方法・合格条件がある」「根拠のない数値を事実扱いしていない」の5項目で確認します。各項目を0〜2点で記録し、所要時間と、取得できる場合はトークン使用量も並べます。
4. 2体に増やしたことで発見できた課題を1つ挙げます。改善が観察できなければ、単一版で十分な企画と、独立したレビューが必要な企画の条件を言葉にします。

### 理解度チェック

| 問い | 確認ポイント |
| --- | --- |
| 評価の視点を変える設定と、評価レポートの項目を変える設定はどこか | 視点は `Agent` の `goal` など、成果物の項目は `Task` の指示や `output_pydantic` で指定する。 |
| 先行タスクのうち市場分析だけを評価担当に渡すにはどうするか | 市場分析タスクを先に実行し、評価タスクの `context` にそのタスクを明示する。 |
| 月間売上が50,000円なら、収益性も確かめられたといえるか | 計算結果から分かるのは仮定した人数と価格での売上。人数・価格・費用は別途検証する。 |
| Pydanticに合格した評価が元の分析に忠実か、どこで確認するか | 引用や根拠を分析メモと照合する。型チェックに加え、業務ルールや人のレビューを使う。 |
| スコアが70以上のときだけ確認へ進む条件はどこに置くか | Flowの `@router` に置き、69と70で境界を確認する。 |

### 完了チェックリスト

- [ ] Python 3.12の `.venv` で依存関係を確認した。
- [ ] Ollama単体とCrewAI経由の両方で応答を得た。
- [ ] 2体のCLIで評価が分析メモを引用し、空入力で終了コード `2` を返した。
- [ ] 売上ツールの直接実行と、エージェントの呼び出しを確認した。
- [ ] 評価JSONを開き、不正なスコアと空のリスク一覧が拒否されることを確認した。
- [ ] Guardrailの合格条件を満たす入力と、条件を欠く入力を比較した。
- [ ] Flowで69と70の両経路を確認した。
- [ ] 単一版と2体版の品質・時間を比較し、役割分担の採否を説明できた。

<a id="application"></a>
## 11. AI_Companyに応用する

今回の `BusinessReview` は、事業企画から次の検証に引き継ぐデータの出発点になります。市場・技術・財務の担当を追加する場合は、まず「誰がどの判断材料を出すか」を決め、評価タスクの `context` に必要な成果物を列挙します。承認が必要な処理では、Flowから人に評価と根拠を提示し、承認・差し戻しの入力を受けて次の処理に進む形へ拡張できます。

## 公式ドキュメント

| 調べたいこと | 参照先 |
| --- | --- |
| インストールと接続 | [CrewAI Installation](https://docs.crewai.com/v1.15.50/en/installation) · [LLMs](https://docs.crewai.com/v1.15.50/en/concepts/llms) · [Ollama Windows](https://docs.ollama.com/windows) · [Python venv](https://docs.python.org/3.12/library/venv.html) |
| 担当・実行順・引き継ぎ | [Agents](https://docs.crewai.com/v1.15.50/en/concepts/agents) · [Tasks](https://docs.crewai.com/v1.15.50/en/concepts/tasks) · [Crews](https://docs.crewai.com/v1.15.50/en/concepts/crews) · [Processes](https://docs.crewai.com/v1.15.50/en/concepts/processes) |
| ツール・出力・状態 | [Tools](https://docs.crewai.com/v1.15.50/en/concepts/tools) · [Pydantic Models](https://docs.pydantic.dev/latest/concepts/models/) · [Memory](https://docs.crewai.com/v1.15.50/en/concepts/memory) · [Flows](https://docs.crewai.com/v1.15.50/en/concepts/flows) |

## 確認済みの範囲と未検証事項

検証日 2026年12月6日。実機の確認環境は Windows、Python 3.12.3、CrewAI 1.15.50、LiteLLM 1.105.3、Ollama 0.35.1 です。

| 対象 | 結果 |
| --- | --- |
| 依存関係と教材コード | `pip check` に合格。掲載した7つのPythonコードブロックの構文と、ロードマップ内の章リンクを確認した。 |
| Ollama接続と単一エージェント | 確認環境にインストール済みの `llama3.1:8b` を使い、CrewAI経由で日本語の返答を得た。2体版の空入力で終了コード `2` を確認した。 |
| 2体版の引き継ぎとJSON保存 | `llama3.1:8b` で第5章の構造化版を実行した。評価が分析メモの仮説を引用し、`review.json` をPowerShellで読み取れた。`next_test` は抽象的で、出力の型を満たしても検証計画の具体性は別途確認する必要があった。 |
| 売上ツール、Pydantic、Guardrail | ツール直接呼び出しで `50,000円/月` を確認。不正なスコア、空のリスク一覧、空白だけの理由は拒否された。Guardrailのラベルが揃う場合と欠ける場合を関数単体で確認した。 |
| Flow | 評価結果を固定し、69と70で対応する分岐先に到達することを確認した。 |
| 未検証 | `qwen3:14b` と `qwen3:4b` を使った実行、エージェントからのTools呼び出し、モデル実行を含むFlow全体、Guardrailによるモデルの再試行、Memory、階層型実行、Web検索、他のバージョンとの互換性。 |
