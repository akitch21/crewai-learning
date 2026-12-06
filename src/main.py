from crewai import Agent, Task, Crew, Process, LLM

llm = LLM(
    model="openai/qwen3:14b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.3,
    context_window_size=16384
)

# エージェントの定義
analyst = Agent(
    role="事業分析担当",
    goal="事業アイデアを多角的に分析する",
    backstory="新規事業の企画と分析を専門とする。",
    llm=llm,
    verbose=True
)

reviewer = Agent(
    role="事業評価担当",
    goal="事業の課題を発見し改善案を提案する",
    backstory="事業の実現可能性を評価する専門家。",
    llm=llm,
    verbose=True
)

# タスクの定義
analysis_task = Task(
    description="{idea}について分析してください。",
    expected_output="需要仮説、ターゲット、収益モデル",
    agent=analyst
)

review_task = Task(
    description="事業分析結果を評価してください。",
    expected_output="総合評価、リスク、改善案",
    agent=reviewer,
    context=[analysis_task]
)

# チームの定義
crew = Crew(
    agents=[analyst, reviewer],
    tasks=[analysis_task, review_task],
    process=Process.sequential,
    verbose=True
)

# 実行
if __name__ == "__main__":
    idea = input("事業アイデアを入力: ")

    result = crew.kickoff(
        inputs={"idea": idea}
    )

    print(result.raw)