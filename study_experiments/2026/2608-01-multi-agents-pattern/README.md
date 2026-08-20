# 2608-01-multi-agents-pattern
Langchain의 multi-agent 패턴을 구현하면서 테스트 한다.

![multi-agent](./assets/langchain_multiagent.png)

Implementation:
| Pattern | Description |
| --- | --- |
| [Subagents](#subagents) | Main agent(supervisor)가 독립된 subagent들을 tool로 감싸서 위임/조율 |
| [Handoffs](#handoffs) | State 플래그 + middleware로 에이전트 간 제어권 전환 (시스템 프롬프트/tool 변경) |
| [Skills](#skills) | State 플래그 + `load_skill`/`unload_skill` tool로 스킬(시스템 프롬프트/tool)을 온디맨드로 전환 |
| [Router](#router) | 쿼리를 분류해서 vertical agent들에게 `Send`로 병렬 분배 후 synthesize |

**특징**
- Subagents: 독립된 stateless한 subagent가 존재, supervisor가 호출
    - subagent가 별도의 그래프
- Handoffs, Skills: 한 '에이전트'는 대체로 어떤 시스템 프롬프트 & tool 조합을 쓰냐로 정의
    - langchain middleware를 통해 tool이 불러질때 system 프롬프트, tool override

middleware 적용 지점
```
agent.invoke(...)
      │
      ▼
  [middleware chain]
      │
      ▼
에이전트교체함수(request, handler)   <- 여기서 request를 가로챔
      │
      ├─ request.override(...)         <- system_prompt / tools 교체 (handoff던 load tool의 파람 기준)
      │
      ▼
  handler(request)                     <- 실제 모델 호출 실행
      │
      ▼
  ModelResponse 반환
```


## Subagents
![Subagents](./assets/langchain_subagents.png)

노트북: [subagents/reference.ipynb](./subagents/reference.ipynb)
- Handoffs/Skills와 다르게 하나의 에이전트가 아니라 **독립된 여러 에이전트**(subagent)가 존재
    - subagent는 stateless — 대화 기록은 main agent(supervisor)만 유지, subagent는 매 호출마다 깨끗한 context에서 실행 (context isolation)
- subagent를 tool로 감싸서 main agent에 등록 (tool per agent 방식)
- subagent의 결과를 `Command`로 가공해서 main agent state에도 반영 가능

subagent를 tool로 감싸기
```
@tool("research", description="Delegate a fact-finding task to the research subagent.")
def call_research_agent(query: str, runtime: ToolRuntime[None, SupervisorState]) -> Command:
    result = research_agent.invoke({"messages": [{"role": "user", "content": query}]})
    finding = result["messages"][-1].content
    return Command(
        update={
            "messages": [ToolMessage(content=finding, tool_call_id=runtime.tool_call_id)],
            "research_notes": runtime.state.get("research_notes", []) + [finding],  # subagent 내부 과정은 안 남고 결과만 누적
        }
    )

main_agent = create_agent(
    model,
    tools=[call_research_agent, call_writer_agent],
    state_schema=SupervisorState,
)
```

## Handoffs
![Handoff](./assets/langchain_handoffs.png)

노트북: [handoffs/reference.ipynb](./handoffs/reference.ipynb)
- 한 'Agent'의 구분: system 프롬프트 + tool
- State에 `current_step` 같은 플래그로 활성화된 에이전트 표기
    - tool을 통해서 이 step을 바꾸는게 handoff
- 에이전트 middleware를 통해 agent.invoke 과정 중 intercept하여 system 메시지 적용

middleware 예시
- agent 선언시 middleware로 제공
- `wrap_model_call`은 함수를 `AgentMiddleware` 서브클래스 인스턴스로 변환
```
STEP_CONFIGS = {
    "triage": {
        "prompt": (
            "You are a customer support triage agent. "
            "Ask the customer whether their device is under warranty, "
            "then call record_warranty_status with their answer."
        ),
        "tools": [record_warranty_status],
    },
    ...
}

@wrap_model_call
def apply_step_config(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Configure agent behavior based on current_step."""
    step = request.state.get("current_step", "triage")
    config = STEP_CONFIGS[step] # handoff할 에이전트 system 프롬프트 로드

    # ModelRequest는 immutable이라 override
    request = request.override(
        system_prompt=config["prompt"].format(**request.state), # system 프롬프트 교체로 handoff
        tools=config["tools"], # handoff한 에이전트가 볼 tool으로 교체
    )
    return handler(request)

agent = create_agent(..., middleware=[apply_step_config])
```

## Skills
![Skills](./assets/langchain_skills.png)

노트북: [skills/reference.ipynb](./skills/reference.ipynb)
- skill: system 프롬프트 + tool 조합
- State에 `active_skill` 같은 플래그로 현재 사용중인 스킬 표시
- `load_skill`, `unload_skill` 같은 tool을 사용해서 skill 교체

load & unload tool
```
@tool
def load_skill(skill_name: str, runtime: ToolRuntime[None, AssistantState]) -> Command:
    return Command(
        update={..., "active_skill": skill_name}
    )

@tool
def unload_skill(runtime: ToolRuntime[None, AssistantState]) -> Command:
    return Command(
        update={..., "active_skill": None}
    )
```


middleware 예시
```
SKILL_CONFIGS = {
    "write_sql": {
        "prompt": (
            "You are a SQL query writing expert. "
            "Use get_table_schema to check a table's columns before writing a query. "
            "Call unload_skill once you're done helping with SQL."
        ),
        "tools": [get_table_schema],
    },
    ...
}

@wrap_model_call
def apply_skill_config(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Swap system prompt / tools based on the currently loaded skill."""
    active_skill = request.state.get("active_skill")

    if active_skill is None:
        request = request.override(system_prompt=GENERAL_PROMPT, tools=[load_skill])
    else:
        config = SKILL_CONFIGS[active_skill]
        request = request.override(
            system_prompt=config["prompt"],
            tools=config["tools"] + [load_skill, unload_skill],
        )
    return handler(request)

agent = create_agent(
    ...
    tools=[load_skill, unload_skill, ...],
    middleware=[apply_skill_config],
)
```

## Router
![Router](./assets/langchain_router.png)

노트북: [router/reference.ipynb](./router/reference.ipynb)
- 다른 패턴들과 다르게 `create_agent`가 아니라 `StateGraph`로 직접 구성 (하나의 대화형 에이전트가 아니라 **분류 -> 병렬 분배 -> synthesize** 파이프라인)
- Router vs. Subagents: router는 stateless 전처리 분류 스텝, subagents는 대화 흐름 속에서 동적으로 호출하는 multi-turn 오케스트레이션
- 분류(`classify_query`)가 쿼리를 sub-query로 쪼개서 vertical(`docs`/`faq`)에 배정 -> `Send`로 해당 vertical들을 병렬 실행 -> 결과를 하나로 synthesize
- Stateful 대화가 필요하면 이 stateless router를 통째로 tool로 감싸서 대화형 agent에 붙이면 됨 (memory는 대화형 agent가 담당)

`Send`로 병렬 fan-out
```
class Classifications(BaseModel):
    items: list[Classification]

def route_query(state: RouterState) -> list[Send]:
    classifications: Classifications = classify_query(state["query"])  # LLM이 sub-query별 담당 vertical 분류
    return [Send(c.agent, {"query": c.query}) for c in classifications.items]

graph = StateGraph(RouterState)
graph.add_node("docs", docs_agent)
graph.add_node("faq", faq_agent)
graph.add_node("synthesize", synthesize)

graph.add_conditional_edges(START, route_query, ["docs", "faq"])  # START에서 바로 fan-out
graph.add_edge("docs", "synthesize")
graph.add_edge("faq", "synthesize")   # 병렬 결과가 RouterState.results(Annotated[list, operator.add])에 모임
graph.add_edge("synthesize", END)
```

## References
- [Langchain Docs] [Multi-agent](https://docs.langchain.com/oss/python/langchain/multi-agent)