# 2608-02-langgraph-features
LangGraph (LangChain v1) 쪽 기능들을 테스트 한다.
[2608-01-multi-agents-pattern](../2608-01-multi-agents-pattern/)에서 multi-agent 패턴(subagents/handoffs/skills/router)을 봤으니,
여기서는 **패턴이 아니라 런타임 기능**(상태/중단/영속/관측/제어) 위주로 파악한다.

각 폴더에 `reference.ipynb` (실행 결과 포함) + `config.py`.
모델은 로컬 vLLM(OpenAI-compatible endpoint)의 `Qwen3.6-35B-A3B`를 사용했고, 접속 정보는 `.env` + `config.py`(pydantic-settings)로 관리한다.

```
pip install langchain langgraph langchain-openai pydantic-settings
pip install langgraph-checkpoint-sqlite   # 2-persistence 에서 사용
cp .env.example .env                      # OPENAI_API_BASE / KEY / MODEL 설정
```
검증 버전: `langchain 1.3.15`, `langgraph 1.2.11`, `langchain-openai 1.6.0`

## 노트북
| # | 주제 | 핵심 내용 |
| --- | --- | --- |
| [1](./1-hitl/reference.ipynb) | **HITL** | `HumanInTheLoopMiddleware`(approve/edit/reject), tool 안 `interrupt()`, **재개 시 노드 재실행** 함정 |
| [2](./2-persistence/reference.ipynb) | **Persistence** | `get_state_history`, time travel, `update_state`, `SqliteSaver`, `durability` 모드 비교 |
| [3](./3-memory/reference.ipynb) | **Memory** | thread 내 히스토리 vs `BaseStore`(namespace/semantic search), tool에서 store 접근 |
| [4](./4-middleware/reference.ipynb) | **Middleware** | 훅 6종 실행 순서, `jump_to` 가드레일, `wrap_tool_call` 재시도, 빌트인 미들웨어 |
| [5](./5-streaming/reference.ipynb) | **Streaming** | `values`/`updates`/`messages`/`custom`, 다중 모드, `subgraphs=True`, 스트림 중 interrupt |
| [6](./6-context-engineering/reference.ipynb) | **Context** | State/Context/Store 구분, reducer, trimming vs summarization, 큰 tool 결과 처리 |
| [7](./7-durable-execution/reference.ipynb) | **Durable exec** | 재개 시 부작용 중복, `RetryPolicy`, `CachePolicy`, `Command(goto)`, `Send`, `recursion_limit` |
| [8](./8-structured-output/reference.ipynb) | **Structured output** | `response_format`, `ToolStrategy`, `tool_choice`/병렬 제어, tool 에러 처리, `Command` |
| [9](./9-subgraph/reference.ipynb) | **Subgraph** | 스키마 공유/변환, 체크포인트·interrupt 전파, 병렬 write reducer, `defer=True` |
| [10](./10-observability/reference.ipynb) | **Observability** | 콜백 핸들러 트레이스, `astream_events`, 토큰 집계, LangSmith/OTel 연동 스니펫 |

## 실험하면서 확인된 것들
직접 돌려보기 전엔 문서만 봐서는 놓치기 쉬운 것들 정리.

**1. interrupt 재개 = 노드 전체 재실행** ([1-hitl](./1-hitl/reference.ipynb), [7](./7-durable-execution/reference.ipynb))
`interrupt()`는 예외로 노드를 멈추고, resume 시 그 노드를 **처음부터 다시 실행**하면서 interrupt 지점만 사람 답변으로 대체한다.
그래서 tool 본문이 2번 실행되는 게 관측된다. interrupt/실패 지점 **앞**에 있는 부작용(결제 API, 메일 발송, DB write)은 중복 실행된다.
-> 멱등키를 붙이거나 부작용을 별도 노드로 분리할 것.

**2. tool 예외는 기본적으로 전파되어 실행이 죽는다** ([8](./8-structured-output/reference.ipynb))
"에러가 모델에게 ToolMessage로 전달되어 알아서 복구" 하는 동작이 **기본값이 아니다**.
내부 예외가 모델/사용자에게 새어나가지 않게 하려는 선택이고, 복구를 원하면 `ToolErrorMiddleware(on_error=...)`로 opt-in 해야 한다.

**3. 병렬 write에는 reducer가 필수** ([8](./8-structured-output/reference.ipynb), [9](./9-subgraph/reference.ipynb))
모델이 tool을 **병렬 호출**하면 같은 state 키에 동시에 write되어 `InvalidUpdateError`가 난다.
`Command(update=...)`로 state를 건드리는 tool은 처음부터 `Annotated[list, operator.add]`를 달아두는 게 안전하다.

**4. 미들웨어 실행 순서** ([4](./4-middleware/reference.ipynb))
`before_*`는 등록 순서대로, `after_*`는 **역순**, `wrap_*`는 양파 구조(`in:A -> in:B -> 호출 -> out:B -> out:A`).

**5. trimming vs summarization은 결과가 눈에 띄게 다르다** ([6](./6-context-engineering/reference.ipynb))
같은 대화에서 trimming은 앞서 말한 이름을 못 찾고, summarization은 기억한다. 대신 요약 LLM 호출 비용이 붙는다.

**6. `durability="exit"`는 체크포인트를 안 남긴다** ([2](./2-persistence/reference.ipynb))
20회 실행 시 체크포인트 20개(exit) vs 100개(async/sync). 빠른 대신 중간 복구/time travel/interrupt 정밀도를 잃는다.

**7. `create_agent`는 tools를 다시 바인딩한다** ([8](./8-structured-output/reference.ipynb))
`model.bind_tools(..., tool_choice=..., parallel_tool_calls=...)`로 넘긴 옵션이 에이전트 안에서는 안 먹을 수 있다.
그리고 이번에 쓴 로컬 vLLM 엔드포인트는 `tool_choice` 자체를 무시했다 (`parallel_tool_calls=False`는 동작). 서버 지원 여부를 먼저 확인할 것.

## 안 다룬 것 / 다음 후보
- LangGraph Platform 배포, `langgraph dev`/Studio
- Postgres 체크포인터 + Store (운영 환경 세팅)
- 실제 트레이싱 백엔드 붙이기 -> [2602-01-agents/tracing](../2602-01-agents/tracing/), [2606-01-datadog-tracing](../2606-01-datadog-tracing/)
- 평가(LangSmith evaluate) -> [2609-01-agent-evaluation](../2609-01-agent-evaluation/)

## References
- [LangGraph Docs](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangChain Agents Docs](https://docs.langchain.com/oss/python/langchain/agents)
- [Middleware](https://docs.langchain.com/oss/python/langchain/middleware)
- [Human-in-the-loop](https://docs.langchain.com/oss/python/langgraph/add-human-in-the-loop)
- [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
