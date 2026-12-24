# 2608-02-langgraph-features
LangGraph (LangChain) 쪽 기능들을 테스트 한다

| 주제 | 설명 | 노트북 |
| --- | --- | --- |
| HITL (Human in the Loop) Middleware | `HumanInTheLoopMiddleware`를 통해 사람 선택 반영 | [1-hitl-middleware](./1-hitl-middleware.ipynb) |
| Interrupt & Resume | `interrupt`, `Command(resume=...)`로 직접 HITL 구현 | [2-interrupt-resume](./2-interrupt-resume.ipynb) |
| Persistence | `Checkpointer (Saver)`와 `Store` 구현체로 영속성 테스트 | [3_1-persistence-checkpointer](./3_1-persistence-checkpointer.ipynb), [3_2-persistence-store](./3_2-persistence-store.ipynb) |
| Middleware | 실행 중간에 hook 걸어서 middleware 실행 | [4-middleware](./4-middleware.ipynb) |
| Durable Execution | 죽어도 이어서 실행을 보장 | [5-durable-execution](./5-durable-execution.ipynb) |
| Streaming | `stream_mode`별로 실행 중간 산출물 받기 | [6-streaming](./6-streaming.ipynb) |

## 목차
- [1. HITL (Human in the Loop) Middleware](#1-hitl-human-in-the-loop-middleware)
- [2. Interrupt & Resume](#2-interrupt--resume)
- [3. Persistence](#3-persistence)
    - [3-1. Checkpointer](#3-1-checkpointer)
    - [3-2. Store](#3-2-store)
- [4. Middleware](#4-middleware)
- [5. Durable Execution](#5-durable-execution)
- [6. Streaming](#6-streaming)

## 1. HITL (Human in the Loop) Middleware
`HumanInTheLoopMiddleware`를 통해 사람고 상호작용


**Middleware 선언:**
- `create_agent`시 middleware로 제공
- `interrupt_on`에 hitl을 적용할 tool 명칭별로 고려할 경우 선언
    - ex. `"mytool": {"allowed_decisions": ["approve", "reject"]}`
- 가능한 옵션은 `["approve", "edit", "reject", "respond"]`으로 정해져 있음
```python
from langchain.agents.middleware import HumanInTheLoopMiddleware

agent = create_agent(
    model,
    ...
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "{tool 함수 명칭}": {"allowed_decisions": ["approve", "edit", "reject", "respond"]},
            }
        )
    ],
    checkpointer=InMemorySaver(),
)
```

**옵션별 동작 방식**
- `approve`: 모델이 호출한대로 tool이 실행됨
- `reject`: ToolMessage status가 'fail' 처리되며 `content`에 실패했다는 스트링이 채워져서 messages에 추가됨
    - `content`내용은 langgraph에서 채워줌 (ex. `User rejected the tool call...`)
- `edit`: 유저가 직접 tool 파라미터를 override해서 호출
- `respond`: 유저의 응답을 담은 ToolMessage를 messages에 추가
    - tool의 파라미터들은 무시됨

`edit` 예시
```python
# edit 적용
result = agent.invoke(
    Command(
        resume={
            "decisions": [
                {
                    "type": "edit",
                    "edited_action": {
                        "name": "issue_refund",
                        "args": {"order_id": "A-1024", "amount": 40000},  # override tool params
                    },
                }
            ]
        }
    ),
    config
)
```

`respond` 예시
```python
result = agent.invoke(
    Command(
        resume={
            "decisions": [
                {
                    "type": "respond",
                    "message": "responded message"
                }
            ]
        }
    ),
    config
)

-> result["messages"]에 다음과 같이 들어감
[
    ...,
    ToolMessage(
        content='responded message',
        name='issue_refund',
        id='2e45a9ec-378c-46be-988f-23d00f191068',
        tool_call_id='chatcmpl-tool-b329b4643f40d9e3'
    )
]
```

## 2. Interrupt & Resume
Middleware가 아닌 interrupt, resume으로 HITL을 달성
- 사람의 피드백이 필요한 tool에 `interrupt`를 선언
- 해당 tool이 호출되면 result에 `__interrupt__`가 있거나 `__interrupt__` 가드가 실행된다 (스트리밍)
    - AIMessage에 tool_calls로도 들어있게 된다.
- `Command(resume=...)`을 통해서 피드백을 전달한다 (invoke에 전달)
    - tool이 다시 실행되게 된다 (messages 상으로는 1개만 있음)
    - resume 하면 tool_call을 가진 AIMessage, ToolMessage가 추가됨

활용 방법
- tool 1개에서 N개의 interrupt를 실행도 가능
    - 각 interrupt마다 tool이 재실행됨
- 1개의 interrupt에서 dict로 여러 값 같이 받을 수 있음
- 여러 interrupt가 동시에 발생할 수 있음
    - 각 interrupt id대로 resume 필요

내부 동작
- task (한 슈퍼스템에서 실행되는 노드 인스턴스)는 실행당 'scratchpad' 1개가 생성됨
    - `config["configurable"]["__pregel__scratchpad"]`로 주입
- scratchpad는 task에서 이미 소비한 resume 값들의 누적 리스트 (`resume`), interrupt 호출 횟수 (`interrupt_counter`)를 가짐
- 각 interrupt별로 idx를 누적 (이 task에서 몇번째 interrupt인가), idx<len(resume) 이면 이미 답변 받은 것
    - ex. tool내에 interrupt 2개인 경우
    - 첫번째 호출 -> 첫번째 interrupt idx=0 len(resume)=0 -> interrupt
    - 두번째 호출 -> 첫번째 interrupt idx=0 len(resume)=1 -> 꺼내 씀, 두번째 idx=1 -> interrupt
- 병렬 interrupt일 경우 각 tool마다 별개 task로 구분

**interrupt 하는 tool**
- interrupt의 key, value는 tool의 args와 같지 않아도 된다
```python
from langgraph.types import interrupt

@tool
def mytool(...):
    received_input = interrupt({somekey: somevalue})
    # do something
    ...
```

**agent.invoke시 result**
```python
# __interrupt__에 interrupt에서 넘긴 key, value가 있음
result["__interrupt__"]
->
[
    Interrupt(
        value={'question': '주문 A-1024의 새 배송지는 무엇인가요?'},
        id='56a91efad5caee4422b2c81edebf2a42'
    )
]
```

**유저 피드백을 전달하는 방법**
```python
result = agent.invoke(
    Command(resume=전달할데이터),
    {"configurable": {"thread_id": resume위한구분값}}
)
```


**1개의 tool에서 N번 interrupt 하는 경우**
- 각 단계에서 각각 interrupt된다
- 매 interrupt마다 tool은 새로 시작되지만 앞에 답한 interrupt는 넘어간다

```python
@tool
def sometool(...):
    val1 = interrupt({...})
    val2 = interrupt({...})

# 실행
```

**여러 interrupt가 동시에 발생한 경우 (tool 병렬 호출)**
```python
result["__interrupt__"]
->

# 각각 별개의 id를 가짐, 별개의 tool call
[
    Interrupt(
        value={'question': 'A-1024의 새 주소는?'},
        id='43d8a226891506df36cb507ab387b8c5'
    ),
    Interrupt(
        value={'question': 'A-2048의 새 주소는?'},
        id='7a854881549019022ef935e209ca4b6c'
    )
]
```

## 3. Persistence
LangChain에서 persistence(영속성) 관련해서 2가지 시스템이 있음
- **Checkpointer (Saver)**: **thread 단위의** 그래프 state를 저장하는 단기 메모리 (ex. InMemorySaver)
    - Saver가 Checkpointer의 구현체
- **Store**: 그래프 state 바깥의 데이터를 저장하는 장기, cross-thead 메모리 (ex. VectorStore)


### 3-1. Checkpointer
Checkpointer 사용을 통해 이어서 진행, time travel (특정 지점부터 다시)
- Durability Mode: 체크포인트 저장 시점 옵션

Durability Mode:
| 모드 | 동작 | 용도 |
| --- | --- | --- |
| `"exit"` | 실행이 **끝날 때** 한 번만 저장 | 가장 빠름, 중간 장애 시 복구 불가 |
| `"async"` | 다음 step 실행과 **병렬로** 저장 (기본값) | 일반적인 선택 |
| `"sync"` | 매 step마다 저장 완료를 **기다림** | 가장 안전, 가장 느림 |


**사용 예시**
```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

checkpointer=InMemorySaver()
# sqlite
# checkpointer=SqliteSaver(sqlite3.connect("checkpoints.sqlite", check_same_thread=False))

builder = StateGraph(...)
...
graph=builder.compile(checkpointer=checkpointer)


## 실행
### thread_id 단위로 체크포인트 저장
config={"configurable": {"thread_id": "identifiable value"}}
graph.invoke(state, config)
```

**Checkpoint 현재 state 조회**
```python
snapshot = graph.get_state(
    {"configurable": {"thread_id": "pipeline-1"}}
)
print(snapshot.values) ## state
# {'steps': ['plan', 'act', 'review'], 'value': 17}
```

**특정 step부터 시작 (Time Travel)**
```python
## 실행 history 조회
history = graph.get_state_history(config)

for h in history:
    print(f"{h.config['configurable']['checkpoint_id'][-12:]}  next={str(h.next):<14} {h.values}")
print(type(history), type(h))

->
3ea7fed308a1  next=()             {'steps': ['plan', 'act', 'review'], 'value': 17}
6f496cf7d556  next=('review',)    {'steps': ['plan', 'act'], 'value': 20}
4146f659bf0e  next=('act',)       {'steps': ['plan'], 'value': 2}
2947154da278  next=('plan',)      {'steps': [], 'value': 1}
40a9c444f028  next=('__start__',) {'steps': []}
<class 'generator'> <class 'langgraph.types.StateSnapshot'>


## 돌아갈 특정 지점 찾기
def is_target(h) -> bool:
    # print(h)
    return h.next==("act",)

history = graph.get_state_history(config)
target = next(h for h in history if is_target(h))

## 지점 부터 다시 실행
print(target.config) ## checkpoint_id 포함
# {'configurable': {'thread_id': 'pipeline-1', 'checkpoint_ns': '', 'checkpoint_id': '1f19e1f8-a2d5-63ad-8001-4146f659bf0e'}}

output = graph.invoke(None, target.config)
```

**Durability Mode**
```python
mode="exit" # "async", "sync", "exit
graph.invoke(state, config, durability=mode)
```

시간 비교 예시
```
exit   0.028s  누적 체크포인트 수=20
async  0.122s  누적 체크포인트 수=100
sync   0.165s  누적 체크포인트 수=100
```


### 3-2. Store
서로 다른 thread간 정보를 공통적으로 조회
- Context를 통해 조회 맥락 구분 (ex. 사용자)

**Tool에서 Store 접근 방법**
```python
from langgraph.store.base import BaseStore
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import ToolRuntime

@dataclass
class Context:
    ...

# 1. store 파라미터로 제공
@tool
def sometool(..., runtime: ToolRuntime[Context, Any]):
    store=runtime.store
    store.search(...)

memory_store = InMemoryStore()
agent = create_agent(... store=memory_store)

# 2. context로 제공
@dataclass
class Context:
    ...
    store1: BaseStore
    store2: BaseStore

@tool
def sometool(..., runtime: ToolRuntime[Context, Any]):
    store=runtime.store
    store.search(...)

memory_store = InMemoryStore()
agent = create_agent(... context=Context(store1=...))
```

**Store 사용 예시 (get, search)**
```python
store = InMemoryStore()

# store.put(namespace, key, value, index=None, *, ttl=None)
store.put(("users", "kim", "preferences"), "coffee", {"text": "아메리카노를 좋아함"})
store.put(("users", "kim", "preferences"), "lang", {"text": "한국어로 답변 선호"})
store.put(("users", "park", "preferences"), "coffee", {"text": "라떼를 좋아함"})


# get: key 기반 조회
print(store.get(("users", "kim", "preferences"), "coffee").value)
# {'text': '아메리카노를 좋아함'}

# search: namespace prefix (일부)로 검색
for item in store.search(("users", "kim")):
    print(item.namespace, item.key, item.value)

->
('users', 'kim', 'preferences') coffee {'text': '아메리카노를 좋아함'}
('users', 'kim', 'preferences') lang {'text': '한국어로 답변 선호'}
```

**Semantic 검색**
```python
from langchain_core.embeddings import Embeddings

store = InMemoryStore(
    index={
        "embed": ToyEmbeddings(),
        "dims": DIMS,
        "fields": ["text"]
    }
)

# search
result = store.search(namespace, query="아메리카노 마시고 싶다", limit=2)
for item in result:
    print(item.score) ## score
    print(item.value) ## value
```

## 4. Middleware
Middleware: 에이전트/모델호출/툴 실행 전,후로 처리할 수 있는 지점 제공

적용 순서
```
middleware=[MW1, MW2]  ← 등록 순서

invoke
  │
  ▼
before_agent      MW1 → MW2        (1회)
  │
  ├─◄──────────────────────┐  루프
  ▼                        │
before_model      MW1 → MW2
  ▼
wrap_model_call   MW1( MW2( LLM )MW2 )MW1
  ▼
after_model       MW2 → MW1
  │
  ├── tool 있음 ─▶ wrap_tool_call  MW1( MW2( tool )MW2 )MW1 ─┘
  │
  ▼ tool 없음
after_agent       MW2 → MW1        (1회)
  │
  ▼
결과

```

가능한 hook
| 훅 | 시점 | 대표 용도 |
| --- | --- | --- |
| `before_agent` | 실행 시작 시 1회 | 초기 상태 세팅, 장기기억 로드 |
| `before_model` | 모델 호출 전 매번 | 가드레일, 히스토리 정리, `jump_to` |
| `wrap_model_call` | 모델 호출 감싸기 | 프롬프트/tool 동적 교체, 폴백, 재시도 |
| `after_model` | 모델 응답 후 매번 | 출력 검증/후처리 |
| `wrap_tool_call` | tool 실행 감싸기 | tool 재시도, 결과 가공, 차단 |
| `after_agent` | 실행 종료 시 1회 | 로깅, 기억 저장 |


**기본 문법**
```python
from langchain.agents.middleware import Runtime, ...

# before_agent, after_agent, before_model, after_model
@before_model(can_jump_to=["end"])
def myfn(state: langchain.agents.middleware.AgentState, runtime: Runtime) -> dict:
    ...

# wrap_model_call
@wrap_model_call
def myfn(
    request: langchain.agents.middleware.ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse] # 다음 단계
) -> ModelResponse:
    request = request.override(...)
    return handler(request) # 다음단계 실행

# wrap_tool_call
@wrap_tool_call
def retry_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command]
) -> ToolMessage | Command:
    for attempt in range(3):
        try:
            # calling the tool
            return handler(request)
        ...
    return ToolMessage(
        content="tool 호출이 계속 실패했습니다.",
        tool_call_id=request.tool_call["id"],
        status="error",
    )
```

**Guardrail 스타일 예시**
- `can_jump_to`: 그래프 구조 상 도달하지 못하는 곳 가기 가능
```python
@before_model(can_jump_to=["end"])
def guardrail(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    text = str(state["messages"][-1].content)
    if any(word in text for word in BLOCKED):
        print("[before_model] 차단 -> jump_to=end")
        return {
            "messages": [AIMessage("보안 정책상 답변할 수 없습니다.")],
            "jump_to": "end",
        }
    return None

```


## 5. Durable Execution
Checkpointer 위에서 "중간에 죽어도 이어서 실행"을 보장
- 재시도 기준은 '노드' (완료된 노드 스킵, 실패한 노드 처음부터 실행)


| 도구 | 유즈케이스 |
| --- | --- |
| `graph.invoke(None, config)` | 마지막 체크포인트부터 재개 |
| `RetryPolicy` | 노드 단위 자동 재시도 |
| `CachePolicy` + `compile(cache=...)` | 같은 입력이면 노드 재실행 생략 |
| `durability` | 체크포인트 저장 시점 (`"exit"`/`"async"`/`"sync"`) |
| `recursion_limit` | super-step 상한 (무한루프 차단) |

**일반 재시도**
```python
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "order-1"}}

try:
    graph.invoke({"log": []}, config)  # charge 노드에서 실패
except RuntimeError as e:
    print(graph.get_state(config).values) # {'log': ['재고 확보']}
    print(graph.get_state(config).next)   # ('charge',)

# 입력을 None으로 주면 마지막 체크포인트부터 이어서 실행
graph.invoke(None, config)
```

**`RetryPolicy` (노드 단위 재시도)**
- add_node 시점에 재시도 규칙 정의 (그래프 단위는 x)
- `stream_mode="updates"`로 스트리밍할 때 chunk는 1개만 발생 (동일한 Task)
```python
from langgraph.types import RetryPolicy

builder.add_node(
    "flaky",
    flaky,
    retry_policy=RetryPolicy(max_attempts=5, initial_interval=0.05, retry_on=ConnectionError),
)
...

for chunk in graph.stream({"result": ""}, stream_mode="updates"):
    print("[stream]", chunk)
```

**`CachePolicy` (같은 입력이면 재실행 생략)**
- 노드 단위, 그래프 단위 가능
```python
from langgraph.cache.memory import InMemoryCache
from langgraph.types import CachePolicy

builder.add_node("embed", embed, cache_policy=CachePolicy(ttl=60))
graph = builder.compile(cache=InMemoryCache())

-> 1회차: 0.502s (실제 실행 횟수=1)
   2회차: 0.001s (실제 실행 횟수=1)
```

**`durability`와의 관계**
- graph.invoke시 durability `async` (기본), `sync`, `exit` 가능
- `exit`은 체크포인트가 남지 않아 time travel 불가
```python
graph.invoke(state, config, durability="sync") # "exit", "async"(기본값), "sync"

-> 3개 노드 중 마지막에서 실패한 경우
exit  -> next=('step3',) 누적 체크포인트=1
async -> next=('step3',) 누적 체크포인트=4
sync  -> next=('step3',) 누적 체크포인트=4
```

**`recursion_limit` (무한 루프 차단)**
- super-step 수의 상한, 초과하면 `GraphRecursionError`
- 에이전트의 모델 호출 횟수 제한은 `ModelCallLimitMiddleware`가 더 직관적
```python
graph.invoke({"n": 0}, {"recursion_limit": 10})
# GraphRecursionError: Recursion limit of 10 reached without hitting a stop condition...
```

## 6. Streaming
그래프 실행 중간 결과물을 스트리밍 받기
- `graph.stream(..., stream_mode=...)

| mode | yield 대상 |
| --- | --- |
| `values` | 매 step 이후의 전체 state |
| `updates` | 각 노드가 만든 변경분만 (`{노드명: 반환값}`) |
| `messages` | LLM 토큰 청크 + metadata 튜플 |
| `custom` | `get_stream_writer()`로 직접 write한 값 |
| `debug` / `tasks` / `checkpoints` | task 시작·종료, 체크포인트 스냅샷 |

**여러 모드 동시 사용**
- 리스트로 주면 `(mode, chunk)` 튜플로 나옴
```python
for mode, chunk in agent.stream(query, stream_mode=["updates", "custom", "messages"]):
    ...
```

**`messages` (토큰 스트리밍)**
- `(message_chunk, metadata)` 튜플, `metadata["langgraph_node"] / ["tags"]`로 출처 구분
- tool 호출 인자도 `chunk.tool_call_chunks`로 조각조각 옴
```python
for chunk, metadata in agent.stream(query, stream_mode="messages"):
    print(chunk.content, metadata["langgraph_node"])

-> [{'name': 'get_weather', 'args': None, 'index': 0, ...}]
   [{'name': None, 'args': '{"city": "', 'index': 0, ...}]
```

**LLM별 필터링**
- `with_config(tags=[...])`로 표시해두고 metadata의 tags로 거름
- `TAG_NOSTREAM`(`"nostream"`)을 붙이면 그 호출은 `messages`에 아예 안 나옴
```python
from langgraph.constants import TAG_NOSTREAM

silent = model.with_config(tags=[TAG_NOSTREAM])
```

**`custom` (tool 진행률)**
- `get_stream_writer`를 통해 tool 내부 상황을 직접 스트리밍
```python
from langgraph.config import get_stream_writer

@tool
def crawl_pages(topic: str) -> str:
    writer = get_stream_writer()
    writer({"progress": f"{topic} 1/3 페이지 수집 중"})
```

**subgraph**
- 기본은 부모 이벤트만, `subgraphs=True`면 `(namespace, chunk)`
- len(namespace)가 현재 depth
```python
for ns, chunk in graph.stream(state, stream_mode="updates", subgraphs=True):
    print(ns, chunk)

-> ('writer:9db9ee26-...',) {'draft': {'draft': '스트리밍 초안'}}
   () {'writer': {...}}
```
- namespace는 각 레벨의 `"노드명:task_id"`가 쌓인 튜플 -> `len(ns)`가 depth, 최상위는 `()`
```python
depth=2 path=['outer', 'mid'] -> {'inner_a': {'draft': 'x a'}}
depth=1 path=['outer']        -> {'mid': {...}}
depth=0 path=[]               -> {'outer': {...}}
```

**기타**
- 중단이 발생하면 스트림 마지막에 `__interrupt__` 청크
- async는 `astream`, LangChain 컴포넌트 단위 이벤트는 `astream_events`
