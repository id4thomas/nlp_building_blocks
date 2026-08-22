# 2608-02-langgraph-features
LangGraph (LangChain) 쪽 기능들을 테스트 한다

| 주제 | 설명 | 노트북 |
| --- | --- | --- |
| HITL (Human in the Loop) Middleware | `HumanInTheLoopMiddleware`를 통해 사람 선택 반영 | [1-hitl-middleware](./1-hitl-middleware.ipynb) |
| Interrupt & Resume | `interrupt`, `Command(resume=...)`로 직접 HITL 구현 | [2-interrupt-resume](./2-interrupt-resume.ipynb) |


## 1. HITL (Human in the Loop) Middleware
`HumanInTheLoopMiddleware`를 통해 사람고 상호작용


**Middleware 선언:**
- `create_agent`시 middleware로 제공
- `interrupt_on`에 hitl을 적용할 tool 명칭별로 고려할 경우 선언
    - ex. `"mytool": {"allowed_decisions": ["approve", "reject"]}`
- 가능한 옵션은 `["approve", "edit", "reject", "respond"]`으로 정해져 있음
```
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
```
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
```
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
```
from langgraph.types import interrupt

@tool
def mytool(...):
    received_input = interrupt({somekey: somevalue})
    # do something
    ...
```

**agent.invoke시 result**
```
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
```
result = agent.invoke(
    Command(resume=전달할데이터),
    {"configurable": {"thread_id": resume위한구분값}}
)
```


**1개의 tool에서 N번 interrupt 하는 경우**
- 각 단계에서 각각 interrupt된다
- 매 interrupt마다 tool은 새로 시작되지만 앞에 답한 interrupt는 넘어간다
    - 
```
@tool
def sometool(...):
    val1 = interrupt({...})
    val2 = interrupt({...})

# 실행
```

**여러 interrupt가 동시에 발생한 경우 (tool 병렬 호출)**
```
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