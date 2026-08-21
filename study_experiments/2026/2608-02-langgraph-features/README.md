# 2608-02-langgraph-features
LangGraph (LangChain) 쪽 기능들을 테스트 한다

| 주제 | 설명 | 노트북 |
| --- | --- | --- |
| HITL (Human in the Loop) Middleware | `HumanInTheLoopMiddleware`를 통해 사람 선택 반영 | [1-hitl-middleware](./1-hitl-middleware.ipynb) |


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