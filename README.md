# agengo

Go agent runtime with tool calling, streaming, and state management. Zero dependencies.

## Install

```sh
go get github.com/devs-group/agengo
```

## Quick Start

```go
agent := agengo.NewAgent(agengo.AgentOptions{
    StreamFn: myStreamFn, // your LLM provider (LiteLLM, langchaingo, etc.)
    InitialState: &agengo.AgentState{
        SystemPrompt: "You are a helpful assistant.",
        Model:        agengo.Model{ID: "gpt-4o", Provider: "litellm"},
    },
})

agent.SetTools([]agengo.AgentTool{searchTool, calcTool})

err := agent.Prompt("What is the weather in Berlin?")
```

## Architecture

```
User Input
  ↓
AgentMessage[]
  ↓  transformContext()  — prune, inject external context
  ↓  convertToLLM()     — filter custom messages for the LLM
  ↓
LLM Call (via StreamFn)
  ↓
Tool Execution (sequential, with steering checks)
  ↓
Next Turn (or follow-up / steering)
```

## Usage

### Agent

```go
agent := agengo.NewAgent(agengo.AgentOptions{
    StreamFn:     myStreamFn,
    ConvertToLLM: agengo.DefaultConvertToLLM,
    SessionID:    agengo.StringPtr("session-1"),
})

// Send a prompt
agent.Prompt("Hello")

// Send with images
agent.PromptWithImages("Describe this", []agengo.ImageContent{
    {Data: base64Data, MimeType: "image/png"},
})

// Continue from existing context
agent.Continue()
```

### Tools

```go
tool := agengo.AgentTool{
    Name:        "search",
    Label:       "Web Search",
    Description: "Search the web for information",
    Parameters:  json.RawMessage(`{
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"]
    }`),
    Execute: func(id string, params map[string]any, signal <-chan struct{}, onUpdate agengo.AgentToolUpdateCallback) (*agengo.AgentToolResult, error) {
        query := params["query"].(string)
        result := doSearch(query)
        return &agengo.AgentToolResult{
            Content: []agengo.Content{&agengo.TextContent{Text: result}},
            Details: map[string]any{"query": query},
        }, nil
    },
}
```

### Events

```go
unsubscribe := agent.Subscribe(func(e agengo.AgentEvent) {
    switch e.EventType() {
    case "message_start":
        fmt.Println("streaming started")
    case "message_update":
        // partial content during streaming
    case "tool_execution_start":
        ev := e.(*agengo.ToolExecutionStartEvent)
        fmt.Printf("calling tool: %s\n", ev.ToolName)
    case "agent_end":
        fmt.Println("done")
    }
})
defer unsubscribe()
```

### Steering & Follow-up

```go
// Interrupt the agent mid-tool-execution (skips remaining tools)
agent.Steer(userMessage)

// Queue a message for after the agent finishes
agent.FollowUp(followUpMessage)

// Control delivery mode
agent.SetSteeringMode("all")        // or "one-at-a-time" (default)
agent.SetFollowUpMode("one-at-a-time")
```

### Abort & Lifecycle

```go
agent.Abort()       // cancel current operation
agent.WaitForIdle() // block until done
agent.Reset()       // clear all state and queues
```

### Low-Level Loop

For direct control without the Agent wrapper:

```go
stream := agengo.AgentLoop(prompts, context, config, signal, streamFn)

for event := range stream.Events() {
    // handle events
}

messages := stream.Result()
```

### Proxy Streaming

Route LLM calls through a server via SSE:

```go
stream := agengo.StreamProxy(model, ctx, agengo.ProxyStreamOptions{
    AuthToken: "bearer-token",
    ProxyURL:  "https://genai.example.com",
})
```

## Connecting to LLM Providers

agengo has no LLM provider built in. You supply a `StreamFn` that calls your provider and returns an `EventStream`. This works with LiteLLM, langchaingo, or direct API calls.

```go
func myStreamFn(model agengo.Model, ctx agengo.Context, opts agengo.StreamOptions) *agengo.EventStream[agengo.AssistantMessageEvent, *agengo.AssistantMessage] {
    stream := agengo.NewEventStream[agengo.AssistantMessageEvent, *agengo.AssistantMessage](
        func(e agengo.AssistantMessageEvent) bool {
            return e.StreamEventType() == "done" || e.StreamEventType() == "error"
        },
        func(e agengo.AssistantMessageEvent) *agengo.AssistantMessage {
            if ev, ok := e.(*agengo.StreamDoneEvent); ok { return ev.FinalMessage }
            if ev, ok := e.(*agengo.StreamErrorEvent); ok { return ev.ErrorResult }
            return nil
        },
    )

    go func() {
        // Call your LLM provider here
        // Push streaming events: StreamTextDeltaEvent, etc.
        // Finish with StreamDoneEvent or StreamErrorEvent
        stream.End()
    }()

    return stream
}
```

## Package Structure

```
agengo/
├── types.go          — Messages, content, events, model, state, tools
├── eventstream.go    — Generic EventStream[T, R] with channels
├── validation.go     — Tool argument validation, streaming JSON parser
├── agentloop.go      — AgentLoop / AgentLoopContinue core functions
├── agent.go          — Agent struct with full state management
└── proxy.go          — SSE proxy streaming
```

## Test

```sh
go test ./...                  # run tests
go test -cover ./...           # with coverage (85.7%)
go test -race ./...            # with race detector
```

## License

MIT
