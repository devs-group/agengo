package agengo

import (
	"encoding/json"
	"testing"
	"time"
)

// --- Test helpers ---

func testModel() Model {
	return Model{
		ID:            "mock",
		Name:          "mock",
		API:           "openai-completions",
		Provider:      "openai",
		BaseURL:       "https://example.invalid",
		Reasoning:     false,
		InputTypes:    []string{"text"},
		ContextWindow: 8192,
		MaxTokens:     2048,
	}
}

func testAssistantMessage(content []AssistantContent, stop StopReason) *AssistantMessage {
	return &AssistantMessage{
		Content:    content,
		API:        "openai-completions",
		Provider:   "openai",
		Model:      "mock",
		Usage:      ZeroUsage(),
		StopReason: stop,
		Timestamp:  time.Now().UnixMilli(),
	}
}

func testUserMessage(text string) *UserMessage {
	return &UserMessage{
		Content:   []Content{&TextContent{Text: text}},
		Timestamp: time.Now().UnixMilli(),
	}
}

func identityConverter(messages []Message) ([]Message, error) {
	var result []Message
	for _, m := range messages {
		switch m.MessageRole() {
		case "user", "assistant", "toolResult":
			result = append(result, m)
		}
	}
	return result, nil
}

// mockStreamFn creates a StreamFn that returns predetermined assistant messages.
// Each call returns the next message in the sequence.
func mockStreamFn(responses ...*AssistantMessage) StreamFn {
	callIndex := 0
	return func(model Model, ctx Context, opts StreamOptions) *EventStream[AssistantMessageEvent, *AssistantMessage] {
		stream := NewEventStream[AssistantMessageEvent, *AssistantMessage](
			func(e AssistantMessageEvent) bool {
				return e.StreamEventType() == "done" || e.StreamEventType() == "error"
			},
			func(e AssistantMessageEvent) *AssistantMessage {
				switch ev := e.(type) {
				case *StreamDoneEvent:
					return ev.FinalMessage
				case *StreamErrorEvent:
					return ev.ErrorResult
				}
				return nil
			},
		)

		go func() {
			var msg *AssistantMessage
			if callIndex < len(responses) {
				msg = responses[callIndex]
			} else {
				msg = testAssistantMessage([]AssistantContent{&TextContent{Text: "fallback"}}, StopReasonStop)
			}
			callIndex++

			stream.Push(&StreamDoneEvent{Reason: msg.StopReason, FinalMessage: msg})
			stream.End()
		}()

		return stream
	}
}

// --- agentLoop Tests ---

func TestAgentLoop_BasicTextResponse(t *testing.T) {
	ctx := &AgentContext{
		SystemPrompt: "You are helpful.",
		Messages:     []Message{},
		Tools:        []AgentTool{},
	}

	userPrompt := testUserMessage("Hello")

	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
	}

	assistantMsg := testAssistantMessage(
		[]AssistantContent{&TextContent{Text: "Hi there!"}},
		StopReasonStop,
	)
	streamFn := mockStreamFn(assistantMsg)

	stream := AgentLoop([]Message{userPrompt}, ctx, config, nil, streamFn)

	var events []AgentEvent
	for event := range stream.Events() {
		events = append(events, event)
	}

	messages := stream.Result()

	// Should have user message and assistant message
	if len(messages) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(messages))
	}
	if messages[0].MessageRole() != "user" {
		t.Errorf("expected first message to be user, got %q", messages[0].MessageRole())
	}
	if messages[1].MessageRole() != "assistant" {
		t.Errorf("expected second message to be assistant, got %q", messages[1].MessageRole())
	}

	// Verify event sequence
	eventTypes := make([]string, len(events))
	for i, e := range events {
		eventTypes[i] = e.EventType()
	}

	assertContains(t, eventTypes, "agent_start")
	assertContains(t, eventTypes, "turn_start")
	assertContains(t, eventTypes, "message_start")
	assertContains(t, eventTypes, "message_end")
	assertContains(t, eventTypes, "turn_end")
	assertContains(t, eventTypes, "agent_end")
}

func TestAgentLoop_CustomMessageConversion(t *testing.T) {
	// Simulate a custom message type that gets filtered out
	type customMessage struct {
		text      string
		timestamp int64
	}

	// Create a wrapper that implements Message interface
	customMsg := &customMessageImpl{text: "notification", timestamp: time.Now().UnixMilli()}

	ctx := &AgentContext{
		SystemPrompt: "You are helpful.",
		Messages:     []Message{customMsg},
		Tools:        []AgentTool{},
	}

	userPrompt := testUserMessage("Hello")

	var convertedMessages []Message
	config := AgentLoopConfig{
		Model: testModel(),
		ConvertToLLM: func(messages []Message) ([]Message, error) {
			var result []Message
			for _, m := range messages {
				if m.MessageRole() != "custom" {
					if m.MessageRole() == "user" || m.MessageRole() == "assistant" || m.MessageRole() == "toolResult" {
						result = append(result, m)
					}
				}
			}
			convertedMessages = result
			return result, nil
		},
	}

	assistantMsg := testAssistantMessage(
		[]AssistantContent{&TextContent{Text: "Response"}},
		StopReasonStop,
	)
	streamFn := mockStreamFn(assistantMsg)

	stream := AgentLoop([]Message{userPrompt}, ctx, config, nil, streamFn)
	for range stream.Events() {
	}

	// The custom message should have been filtered out
	if len(convertedMessages) != 1 {
		t.Fatalf("expected 1 converted message (only user), got %d", len(convertedMessages))
	}
	if convertedMessages[0].MessageRole() != "user" {
		t.Errorf("expected user message, got %q", convertedMessages[0].MessageRole())
	}
}

func TestAgentLoop_TransformContext(t *testing.T) {
	// Pre-fill context with old messages
	ctx := &AgentContext{
		SystemPrompt: "You are helpful.",
		Messages: []Message{
			testUserMessage("old message 1"),
			testAssistantMessage([]AssistantContent{&TextContent{Text: "old response 1"}}, StopReasonStop),
			testUserMessage("old message 2"),
			testAssistantMessage([]AssistantContent{&TextContent{Text: "old response 2"}}, StopReasonStop),
		},
		Tools: []AgentTool{},
	}

	userPrompt := testUserMessage("new message")

	var transformedCount int
	var convertedCount int

	config := AgentLoopConfig{
		Model: testModel(),
		TransformContext: func(messages []Message, signal <-chan struct{}) ([]Message, error) {
			// Keep only last 2 messages (prune old ones)
			if len(messages) > 2 {
				messages = messages[len(messages)-2:]
			}
			transformedCount = len(messages)
			return messages, nil
		},
		ConvertToLLM: func(messages []Message) ([]Message, error) {
			var result []Message
			for _, m := range messages {
				switch m.MessageRole() {
				case "user", "assistant", "toolResult":
					result = append(result, m)
				}
			}
			convertedCount = len(result)
			return result, nil
		},
	}

	assistantMsg := testAssistantMessage(
		[]AssistantContent{&TextContent{Text: "Response"}},
		StopReasonStop,
	)
	streamFn := mockStreamFn(assistantMsg)

	stream := AgentLoop([]Message{userPrompt}, ctx, config, nil, streamFn)
	for range stream.Events() {
	}

	if transformedCount != 2 {
		t.Errorf("expected transformContext to return 2 messages, got %d", transformedCount)
	}
	if convertedCount != 2 {
		t.Errorf("expected convertToLLM to receive 2 messages, got %d", convertedCount)
	}
}

func TestAgentLoop_ToolExecution(t *testing.T) {
	toolSchema := json.RawMessage(`{"type":"object","properties":{"value":{"type":"string"}},"required":["value"]}`)
	var executed []string

	tool := AgentTool{
		Name:        "echo",
		Label:       "Echo",
		Description: "Echo tool",
		Parameters:  toolSchema,
		Execute: func(toolCallID string, params map[string]any, signal <-chan struct{}, onUpdate AgentToolUpdateCallback) (*AgentToolResult, error) {
			v := params["value"].(string)
			executed = append(executed, v)
			return &AgentToolResult{
				Content: []Content{&TextContent{Text: "echoed: " + v}},
				Details: map[string]any{"value": v},
			}, nil
		},
	}

	ctx := &AgentContext{
		SystemPrompt: "",
		Messages:     []Message{},
		Tools:        []AgentTool{tool},
	}

	userPrompt := testUserMessage("echo something")

	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
	}

	// First response has tool call, second is final
	toolCallMsg := testAssistantMessage(
		[]AssistantContent{&ToolCall{ID: "tool-1", Name: "echo", Arguments: map[string]any{"value": "hello"}}},
		StopReasonToolUse,
	)
	finalMsg := testAssistantMessage(
		[]AssistantContent{&TextContent{Text: "done"}},
		StopReasonStop,
	)

	streamFn := mockStreamFn(toolCallMsg, finalMsg)

	var events []AgentEvent
	stream := AgentLoop([]Message{userPrompt}, ctx, config, nil, streamFn)
	for event := range stream.Events() {
		events = append(events, event)
	}

	// Tool should have been executed
	if len(executed) != 1 || executed[0] != "hello" {
		t.Errorf("expected tool executed with 'hello', got %v", executed)
	}

	// Should have tool execution events
	var foundToolStart, foundToolEnd bool
	for _, e := range events {
		if e.EventType() == "tool_execution_start" {
			foundToolStart = true
		}
		if e.EventType() == "tool_execution_end" {
			te := e.(*ToolExecutionEndEvent)
			foundToolEnd = true
			if te.IsError {
				t.Error("expected tool execution to succeed")
			}
		}
	}
	if !foundToolStart {
		t.Error("expected tool_execution_start event")
	}
	if !foundToolEnd {
		t.Error("expected tool_execution_end event")
	}
}

func TestAgentLoop_SteeringSkipsRemainingTools(t *testing.T) {
	toolSchema := json.RawMessage(`{"type":"object","properties":{"value":{"type":"string"}},"required":["value"]}`)
	var executed []string

	tool := AgentTool{
		Name:        "echo",
		Label:       "Echo",
		Description: "Echo tool",
		Parameters:  toolSchema,
		Execute: func(toolCallID string, params map[string]any, signal <-chan struct{}, onUpdate AgentToolUpdateCallback) (*AgentToolResult, error) {
			v := params["value"].(string)
			executed = append(executed, v)
			return &AgentToolResult{
				Content: []Content{&TextContent{Text: "ok:" + v}},
				Details: map[string]any{"value": v},
			}, nil
		},
	}

	ctx := &AgentContext{
		SystemPrompt: "",
		Messages:     []Message{},
		Tools:        []AgentTool{tool},
	}

	userPrompt := testUserMessage("start")
	interruptMsg := testUserMessage("interrupt")

	steeringDelivered := false
	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
		GetSteeringMessages: func() ([]Message, error) {
			// Return steering message after first tool executes
			if len(executed) == 1 && !steeringDelivered {
				steeringDelivered = true
				return []Message{interruptMsg}, nil
			}
			return nil, nil
		},
	}

	// First response has TWO tool calls, second is final
	twoToolsMsg := testAssistantMessage(
		[]AssistantContent{
			&ToolCall{ID: "tool-1", Name: "echo", Arguments: map[string]any{"value": "first"}},
			&ToolCall{ID: "tool-2", Name: "echo", Arguments: map[string]any{"value": "second"}},
		},
		StopReasonToolUse,
	)
	finalMsg := testAssistantMessage(
		[]AssistantContent{&TextContent{Text: "done"}},
		StopReasonStop,
	)

	var sawInterruptInContext bool
	callIndex := 0
	streamFn := func(model Model, ctx Context, opts StreamOptions) *EventStream[AssistantMessageEvent, *AssistantMessage] {
		// Check if interrupt is in context on second call
		if callIndex == 1 {
			for _, m := range ctx.Messages {
				if um, ok := m.(*UserMessage); ok {
					for _, c := range um.Content {
						if tc, ok := c.(*TextContent); ok && tc.Text == "interrupt" {
							sawInterruptInContext = true
						}
					}
				}
			}
		}

		var msg *AssistantMessage
		if callIndex == 0 {
			msg = twoToolsMsg
		} else {
			msg = finalMsg
		}
		callIndex++

		stream := NewEventStream[AssistantMessageEvent, *AssistantMessage](
			func(e AssistantMessageEvent) bool {
				return e.StreamEventType() == "done" || e.StreamEventType() == "error"
			},
			func(e AssistantMessageEvent) *AssistantMessage {
				if ev, ok := e.(*StreamDoneEvent); ok {
					return ev.FinalMessage
				}
				if ev, ok := e.(*StreamErrorEvent); ok {
					return ev.ErrorResult
				}
				return nil
			},
		)

		go func() {
			stream.Push(&StreamDoneEvent{Reason: msg.StopReason, FinalMessage: msg})
			stream.End()
		}()

		return stream
	}

	var events []AgentEvent
	stream := AgentLoop([]Message{userPrompt}, ctx, config, nil, streamFn)
	for event := range stream.Events() {
		events = append(events, event)
	}

	// Only first tool should have executed
	if len(executed) != 1 || executed[0] != "first" {
		t.Errorf("expected only 'first' tool executed, got %v", executed)
	}

	// Second tool should be skipped (isError = true)
	var toolEnds []*ToolExecutionEndEvent
	for _, e := range events {
		if te, ok := e.(*ToolExecutionEndEvent); ok {
			toolEnds = append(toolEnds, te)
		}
	}
	if len(toolEnds) != 2 {
		t.Fatalf("expected 2 tool_execution_end events, got %d", len(toolEnds))
	}
	if toolEnds[0].IsError {
		t.Error("first tool should not be error")
	}
	if !toolEnds[1].IsError {
		t.Error("second tool should be skipped (isError)")
	}

	// Interrupt message should be in context
	if !sawInterruptInContext {
		t.Error("expected interrupt message in context for second LLM call")
	}
}

func TestAgentLoop_FollowUpMessages(t *testing.T) {
	ctx := &AgentContext{
		SystemPrompt: "",
		Messages:     []Message{},
		Tools:        []AgentTool{},
	}

	userPrompt := testUserMessage("start")
	followUpMsg := testUserMessage("follow up")

	followUpDelivered := false
	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
		GetFollowUpMessages: func() ([]Message, error) {
			if !followUpDelivered {
				followUpDelivered = true
				return []Message{followUpMsg}, nil
			}
			return nil, nil
		},
	}

	callIndex := 0
	streamFn := func(model Model, ctx Context, opts StreamOptions) *EventStream[AssistantMessageEvent, *AssistantMessage] {
		var msg *AssistantMessage
		if callIndex == 0 {
			msg = testAssistantMessage([]AssistantContent{&TextContent{Text: "first response"}}, StopReasonStop)
		} else {
			msg = testAssistantMessage([]AssistantContent{&TextContent{Text: "follow up response"}}, StopReasonStop)
		}
		callIndex++

		stream := NewEventStream[AssistantMessageEvent, *AssistantMessage](
			func(e AssistantMessageEvent) bool {
				return e.StreamEventType() == "done" || e.StreamEventType() == "error"
			},
			func(e AssistantMessageEvent) *AssistantMessage {
				if ev, ok := e.(*StreamDoneEvent); ok {
					return ev.FinalMessage
				}
				if ev, ok := e.(*StreamErrorEvent); ok {
					return ev.ErrorResult
				}
				return nil
			},
		)

		go func() {
			stream.Push(&StreamDoneEvent{Reason: msg.StopReason, FinalMessage: msg})
			stream.End()
		}()

		return stream
	}

	stream := AgentLoop([]Message{userPrompt}, ctx, config, nil, streamFn)
	for range stream.Events() {
	}

	messages := stream.Result()

	// Should have: user prompt, first response, follow-up, follow-up response
	if len(messages) < 4 {
		t.Fatalf("expected at least 4 messages, got %d", len(messages))
	}

	// Verify the follow-up message is present
	foundFollowUp := false
	for _, m := range messages {
		if um, ok := m.(*UserMessage); ok {
			for _, c := range um.Content {
				if tc, ok := c.(*TextContent); ok && tc.Text == "follow up" {
					foundFollowUp = true
				}
			}
		}
	}
	if !foundFollowUp {
		t.Error("expected follow-up message in result messages")
	}
}

func TestAgentLoop_ErrorStopReason(t *testing.T) {
	ctx := &AgentContext{
		SystemPrompt: "",
		Messages:     []Message{},
		Tools:        []AgentTool{},
	}

	userPrompt := testUserMessage("Hello")

	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
	}

	errMessage := "something went wrong"
	errorMsg := &AssistantMessage{
		Content:      []AssistantContent{&TextContent{Text: ""}},
		API:          "openai-completions",
		Provider:     "openai",
		Model:        "mock",
		Usage:        ZeroUsage(),
		StopReason:   StopReasonError,
		ErrorMessage: &errMessage,
		Timestamp:    time.Now().UnixMilli(),
	}

	streamFn := mockStreamFn(errorMsg)

	stream := AgentLoop([]Message{userPrompt}, ctx, config, nil, streamFn)

	var events []AgentEvent
	for event := range stream.Events() {
		events = append(events, event)
	}

	// Should end after error
	var foundAgentEnd bool
	for _, e := range events {
		if e.EventType() == "agent_end" {
			foundAgentEnd = true
		}
	}
	if !foundAgentEnd {
		t.Error("expected agent_end event after error")
	}
}

func TestAgentLoop_ToolNotFound(t *testing.T) {
	ctx := &AgentContext{
		SystemPrompt: "",
		Messages:     []Message{},
		Tools:        []AgentTool{}, // No tools registered
	}

	userPrompt := testUserMessage("use tool")

	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
	}

	// Assistant tries to call a tool that doesn't exist
	toolCallMsg := testAssistantMessage(
		[]AssistantContent{&ToolCall{ID: "tc1", Name: "nonexistent", Arguments: map[string]any{}}},
		StopReasonToolUse,
	)
	finalMsg := testAssistantMessage(
		[]AssistantContent{&TextContent{Text: "done"}},
		StopReasonStop,
	)

	streamFn := mockStreamFn(toolCallMsg, finalMsg)

	var events []AgentEvent
	stream := AgentLoop([]Message{userPrompt}, ctx, config, nil, streamFn)
	for event := range stream.Events() {
		events = append(events, event)
	}

	// Tool execution should have error
	var foundToolEndError bool
	for _, e := range events {
		if te, ok := e.(*ToolExecutionEndEvent); ok {
			if te.IsError {
				foundToolEndError = true
			}
		}
	}
	if !foundToolEndError {
		t.Error("expected tool_execution_end with isError for missing tool")
	}
}

// --- agentLoopContinue Tests ---

func TestAgentLoopContinue_EmptyContext(t *testing.T) {
	ctx := &AgentContext{
		SystemPrompt: "You are helpful.",
		Messages:     []Message{},
		Tools:        []AgentTool{},
	}

	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
	}

	defer func() {
		if r := recover(); r == nil {
			t.Error("expected panic for empty context")
		}
	}()

	AgentLoopContinue(ctx, config, nil, nil)
}

func TestAgentLoopContinue_AssistantLastMessage(t *testing.T) {
	ctx := &AgentContext{
		SystemPrompt: "You are helpful.",
		Messages: []Message{
			testUserMessage("Hello"),
			testAssistantMessage([]AssistantContent{&TextContent{Text: "Hi"}}, StopReasonStop),
		},
		Tools: []AgentTool{},
	}

	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
	}

	defer func() {
		if r := recover(); r == nil {
			t.Error("expected panic for assistant as last message")
		}
	}()

	AgentLoopContinue(ctx, config, nil, nil)
}

func TestAgentLoopContinue_FromUserMessage(t *testing.T) {
	userMsg := testUserMessage("Hello")
	ctx := &AgentContext{
		SystemPrompt: "You are helpful.",
		Messages:     []Message{userMsg},
		Tools:        []AgentTool{},
	}

	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
	}

	assistantMsg := testAssistantMessage(
		[]AssistantContent{&TextContent{Text: "Response"}},
		StopReasonStop,
	)
	streamFn := mockStreamFn(assistantMsg)

	var events []AgentEvent
	stream := AgentLoopContinue(ctx, config, nil, streamFn)
	for event := range stream.Events() {
		events = append(events, event)
	}

	messages := stream.Result()

	// Should only return new messages (assistant response)
	if len(messages) != 1 {
		t.Fatalf("expected 1 new message, got %d", len(messages))
	}
	if messages[0].MessageRole() != "assistant" {
		t.Errorf("expected assistant message, got %q", messages[0].MessageRole())
	}

	// Should NOT have user message events
	messageEndEvents := 0
	for _, e := range events {
		if e.EventType() == "message_end" {
			me := e.(*MessageEndEvent)
			if me.Message.MessageRole() == "user" {
				t.Error("should not emit user message events in continue mode")
			}
			messageEndEvents++
		}
	}
	if messageEndEvents != 1 {
		t.Errorf("expected 1 message_end event (assistant only), got %d", messageEndEvents)
	}
}

func TestAgentLoopContinue_FromToolResult(t *testing.T) {
	toolResult := &ToolResultMessage{
		ToolCallID: "tc1",
		ToolName:   "search",
		Content:    []Content{&TextContent{Text: "result"}},
		IsError:    false,
		Timestamp:  time.Now().UnixMilli(),
	}

	ctx := &AgentContext{
		SystemPrompt: "You are helpful.",
		Messages: []Message{
			testUserMessage("search for x"),
			testAssistantMessage(
				[]AssistantContent{&ToolCall{ID: "tc1", Name: "search", Arguments: map[string]any{}}},
				StopReasonToolUse,
			),
			toolResult,
		},
		Tools: []AgentTool{},
	}

	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
	}

	assistantMsg := testAssistantMessage(
		[]AssistantContent{&TextContent{Text: "Found the result"}},
		StopReasonStop,
	)
	streamFn := mockStreamFn(assistantMsg)

	stream := AgentLoopContinue(ctx, config, nil, streamFn)
	for range stream.Events() {
	}

	messages := stream.Result()
	if len(messages) != 1 {
		t.Fatalf("expected 1 new message, got %d", len(messages))
	}
	if messages[0].MessageRole() != "assistant" {
		t.Errorf("expected assistant message, got %q", messages[0].MessageRole())
	}
}

func TestAgentLoopContinue_CustomMessageAsLast(t *testing.T) {
	customMsg := &customMessageImpl{text: "hook content", timestamp: time.Now().UnixMilli()}

	ctx := &AgentContext{
		SystemPrompt: "You are helpful.",
		Messages:     []Message{customMsg},
		Tools:        []AgentTool{},
	}

	config := AgentLoopConfig{
		Model: testModel(),
		ConvertToLLM: func(messages []Message) ([]Message, error) {
			var result []Message
			for _, m := range messages {
				if cm, ok := m.(*customMessageImpl); ok {
					result = append(result, &UserMessage{
						Content:   []Content{&TextContent{Text: cm.text}},
						Timestamp: cm.timestamp,
					})
				} else if m.MessageRole() == "user" || m.MessageRole() == "assistant" || m.MessageRole() == "toolResult" {
					result = append(result, m)
				}
			}
			return result, nil
		},
	}

	assistantMsg := testAssistantMessage(
		[]AssistantContent{&TextContent{Text: "Response to custom"}},
		StopReasonStop,
	)
	streamFn := mockStreamFn(assistantMsg)

	// Should not panic - custom message role != "assistant"
	stream := AgentLoopContinue(ctx, config, nil, streamFn)
	for range stream.Events() {
	}

	messages := stream.Result()
	if len(messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(messages))
	}
}

func TestAgentLoop_AbortSignal(t *testing.T) {
	ctx := &AgentContext{
		SystemPrompt: "",
		Messages:     []Message{},
		Tools:        []AgentTool{},
	}

	userPrompt := testUserMessage("Hello")

	config := AgentLoopConfig{
		Model:        testModel(),
		ConvertToLLM: identityConverter,
	}

	signal := make(chan struct{})
	close(signal) // Already cancelled

	errMsg := "aborted"
	abortedMsg := &AssistantMessage{
		Content:      []AssistantContent{&TextContent{Text: ""}},
		API:          "openai-completions",
		Provider:     "openai",
		Model:        "mock",
		Usage:        ZeroUsage(),
		StopReason:   StopReasonAborted,
		ErrorMessage: &errMsg,
		Timestamp:    time.Now().UnixMilli(),
	}

	streamFn := mockStreamFn(abortedMsg)

	stream := AgentLoop([]Message{userPrompt}, ctx, config, signal, streamFn)
	for range stream.Events() {
	}

	messages := stream.Result()
	// Should still produce messages (the aborted response)
	if len(messages) < 1 {
		t.Fatal("expected at least 1 message")
	}
}

// --- Custom message type for testing ---

type customMessageImpl struct {
	text      string
	timestamp int64
}

func (m *customMessageImpl) MessageRole() string { return "custom" }

// --- Helper ---

func assertContains(t *testing.T, slice []string, value string) {
	t.Helper()
	for _, s := range slice {
		if s == value {
			return
		}
	}
	t.Errorf("expected slice to contain %q, got %v", value, slice)
}
