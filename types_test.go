package agengo

import (
	"encoding/json"
	"testing"
	"time"
)

// --- Content Types ---

func TestTextContent(t *testing.T) {
	tc := TextContent{Text: "hello world"}
	if tc.ContentType() != "text" {
		t.Errorf("expected content type 'text', got %q", tc.ContentType())
	}
	if tc.Text != "hello world" {
		t.Errorf("expected text 'hello world', got %q", tc.Text)
	}

	// With signature
	sig := "sig123"
	tc2 := TextContent{Text: "signed", TextSignature: &sig}
	if tc2.TextSignature == nil || *tc2.TextSignature != "sig123" {
		t.Error("expected text signature to be set")
	}
}

func TestImageContent(t *testing.T) {
	ic := ImageContent{Data: "base64data", MimeType: "image/png"}
	if ic.ContentType() != "image" {
		t.Errorf("expected content type 'image', got %q", ic.ContentType())
	}
	if ic.Data != "base64data" {
		t.Errorf("expected data 'base64data', got %q", ic.Data)
	}
	if ic.MimeType != "image/png" {
		t.Errorf("expected mime type 'image/png', got %q", ic.MimeType)
	}
}

func TestThinkingContent(t *testing.T) {
	tc := ThinkingContent{Thinking: "reasoning here"}
	if tc.ContentType() != "thinking" {
		t.Errorf("expected content type 'thinking', got %q", tc.ContentType())
	}

	sig := "thinksig"
	tc2 := ThinkingContent{Thinking: "deep", ThinkingSignature: &sig}
	if tc2.ThinkingSignature == nil || *tc2.ThinkingSignature != "thinksig" {
		t.Error("expected thinking signature to be set")
	}
}

func TestToolCall(t *testing.T) {
	args := map[string]any{"key": "value"}
	tc := ToolCall{ID: "tc1", Name: "search", Arguments: args}
	if tc.ContentType() != "toolCall" {
		t.Errorf("expected content type 'toolCall', got %q", tc.ContentType())
	}
	if tc.ID != "tc1" {
		t.Errorf("expected ID 'tc1', got %q", tc.ID)
	}
	if tc.Name != "search" {
		t.Errorf("expected name 'search', got %q", tc.Name)
	}
	if tc.Arguments["key"] != "value" {
		t.Error("expected arguments to contain key=value")
	}
}

// --- Message Types ---

func TestUserMessage(t *testing.T) {
	now := time.Now().UnixMilli()

	// String content
	m := UserMessage{
		Content:   []Content{&TextContent{Text: "hello"}},
		Timestamp: now,
	}
	if m.MessageRole() != "user" {
		t.Errorf("expected role 'user', got %q", m.MessageRole())
	}
	if m.Timestamp != now {
		t.Errorf("expected timestamp %d, got %d", now, m.Timestamp)
	}
	if len(m.Content) != 1 {
		t.Fatalf("expected 1 content block, got %d", len(m.Content))
	}
	if tc, ok := m.Content[0].(*TextContent); !ok || tc.Text != "hello" {
		t.Error("expected text content 'hello'")
	}

	// Image content
	m2 := UserMessage{
		Content: []Content{
			&TextContent{Text: "look at this"},
			&ImageContent{Data: "abc", MimeType: "image/jpeg"},
		},
		Timestamp: now,
	}
	if len(m2.Content) != 2 {
		t.Fatalf("expected 2 content blocks, got %d", len(m2.Content))
	}
}

func TestAssistantMessage(t *testing.T) {
	now := time.Now().UnixMilli()
	m := AssistantMessage{
		Content: []AssistantContent{
			&TextContent{Text: "hi"},
			&ThinkingContent{Thinking: "hmm"},
		},
		Model:      "gpt-4o",
		Provider:   "openai",
		API:        "openai-completions",
		Usage:      Usage{},
		StopReason: StopReasonStop,
		Timestamp:  now,
	}
	if m.MessageRole() != "assistant" {
		t.Errorf("expected role 'assistant', got %q", m.MessageRole())
	}
	if m.Model != "gpt-4o" {
		t.Errorf("expected model 'gpt-4o', got %q", m.Model)
	}
	if m.StopReason != StopReasonStop {
		t.Errorf("expected stop reason 'stop', got %q", m.StopReason)
	}

	// With error
	errMsg := "something went wrong"
	m2 := AssistantMessage{
		Content:      []AssistantContent{&TextContent{Text: ""}},
		Model:        "gpt-4o",
		Provider:     "openai",
		API:          "openai-completions",
		Usage:        Usage{},
		StopReason:   StopReasonError,
		ErrorMessage: &errMsg,
		Timestamp:    now,
	}
	if m2.ErrorMessage == nil || *m2.ErrorMessage != "something went wrong" {
		t.Error("expected error message to be set")
	}
}

func TestToolResultMessage(t *testing.T) {
	now := time.Now().UnixMilli()
	m := ToolResultMessage{
		ToolCallID: "tc1",
		ToolName:   "search",
		Content:    []Content{&TextContent{Text: "result here"}},
		IsError:    false,
		Timestamp:  now,
	}
	if m.MessageRole() != "toolResult" {
		t.Errorf("expected role 'toolResult', got %q", m.MessageRole())
	}
	if m.ToolCallID != "tc1" {
		t.Errorf("expected tool call ID 'tc1', got %q", m.ToolCallID)
	}
	if m.IsError {
		t.Error("expected isError to be false")
	}

	// With details
	details := map[string]any{"found": true}
	m2 := ToolResultMessage{
		ToolCallID: "tc2",
		ToolName:   "lookup",
		Content:    []Content{&TextContent{Text: "found it"}},
		Details:    details,
		IsError:    false,
		Timestamp:  now,
	}
	if m2.Details == nil {
		t.Error("expected details to be set")
	}
}

// --- StopReason ---

func TestStopReasons(t *testing.T) {
	reasons := []StopReason{
		StopReasonStop,
		StopReasonLength,
		StopReasonToolUse,
		StopReasonError,
		StopReasonAborted,
	}
	expected := []string{"stop", "length", "toolUse", "error", "aborted"}

	for i, r := range reasons {
		if string(r) != expected[i] {
			t.Errorf("expected %q, got %q", expected[i], r)
		}
	}
}

// --- Usage ---

func TestUsage(t *testing.T) {
	u := Usage{
		Input:       100,
		Output:      50,
		CacheRead:   10,
		CacheWrite:  5,
		TotalTokens: 165,
		Cost: UsageCost{
			Input:      0.001,
			Output:     0.002,
			CacheRead:  0.0001,
			CacheWrite: 0.0001,
			Total:      0.0032,
		},
	}
	if u.Input != 100 {
		t.Errorf("expected input 100, got %d", u.Input)
	}
	if u.Cost.Total != 0.0032 {
		t.Errorf("expected total cost 0.0032, got %f", u.Cost.Total)
	}
}

func TestZeroUsage(t *testing.T) {
	u := ZeroUsage()
	if u.Input != 0 || u.Output != 0 || u.TotalTokens != 0 {
		t.Error("expected all zero usage")
	}
	if u.Cost.Total != 0 {
		t.Error("expected zero total cost")
	}
}

// --- Model ---

func TestModel(t *testing.T) {
	m := Model{
		ID:            "gpt-4o",
		Name:          "GPT-4o",
		API:           "openai-completions",
		Provider:      "openai",
		BaseURL:       "https://api.openai.com/v1",
		Reasoning:     false,
		InputTypes:    []string{"text", "image"},
		ContextWindow: 128000,
		MaxTokens:     4096,
		Cost: ModelCost{
			Input:      2.5,
			Output:     10.0,
			CacheRead:  1.25,
			CacheWrite: 2.5,
		},
	}
	if m.ID != "gpt-4o" {
		t.Errorf("expected id 'gpt-4o', got %q", m.ID)
	}
	if m.ContextWindow != 128000 {
		t.Errorf("expected context window 128000, got %d", m.ContextWindow)
	}

	// With headers
	headers := map[string]string{"X-Custom": "val"}
	m2 := Model{
		ID:       "custom",
		Name:     "Custom",
		API:      "openai-completions",
		Provider: "litellm",
		BaseURL:  "http://localhost:4000",
		Headers:  headers,
	}
	if m2.Headers["X-Custom"] != "val" {
		t.Error("expected custom header")
	}
}

// --- ThinkingLevel ---

func TestThinkingLevels(t *testing.T) {
	levels := []ThinkingLevel{
		ThinkingOff,
		ThinkingMinimal,
		ThinkingLow,
		ThinkingMedium,
		ThinkingHigh,
		ThinkingXHigh,
	}
	expected := []string{"off", "minimal", "low", "medium", "high", "xhigh"}

	for i, l := range levels {
		if string(l) != expected[i] {
			t.Errorf("expected %q, got %q", expected[i], l)
		}
	}
}

// --- AgentTool ---

func TestAgentToolDefinition(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}}}`)
	tool := AgentTool{
		Name:        "search",
		Label:       "Web Search",
		Description: "Search the web",
		Parameters:  schema,
		Execute: func(toolCallID string, params map[string]any, signal <-chan struct{}, onUpdate AgentToolUpdateCallback) (*AgentToolResult, error) {
			return &AgentToolResult{
				Content: []Content{&TextContent{Text: "result"}},
				Details: map[string]any{"query": params["query"]},
			}, nil
		},
	}
	if tool.Name != "search" {
		t.Errorf("expected name 'search', got %q", tool.Name)
	}
	if tool.Label != "Web Search" {
		t.Errorf("expected label 'Web Search', got %q", tool.Label)
	}
}

func TestAgentToolExecution(t *testing.T) {
	tool := AgentTool{
		Name:        "echo",
		Label:       "Echo",
		Description: "Echoes input",
		Parameters:  json.RawMessage(`{}`),
		Execute: func(toolCallID string, params map[string]any, signal <-chan struct{}, onUpdate AgentToolUpdateCallback) (*AgentToolResult, error) {
			text := params["text"].(string)
			return &AgentToolResult{
				Content: []Content{&TextContent{Text: "echo: " + text}},
				Details: map[string]any{"echoed": text},
			}, nil
		},
	}
	result, err := tool.Execute("tc1", map[string]any{"text": "hello"}, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Content) != 1 {
		t.Fatalf("expected 1 content block, got %d", len(result.Content))
	}
	tc, ok := result.Content[0].(*TextContent)
	if !ok || tc.Text != "echo: hello" {
		t.Error("expected echoed text")
	}
}

func TestAgentToolWithUpdate(t *testing.T) {
	var updates []*AgentToolResult
	tool := AgentTool{
		Name:        "slow",
		Label:       "Slow",
		Description: "Slow tool",
		Parameters:  json.RawMessage(`{}`),
		Execute: func(toolCallID string, params map[string]any, signal <-chan struct{}, onUpdate AgentToolUpdateCallback) (*AgentToolResult, error) {
			if onUpdate != nil {
				onUpdate(&AgentToolResult{
					Content: []Content{&TextContent{Text: "progress 50%"}},
					Details: map[string]any{"progress": 50},
				})
			}
			return &AgentToolResult{
				Content: []Content{&TextContent{Text: "done"}},
				Details: map[string]any{"progress": 100},
			}, nil
		},
	}
	result, err := tool.Execute("tc1", nil, nil, func(partial *AgentToolResult) {
		updates = append(updates, partial)
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(updates) != 1 {
		t.Fatalf("expected 1 update, got %d", len(updates))
	}
	tc := updates[0].Content[0].(*TextContent)
	if tc.Text != "progress 50%" {
		t.Errorf("expected progress update, got %q", tc.Text)
	}
	tc2 := result.Content[0].(*TextContent)
	if tc2.Text != "done" {
		t.Errorf("expected final result 'done', got %q", tc2.Text)
	}
}

// --- AgentState ---

func TestAgentState(t *testing.T) {
	s := AgentState{
		SystemPrompt:     "You are helpful",
		Model:            Model{ID: "gpt-4o"},
		ThinkingLevel:    ThinkingOff,
		Tools:            []AgentTool{},
		Messages:         []Message{},
		IsStreaming:      false,
		StreamMessage:    nil,
		PendingToolCalls: make(map[string]struct{}),
	}
	if s.SystemPrompt != "You are helpful" {
		t.Errorf("expected system prompt, got %q", s.SystemPrompt)
	}
	if s.IsStreaming {
		t.Error("expected not streaming")
	}
	if s.StreamMessage != nil {
		t.Error("expected nil stream message")
	}
	if len(s.PendingToolCalls) != 0 {
		t.Error("expected empty pending tool calls")
	}
}

// --- AgentContext ---

func TestAgentContext(t *testing.T) {
	ctx := AgentContext{
		SystemPrompt: "test",
		Messages:     []Message{},
		Tools:        []AgentTool{},
	}
	if ctx.SystemPrompt != "test" {
		t.Errorf("expected system prompt 'test', got %q", ctx.SystemPrompt)
	}
}

// --- AgentEvent ---

func TestAgentEvents(t *testing.T) {
	// Test all event types have correct Type() method
	events := []AgentEvent{
		&AgentStartEvent{},
		&AgentEndEvent{Messages: []Message{}},
		&TurnStartEvent{},
		&TurnEndEvent{},
		&MessageStartEvent{},
		&MessageUpdateEvent{},
		&MessageEndEvent{},
		&ToolExecutionStartEvent{ToolCallID: "tc1", ToolName: "test"},
		&ToolExecutionUpdateEvent{ToolCallID: "tc1", ToolName: "test"},
		&ToolExecutionEndEvent{ToolCallID: "tc1", ToolName: "test"},
	}
	expected := []string{
		"agent_start", "agent_end",
		"turn_start", "turn_end",
		"message_start", "message_update", "message_end",
		"tool_execution_start", "tool_execution_update", "tool_execution_end",
	}

	for i, e := range events {
		if e.EventType() != expected[i] {
			t.Errorf("event %d: expected type %q, got %q", i, expected[i], e.EventType())
		}
	}
}

func TestAgentEndEvent(t *testing.T) {
	msg := &UserMessage{Content: []Content{&TextContent{Text: "hi"}}, Timestamp: 123}
	e := &AgentEndEvent{Messages: []Message{msg}}
	if len(e.Messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(e.Messages))
	}
}

func TestTurnEndEvent(t *testing.T) {
	assistMsg := &AssistantMessage{
		Content:    []AssistantContent{&TextContent{Text: "ok"}},
		Model:      "gpt-4o",
		Provider:   "openai",
		API:        "openai-completions",
		Usage:      ZeroUsage(),
		StopReason: StopReasonStop,
		Timestamp:  time.Now().UnixMilli(),
	}
	toolResult := &ToolResultMessage{
		ToolCallID: "tc1",
		ToolName:   "search",
		Content:    []Content{&TextContent{Text: "found"}},
		IsError:    false,
		Timestamp:  time.Now().UnixMilli(),
	}
	e := &TurnEndEvent{
		Message:     assistMsg,
		ToolResults: []*ToolResultMessage{toolResult},
	}
	if e.Message.MessageRole() != "assistant" {
		t.Error("expected assistant message")
	}
	if len(e.ToolResults) != 1 {
		t.Fatalf("expected 1 tool result, got %d", len(e.ToolResults))
	}
}

func TestToolExecutionEvents(t *testing.T) {
	start := &ToolExecutionStartEvent{
		ToolCallID: "tc1",
		ToolName:   "search",
		Args:       map[string]any{"q": "test"},
	}
	if start.ToolCallID != "tc1" {
		t.Errorf("expected tool call ID 'tc1', got %q", start.ToolCallID)
	}

	update := &ToolExecutionUpdateEvent{
		ToolCallID:    "tc1",
		ToolName:      "search",
		Args:          map[string]any{"q": "test"},
		PartialResult: &AgentToolResult{Content: []Content{&TextContent{Text: "partial"}}},
	}
	if update.PartialResult == nil {
		t.Error("expected partial result")
	}

	end := &ToolExecutionEndEvent{
		ToolCallID: "tc1",
		ToolName:   "search",
		Result:     &AgentToolResult{Content: []Content{&TextContent{Text: "done"}}},
		IsError:    false,
	}
	if end.IsError {
		t.Error("expected not error")
	}
}

// --- AssistantMessageEvent ---

func TestAssistantMessageEvents(t *testing.T) {
	events := []AssistantMessageEvent{
		&StreamStartEvent{},
		&StreamTextStartEvent{ContentIndex: 0},
		&StreamTextDeltaEvent{ContentIndex: 0, Delta: "hi"},
		&StreamTextEndEvent{ContentIndex: 0, Content: "hi"},
		&StreamThinkingStartEvent{ContentIndex: 1},
		&StreamThinkingDeltaEvent{ContentIndex: 1, Delta: "hmm"},
		&StreamThinkingEndEvent{ContentIndex: 1, Content: "hmm"},
		&StreamToolCallStartEvent{ContentIndex: 2},
		&StreamToolCallDeltaEvent{ContentIndex: 2, Delta: `{"q"`},
		&StreamToolCallEndEvent{ContentIndex: 2, ToolCallValue: ToolCall{ID: "tc1", Name: "test"}},
		&StreamDoneEvent{Reason: StopReasonStop, FinalMessage: &AssistantMessage{}},
		&StreamErrorEvent{Reason: StopReasonError, ErrorResult: &AssistantMessage{}},
	}
	expected := []string{
		"start",
		"text_start", "text_delta", "text_end",
		"thinking_start", "thinking_delta", "thinking_end",
		"toolcall_start", "toolcall_delta", "toolcall_end",
		"done", "error",
	}

	for i, e := range events {
		if e.StreamEventType() != expected[i] {
			t.Errorf("event %d: expected type %q, got %q", i, expected[i], e.StreamEventType())
		}
	}
}

// --- StreamOptions ---

func TestStreamOptions(t *testing.T) {
	opts := StreamOptions{
		Temperature:    floatPtr(0.7),
		MaxTokens:      intPtr(1000),
		APIKey:         stringPtr("sk-test"),
		SessionID:      stringPtr("sess1"),
		Reasoning:      thinkingPtr(ThinkingMedium),
		MaxRetryDelay:  intPtr(60000),
	}
	if *opts.Temperature != 0.7 {
		t.Errorf("expected temp 0.7, got %f", *opts.Temperature)
	}
	if *opts.MaxTokens != 1000 {
		t.Errorf("expected max tokens 1000, got %d", *opts.MaxTokens)
	}
	if *opts.Reasoning != ThinkingMedium {
		t.Errorf("expected reasoning medium, got %q", *opts.Reasoning)
	}
}

// --- Context ---

func TestContext(t *testing.T) {
	ctx := Context{
		SystemPrompt: "You are helpful",
		Messages: []Message{
			&UserMessage{Content: []Content{&TextContent{Text: "hi"}}, Timestamp: 1},
		},
	}
	if ctx.SystemPrompt != "You are helpful" {
		t.Error("expected system prompt")
	}
	if len(ctx.Messages) != 1 {
		t.Error("expected 1 message")
	}
}

// --- ThinkingBudgets ---

func TestThinkingBudgets(t *testing.T) {
	b := ThinkingBudgets{
		Minimal: intPtr(100),
		Low:     intPtr(500),
		Medium:  intPtr(2000),
		High:    intPtr(8000),
	}
	if *b.Minimal != 100 {
		t.Errorf("expected minimal 100, got %d", *b.Minimal)
	}
	if *b.High != 8000 {
		t.Errorf("expected high 8000, got %d", *b.High)
	}
}

// Helper functions for pointers
func floatPtr(f float64) *float64       { return &f }
func intPtr(i int) *int                 { return &i }
func stringPtr(s string) *string        { return &s }
func thinkingPtr(t ThinkingLevel) *ThinkingLevel { return &t }
