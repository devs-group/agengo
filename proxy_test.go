package agengo

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestStreamProxy_BasicTextResponse(t *testing.T) {
	// Create a mock SSE server
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/stream" {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("Authorization") != "Bearer test-token" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		events := []ProxyAssistantMessageEvent{
			{Type: "start"},
			{Type: "text_start", ContentIndex: 0},
			{Type: "text_delta", ContentIndex: 0, Delta: "Hello "},
			{Type: "text_delta", ContentIndex: 0, Delta: "world!"},
			{Type: "text_end", ContentIndex: 0},
			{Type: "done", Reason: StopReasonStop, UsageData: &Usage{Input: 10, Output: 5, TotalTokens: 15}},
		}

		for _, event := range events {
			data, _ := json.Marshal(event)
			fmt.Fprintf(w, "data: %s\n\n", data)
			flusher.Flush()
		}
	}))
	defer server.Close()

	model := Model{
		ID:       "gpt-4o",
		API:      "openai-completions",
		Provider: "openai",
	}

	ctx := Context{
		SystemPrompt: "You are helpful",
		Messages:     []Message{testUserMessage("Hello")},
	}

	opts := ProxyStreamOptions{
		StreamOptions: StreamOptions{},
		AuthToken:     "test-token",
		ProxyURL:      server.URL,
	}

	stream := StreamProxy(model, ctx, opts)

	var events []AssistantMessageEvent
	for event := range stream.Events() {
		events = append(events, event)
	}

	result := stream.Result()
	if result == nil {
		t.Fatal("expected non-nil result")
	}

	// Check events
	if len(events) < 3 {
		t.Fatalf("expected at least 3 events, got %d", len(events))
	}

	// First should be start
	if events[0].StreamEventType() != "start" {
		t.Errorf("expected start event, got %q", events[0].StreamEventType())
	}

	// Should have text_start
	foundTextStart := false
	for _, e := range events {
		if e.StreamEventType() == "text_start" {
			foundTextStart = true
		}
	}
	if !foundTextStart {
		t.Error("expected text_start event")
	}

	// Result should have assembled text content
	if len(result.Content) < 1 {
		t.Fatal("expected at least 1 content block")
	}
	tc, ok := result.Content[0].(*TextContent)
	if !ok {
		t.Fatal("expected TextContent")
	}
	if tc.Text != "Hello world!" {
		t.Errorf("expected 'Hello world!', got %q", tc.Text)
	}

	// Check usage
	if result.Usage.Input != 10 {
		t.Errorf("expected input 10, got %d", result.Usage.Input)
	}
}

func TestStreamProxy_ThinkingResponse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		events := []ProxyAssistantMessageEvent{
			{Type: "start"},
			{Type: "thinking_start", ContentIndex: 0},
			{Type: "thinking_delta", ContentIndex: 0, Delta: "Let me think..."},
			{Type: "thinking_end", ContentIndex: 0},
			{Type: "text_start", ContentIndex: 1},
			{Type: "text_delta", ContentIndex: 1, Delta: "Answer"},
			{Type: "text_end", ContentIndex: 1},
			{Type: "done", Reason: StopReasonStop, UsageData: &Usage{}},
		}

		for _, event := range events {
			data, _ := json.Marshal(event)
			fmt.Fprintf(w, "data: %s\n\n", data)
			flusher.Flush()
		}
	}))
	defer server.Close()

	model := Model{ID: "gpt-4o", API: "openai-completions", Provider: "openai"}
	ctx := Context{Messages: []Message{testUserMessage("Think")}}
	opts := ProxyStreamOptions{AuthToken: "tok", ProxyURL: server.URL}

	stream := StreamProxy(model, ctx, opts)
	for range stream.Events() {
	}

	result := stream.Result()
	if result == nil {
		t.Fatal("expected non-nil result")
	}

	// Should have thinking + text
	if len(result.Content) < 2 {
		t.Fatalf("expected at least 2 content blocks, got %d", len(result.Content))
	}

	thinking, ok := result.Content[0].(*ThinkingContent)
	if !ok {
		t.Fatal("expected ThinkingContent at index 0")
	}
	if thinking.Thinking != "Let me think..." {
		t.Errorf("expected thinking text, got %q", thinking.Thinking)
	}

	text, ok := result.Content[1].(*TextContent)
	if !ok {
		t.Fatal("expected TextContent at index 1")
	}
	if text.Text != "Answer" {
		t.Errorf("expected 'Answer', got %q", text.Text)
	}
}

func TestStreamProxy_ToolCallResponse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		events := []ProxyAssistantMessageEvent{
			{Type: "start"},
			{Type: "toolcall_start", ContentIndex: 0, ID: "tc1", ToolName: "search"},
			{Type: "toolcall_delta", ContentIndex: 0, Delta: `{"query":`},
			{Type: "toolcall_delta", ContentIndex: 0, Delta: `"test"}`},
			{Type: "toolcall_end", ContentIndex: 0},
			{Type: "done", Reason: StopReasonToolUse, UsageData: &Usage{}},
		}

		for _, event := range events {
			data, _ := json.Marshal(event)
			fmt.Fprintf(w, "data: %s\n\n", data)
			flusher.Flush()
		}
	}))
	defer server.Close()

	model := Model{ID: "gpt-4o", API: "openai-completions", Provider: "openai"}
	ctx := Context{Messages: []Message{testUserMessage("search")}}
	opts := ProxyStreamOptions{AuthToken: "tok", ProxyURL: server.URL}

	stream := StreamProxy(model, ctx, opts)
	for range stream.Events() {
	}

	result := stream.Result()
	if result == nil {
		t.Fatal("expected non-nil result")
	}

	if result.StopReason != StopReasonToolUse {
		t.Errorf("expected toolUse stop reason, got %q", result.StopReason)
	}

	if len(result.Content) < 1 {
		t.Fatal("expected at least 1 content block")
	}

	tc, ok := result.Content[0].(*ToolCall)
	if !ok {
		t.Fatal("expected ToolCall content")
	}
	if tc.Name != "search" {
		t.Errorf("expected tool name 'search', got %q", tc.Name)
	}
	if tc.ID != "tc1" {
		t.Errorf("expected tool ID 'tc1', got %q", tc.ID)
	}
	if tc.Arguments["query"] != "test" {
		t.Errorf("expected query 'test', got %v", tc.Arguments["query"])
	}
}

func TestStreamProxy_ServerError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		json.NewEncoder(w).Encode(map[string]string{"error": "internal server error"})
	}))
	defer server.Close()

	model := Model{ID: "gpt-4o", API: "openai-completions", Provider: "openai"}
	ctx := Context{Messages: []Message{testUserMessage("hello")}}
	opts := ProxyStreamOptions{AuthToken: "tok", ProxyURL: server.URL}

	stream := StreamProxy(model, ctx, opts)

	var events []AssistantMessageEvent
	for event := range stream.Events() {
		events = append(events, event)
	}

	// Should get an error event
	var foundError bool
	for _, e := range events {
		if e.StreamEventType() == "error" {
			foundError = true
		}
	}
	if !foundError {
		t.Error("expected error event for server error")
	}

	result := stream.Result()
	if result == nil {
		t.Fatal("expected non-nil result")
	}
	if result.StopReason != StopReasonError {
		t.Errorf("expected error stop reason, got %q", result.StopReason)
	}
}

func TestStreamProxy_AbortSignal(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		// Send start, then block
		data, _ := json.Marshal(ProxyAssistantMessageEvent{Type: "start"})
		fmt.Fprintf(w, "data: %s\n\n", data)
		flusher.Flush()

		// Block until connection is closed
		<-r.Context().Done()
	}))
	defer server.Close()

	model := Model{ID: "gpt-4o", API: "openai-completions", Provider: "openai"}
	ctx := Context{Messages: []Message{testUserMessage("hello")}}

	signal := make(chan struct{})
	opts := ProxyStreamOptions{
		StreamOptions: StreamOptions{Signal: signal},
		AuthToken:     "tok",
		ProxyURL:      server.URL,
	}

	stream := StreamProxy(model, ctx, opts)

	// Read the start event
	event := <-stream.Events()
	if event.StreamEventType() != "start" {
		t.Errorf("expected start event, got %q", event.StreamEventType())
	}

	// Abort
	close(signal)

	// Drain remaining events
	for range stream.Events() {
	}

	result := stream.Result()
	if result == nil {
		t.Fatal("expected non-nil result")
	}
	if result.StopReason != StopReasonAborted {
		t.Errorf("expected aborted stop reason, got %q", result.StopReason)
	}
}

func TestStreamProxy_RequestPayload(t *testing.T) {
	var receivedBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&receivedBody)

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		events := []ProxyAssistantMessageEvent{
			{Type: "start"},
			{Type: "done", Reason: StopReasonStop, UsageData: &Usage{}},
		}
		for _, event := range events {
			data, _ := json.Marshal(event)
			fmt.Fprintf(w, "data: %s\n\n", data)
			flusher.Flush()
		}
	}))
	defer server.Close()

	model := Model{ID: "gpt-4o", API: "openai-completions", Provider: "openai"}
	ctx := Context{SystemPrompt: "Be helpful", Messages: []Message{}}
	temp := 0.5
	opts := ProxyStreamOptions{
		StreamOptions: StreamOptions{Temperature: &temp},
		AuthToken:     "tok",
		ProxyURL:      server.URL,
	}

	stream := StreamProxy(model, ctx, opts)
	for range stream.Events() {
	}

	// Verify the request was sent with model info
	if receivedBody == nil {
		t.Fatal("expected request body")
	}
	modelData, ok := receivedBody["model"].(map[string]any)
	if !ok {
		t.Fatal("expected model in request")
	}
	if modelData["id"] != "gpt-4o" {
		t.Errorf("expected model ID 'gpt-4o', got %v", modelData["id"])
	}
}

func TestStreamProxy_ContentSignature(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		events := []ProxyAssistantMessageEvent{
			{Type: "start"},
			{Type: "text_start", ContentIndex: 0},
			{Type: "text_delta", ContentIndex: 0, Delta: "Hello"},
			{Type: "text_end", ContentIndex: 0, ContentSignature: "sig-123"},
			{Type: "done", Reason: StopReasonStop, UsageData: &Usage{}},
		}

		for _, event := range events {
			data, _ := json.Marshal(event)
			fmt.Fprintf(w, "data: %s\n\n", data)
			flusher.Flush()
		}
	}))
	defer server.Close()

	model := Model{ID: "gpt-4o", API: "openai-completions", Provider: "openai"}
	ctx := Context{Messages: []Message{testUserMessage("Hello")}}
	opts := ProxyStreamOptions{AuthToken: "tok", ProxyURL: server.URL}

	stream := StreamProxy(model, ctx, opts)
	for range stream.Events() {
	}

	result := stream.Result()
	if len(result.Content) < 1 {
		t.Fatal("expected content")
	}
	tc := result.Content[0].(*TextContent)
	if tc.TextSignature == nil || *tc.TextSignature != "sig-123" {
		t.Error("expected text signature to be set")
	}
}

func TestStreamProxy_ErrorEvent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		events := []ProxyAssistantMessageEvent{
			{Type: "start"},
			{Type: "text_start", ContentIndex: 0},
			{Type: "error", Reason: StopReasonError, ErrorMessage: "rate limit exceeded", UsageData: &Usage{Input: 5}},
		}

		for _, event := range events {
			data, _ := json.Marshal(event)
			fmt.Fprintf(w, "data: %s\n\n", data)
			flusher.Flush()
		}
	}))
	defer server.Close()

	model := Model{ID: "gpt-4o", API: "openai-completions", Provider: "openai"}
	ctx := Context{Messages: []Message{testUserMessage("hello")}}
	opts := ProxyStreamOptions{AuthToken: "tok", ProxyURL: server.URL}

	stream := StreamProxy(model, ctx, opts)
	for range stream.Events() {
	}

	result := stream.Result()
	if result == nil {
		t.Fatal("expected result")
	}
	if result.StopReason != StopReasonError {
		t.Errorf("expected error stop reason, got %q", result.StopReason)
	}
	if result.ErrorMessage == nil || *result.ErrorMessage != "rate limit exceeded" {
		t.Error("expected error message")
	}
}

func TestProcessProxyEvent_AllTypes(t *testing.T) {
	partial := &AssistantMessage{
		Content:    []AssistantContent{},
		API:        "openai-completions",
		Provider:   "openai",
		Model:      "mock",
		Usage:      ZeroUsage(),
		StopReason: StopReasonStop,
		Timestamp:  time.Now().UnixMilli(),
	}

	// start
	event := processProxyEvent(ProxyAssistantMessageEvent{Type: "start"}, partial)
	if event == nil || event.StreamEventType() != "start" {
		t.Error("expected start event")
	}

	// text flow
	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "text_start", ContentIndex: 0}, partial)
	if event == nil || event.StreamEventType() != "text_start" {
		t.Error("expected text_start event")
	}

	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "text_delta", ContentIndex: 0, Delta: "hi"}, partial)
	if event == nil || event.StreamEventType() != "text_delta" {
		t.Error("expected text_delta event")
	}

	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "text_end", ContentIndex: 0}, partial)
	if event == nil || event.StreamEventType() != "text_end" {
		t.Error("expected text_end event")
	}

	// thinking flow
	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "thinking_start", ContentIndex: 1}, partial)
	if event == nil || event.StreamEventType() != "thinking_start" {
		t.Error("expected thinking_start event")
	}

	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "thinking_delta", ContentIndex: 1, Delta: "hmm"}, partial)
	if event == nil || event.StreamEventType() != "thinking_delta" {
		t.Error("expected thinking_delta event")
	}

	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "thinking_end", ContentIndex: 1}, partial)
	if event == nil || event.StreamEventType() != "thinking_end" {
		t.Error("expected thinking_end event")
	}

	// tool call flow
	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "toolcall_start", ContentIndex: 2, ID: "tc1", ToolName: "search"}, partial)
	if event == nil || event.StreamEventType() != "toolcall_start" {
		t.Error("expected toolcall_start event")
	}

	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "toolcall_delta", ContentIndex: 2, Delta: `{"q":"test"}`}, partial)
	if event == nil || event.StreamEventType() != "toolcall_delta" {
		t.Error("expected toolcall_delta event")
	}

	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "toolcall_end", ContentIndex: 2}, partial)
	if event == nil || event.StreamEventType() != "toolcall_end" {
		t.Error("expected toolcall_end event")
	}

	// done
	usage := Usage{Input: 10, Output: 5, TotalTokens: 15}
	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "done", Reason: StopReasonStop, UsageData: &usage}, partial)
	if event == nil || event.StreamEventType() != "done" {
		t.Error("expected done event")
	}

	// error
	event = processProxyEvent(ProxyAssistantMessageEvent{Type: "error", Reason: StopReasonError, ErrorMessage: "fail", UsageData: &Usage{}}, partial)
	if event == nil || event.StreamEventType() != "error" {
		t.Error("expected error event")
	}
}
