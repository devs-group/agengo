package agengo

import (
	"sync"
	"testing"
	"time"
)

func TestEventStreamBasicPushAndConsume(t *testing.T) {
	stream := NewEventStream[string, string](
		func(e string) bool { return e == "END" },
		func(e string) string { return e },
	)

	go func() {
		stream.Push("hello")
		stream.Push("world")
		stream.Push("END")
		stream.End()
	}()

	var events []string
	for event := range stream.Events() {
		events = append(events, event)
	}

	if len(events) != 3 {
		t.Fatalf("expected 3 events, got %d", len(events))
	}
	if events[0] != "hello" || events[1] != "world" || events[2] != "END" {
		t.Errorf("unexpected events: %v", events)
	}
}

func TestEventStreamResult(t *testing.T) {
	stream := NewEventStream[string, string](
		func(e string) bool { return e == "DONE:result" },
		func(e string) string { return e[5:] }, // extract after "DONE:"
	)

	go func() {
		stream.Push("event1")
		stream.Push("DONE:result")
		stream.End()
	}()

	// Consume events
	for range stream.Events() {
	}

	result := stream.Result()
	if result != "result" {
		t.Errorf("expected result 'result', got %q", result)
	}
}

func TestEventStreamResultBeforeConsume(t *testing.T) {
	stream := NewEventStream[int, int](
		func(e int) bool { return e == -1 },
		func(e int) int { return e },
	)

	go func() {
		stream.Push(1)
		stream.Push(2)
		stream.Push(-1)
		stream.End()
	}()

	// Wait for result without consuming events
	result := stream.Result()
	if result != -1 {
		t.Errorf("expected result -1, got %d", result)
	}

	// Now drain events
	for range stream.Events() {
	}
}

func TestEventStreamEndWithResult(t *testing.T) {
	stream := NewEventStream[string, string](
		func(e string) bool { return false }, // never completes via events
		func(e string) string { return "" },
	)

	go func() {
		stream.Push("a")
		stream.Push("b")
		stream.End("final-result")
	}()

	for range stream.Events() {
	}

	result := stream.Result()
	if result != "final-result" {
		t.Errorf("expected 'final-result', got %q", result)
	}
}

func TestEventStreamEndWithoutResult(t *testing.T) {
	stream := NewEventStream[string, string](
		func(e string) bool { return false },
		func(e string) string { return "" },
	)

	go func() {
		stream.Push("a")
		stream.End()
	}()

	for range stream.Events() {
	}

	// Result should return zero value when no result was set
	result := stream.Result()
	if result != "" {
		t.Errorf("expected empty result, got %q", result)
	}
}

func TestEventStreamPushAfterEnd(t *testing.T) {
	stream := NewEventStream[string, string](
		func(e string) bool { return false },
		func(e string) string { return "" },
	)

	stream.End("done")

	// Push after end should not panic
	stream.Push("late")

	// End again should not panic
	stream.End("again")
}

func TestEventStreamConcurrentPush(t *testing.T) {
	stream := NewEventStream[int, int](
		func(e int) bool { return e == 999 },
		func(e int) int { return e },
	)

	var wg sync.WaitGroup
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func(val int) {
			defer wg.Done()
			stream.Push(val)
		}(i)
	}

	go func() {
		wg.Wait()
		stream.Push(999)
		stream.End()
	}()

	var events []int
	for event := range stream.Events() {
		events = append(events, event)
	}

	if len(events) != 11 { // 10 + final
		t.Errorf("expected 11 events, got %d", len(events))
	}

	result := stream.Result()
	if result != 999 {
		t.Errorf("expected result 999, got %d", result)
	}
}

func TestEventStreamResultChanSignal(t *testing.T) {
	stream := NewEventStream[string, string](
		func(e string) bool { return e == "done" },
		func(e string) string { return "completed" },
	)

	go func() {
		time.Sleep(10 * time.Millisecond)
		stream.Push("done")
		stream.End()
	}()

	select {
	case <-stream.ResultChan():
		result := stream.Result()
		if result != "completed" {
			t.Errorf("expected 'completed', got %q", result)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting for result")
	}

	// Drain
	for range stream.Events() {
	}
}

func TestEventStreamWithStructEvents(t *testing.T) {
	type Event struct {
		Type    string
		Payload string
	}
	type Result struct {
		Data string
	}

	stream := NewEventStream[Event, Result](
		func(e Event) bool { return e.Type == "done" },
		func(e Event) Result { return Result{Data: e.Payload} },
	)

	go func() {
		stream.Push(Event{Type: "data", Payload: "hello"})
		stream.Push(Event{Type: "data", Payload: "world"})
		stream.Push(Event{Type: "done", Payload: "final"})
		stream.End()
	}()

	var events []Event
	for event := range stream.Events() {
		events = append(events, event)
	}

	if len(events) != 3 {
		t.Fatalf("expected 3 events, got %d", len(events))
	}

	result := stream.Result()
	if result.Data != "final" {
		t.Errorf("expected result data 'final', got %q", result.Data)
	}
}

func TestEventStreamCompletionOnlyViaEnd(t *testing.T) {
	// Stream where no event triggers completion, only End()
	stream := NewEventStream[string, []string](
		func(e string) bool { return false },
		func(e string) []string { return nil },
	)

	collected := make([]string, 0)
	go func() {
		stream.Push("a")
		stream.Push("b")
		stream.Push("c")
		stream.End([]string{"a", "b", "c"})
	}()

	for event := range stream.Events() {
		collected = append(collected, event)
	}

	result := stream.Result()
	if len(result) != 3 {
		t.Fatalf("expected result with 3 elements, got %d", len(result))
	}
	if result[0] != "a" || result[1] != "b" || result[2] != "c" {
		t.Errorf("unexpected result: %v", result)
	}
}

// Test mimicking the AssistantMessageEventStream pattern
func TestEventStreamAssistantMessagePattern(t *testing.T) {
	type MockAMEvent struct {
		Type    string
		Message *AssistantMessage
	}

	isComplete := func(e MockAMEvent) bool {
		return e.Type == "done" || e.Type == "error"
	}
	extractResult := func(e MockAMEvent) *AssistantMessage {
		return e.Message
	}

	stream := NewEventStream[MockAMEvent, *AssistantMessage](isComplete, extractResult)

	msg := &AssistantMessage{
		Content:    []AssistantContent{&TextContent{Text: "hello"}},
		Model:      "gpt-4o",
		Provider:   "openai",
		API:        "openai-completions",
		Usage:      ZeroUsage(),
		StopReason: StopReasonStop,
		Timestamp:  time.Now().UnixMilli(),
	}

	go func() {
		stream.Push(MockAMEvent{Type: "start", Message: msg})
		stream.Push(MockAMEvent{Type: "text_delta", Message: msg})
		stream.Push(MockAMEvent{Type: "done", Message: msg})
		stream.End()
	}()

	var events []MockAMEvent
	for event := range stream.Events() {
		events = append(events, event)
	}

	if len(events) != 3 {
		t.Fatalf("expected 3 events, got %d", len(events))
	}

	result := stream.Result()
	if result == nil {
		t.Fatal("expected non-nil result")
	}
	if result.Model != "gpt-4o" {
		t.Errorf("expected model 'gpt-4o', got %q", result.Model)
	}
}

func TestEventStreamDoubleEnd(t *testing.T) {
	stream := NewEventStream[string, string](
		func(e string) bool { return false },
		func(e string) string { return "" },
	)

	stream.End("first")
	stream.End("second") // Should not panic

	result := stream.Result()
	if result != "first" {
		t.Errorf("expected 'first', got %q", result)
	}
}
