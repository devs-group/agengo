package agengo

import (
	"testing"
	"time"
)

// mockStreamFnForAgent creates a StreamFn that returns a simple text response.
func mockStreamFnForAgent(text string) StreamFn {
	return func(model Model, ctx Context, opts StreamOptions) *EventStream[AssistantMessageEvent, *AssistantMessage] {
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
			msg := &AssistantMessage{
				Content:    []AssistantContent{&TextContent{Text: text}},
				API:        model.API,
				Provider:   model.Provider,
				Model:      model.ID,
				Usage:      ZeroUsage(),
				StopReason: StopReasonStop,
				Timestamp:  time.Now().UnixMilli(),
			}
			stream.Push(&StreamDoneEvent{Reason: StopReasonStop, FinalMessage: msg})
			stream.End()
		}()

		return stream
	}
}

func TestAgent_DefaultState(t *testing.T) {
	agent := NewAgent(AgentOptions{})

	if agent.State().SystemPrompt != "" {
		t.Errorf("expected empty system prompt, got %q", agent.State().SystemPrompt)
	}
	if agent.State().ThinkingLevel != ThinkingOff {
		t.Errorf("expected thinking off, got %q", agent.State().ThinkingLevel)
	}
	if len(agent.State().Tools) != 0 {
		t.Error("expected empty tools")
	}
	if len(agent.State().Messages) != 0 {
		t.Error("expected empty messages")
	}
	if agent.State().IsStreaming {
		t.Error("expected not streaming")
	}
	if agent.State().StreamMessage != nil {
		t.Error("expected nil stream message")
	}
	if len(agent.State().PendingToolCalls) != 0 {
		t.Error("expected empty pending tool calls")
	}
	if agent.State().Error != nil {
		t.Error("expected nil error")
	}
}

func TestAgent_CustomInitialState(t *testing.T) {
	customModel := Model{ID: "gpt-4o-mini", Provider: "openai", API: "openai-completions"}
	agent := NewAgent(AgentOptions{
		InitialState: &AgentState{
			SystemPrompt:  "You are a helpful assistant.",
			Model:         customModel,
			ThinkingLevel: ThinkingLow,
		},
	})

	if agent.State().SystemPrompt != "You are a helpful assistant." {
		t.Errorf("expected custom system prompt, got %q", agent.State().SystemPrompt)
	}
	if agent.State().Model.ID != "gpt-4o-mini" {
		t.Errorf("expected custom model, got %q", agent.State().Model.ID)
	}
	if agent.State().ThinkingLevel != ThinkingLow {
		t.Errorf("expected thinking low, got %q", agent.State().ThinkingLevel)
	}
}

func TestAgent_Subscribe(t *testing.T) {
	agent := NewAgent(AgentOptions{
		StreamFn: mockStreamFnForAgent("test"),
	})

	eventCount := 0
	unsubscribe := agent.Subscribe(func(e AgentEvent) {
		eventCount++
	})

	// No initial event on subscribe
	if eventCount != 0 {
		t.Errorf("expected 0 events initially, got %d", eventCount)
	}

	// State mutators don't emit events
	agent.SetSystemPrompt("Test prompt")
	if eventCount != 0 {
		t.Errorf("expected 0 events after state change, got %d", eventCount)
	}
	if agent.State().SystemPrompt != "Test prompt" {
		t.Errorf("expected system prompt 'Test prompt', got %q", agent.State().SystemPrompt)
	}

	// Unsubscribe
	unsubscribe()
	agent.SetSystemPrompt("Another prompt")
	if eventCount != 0 {
		t.Errorf("expected 0 events after unsubscribe, got %d", eventCount)
	}
}

func TestAgent_StateMutators(t *testing.T) {
	agent := NewAgent(AgentOptions{})

	// SetSystemPrompt
	agent.SetSystemPrompt("Custom prompt")
	if agent.State().SystemPrompt != "Custom prompt" {
		t.Errorf("expected 'Custom prompt', got %q", agent.State().SystemPrompt)
	}

	// SetModel
	newModel := Model{ID: "gpt-4o", Provider: "openai"}
	agent.SetModel(newModel)
	if agent.State().Model.ID != "gpt-4o" {
		t.Errorf("expected model 'gpt-4o', got %q", agent.State().Model.ID)
	}

	// SetThinkingLevel
	agent.SetThinkingLevel(ThinkingHigh)
	if agent.State().ThinkingLevel != ThinkingHigh {
		t.Errorf("expected thinking high, got %q", agent.State().ThinkingLevel)
	}

	// SetTools
	tools := []AgentTool{{Name: "test", Description: "test tool"}}
	agent.SetTools(tools)
	if len(agent.State().Tools) != 1 {
		t.Error("expected 1 tool")
	}

	// ReplaceMessages
	msgs := []Message{testUserMessage("Hello")}
	agent.ReplaceMessages(msgs)
	if len(agent.State().Messages) != 1 {
		t.Error("expected 1 message")
	}
	// Should be a copy
	msgs = append(msgs, testUserMessage("second"))
	if len(agent.State().Messages) != 1 {
		t.Error("replaceMessages should create a copy")
	}

	// AppendMessage
	agent.AppendMessage(testUserMessage("World"))
	if len(agent.State().Messages) != 2 {
		t.Error("expected 2 messages after append")
	}

	// ClearMessages
	agent.ClearMessages()
	if len(agent.State().Messages) != 0 {
		t.Error("expected 0 messages after clear")
	}
}

func TestAgent_SteeringQueue(t *testing.T) {
	agent := NewAgent(AgentOptions{})

	msg := testUserMessage("Steering message")
	agent.Steer(msg)

	// Queued but not in state.Messages
	for _, m := range agent.State().Messages {
		if m == msg {
			t.Error("steering message should not be in state.Messages yet")
		}
	}

	if !agent.HasQueuedMessages() {
		t.Error("expected queued messages")
	}

	agent.ClearSteeringQueue()
	if agent.HasQueuedMessages() {
		t.Error("expected no queued messages after clear")
	}
}

func TestAgent_FollowUpQueue(t *testing.T) {
	agent := NewAgent(AgentOptions{})

	msg := testUserMessage("Follow-up message")
	agent.FollowUp(msg)

	for _, m := range agent.State().Messages {
		if m == msg {
			t.Error("follow-up message should not be in state.Messages yet")
		}
	}

	if !agent.HasQueuedMessages() {
		t.Error("expected queued messages")
	}

	agent.ClearFollowUpQueue()
	if agent.HasQueuedMessages() {
		t.Error("expected no queued messages after clear")
	}
}

func TestAgent_ClearAllQueues(t *testing.T) {
	agent := NewAgent(AgentOptions{})

	agent.Steer(testUserMessage("steering"))
	agent.FollowUp(testUserMessage("follow-up"))

	if !agent.HasQueuedMessages() {
		t.Error("expected queued messages")
	}

	agent.ClearAllQueues()
	if agent.HasQueuedMessages() {
		t.Error("expected no queued messages after clearAll")
	}
}

func TestAgent_AbortNoOp(t *testing.T) {
	agent := NewAgent(AgentOptions{})
	// Should not panic when nothing is running
	agent.Abort()
}

func TestAgent_Prompt(t *testing.T) {
	agent := NewAgent(AgentOptions{
		StreamFn: mockStreamFnForAgent("Hello back!"),
	})

	err := agent.Prompt("Hello")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	msgs := agent.State().Messages
	if len(msgs) < 2 {
		t.Fatalf("expected at least 2 messages, got %d", len(msgs))
	}

	if msgs[0].MessageRole() != "user" {
		t.Errorf("expected first message to be user, got %q", msgs[0].MessageRole())
	}
	if msgs[1].MessageRole() != "assistant" {
		t.Errorf("expected second message to be assistant, got %q", msgs[1].MessageRole())
	}
}

func TestAgent_PromptWithImages(t *testing.T) {
	agent := NewAgent(AgentOptions{
		StreamFn: mockStreamFnForAgent("I see the image"),
	})

	images := []ImageContent{{Data: "base64data", MimeType: "image/png"}}
	err := agent.PromptWithImages("Look at this", images)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	msgs := agent.State().Messages
	if len(msgs) < 2 {
		t.Fatalf("expected at least 2 messages, got %d", len(msgs))
	}

	// First message should have text + image
	userMsg := msgs[0].(*UserMessage)
	if len(userMsg.Content) != 2 {
		t.Fatalf("expected 2 content blocks (text + image), got %d", len(userMsg.Content))
	}
}

func TestAgent_PromptWithMessage(t *testing.T) {
	agent := NewAgent(AgentOptions{
		StreamFn: mockStreamFnForAgent("Response"),
	})

	msg := testUserMessage("Custom message")
	err := agent.PromptMessage(msg)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(agent.State().Messages) < 2 {
		t.Fatal("expected at least 2 messages")
	}
}

func TestAgent_PromptWhileStreaming(t *testing.T) {
	// Create a stream function that blocks until signal
	blockCh := make(chan struct{})
	agent := NewAgent(AgentOptions{
		StreamFn: func(model Model, ctx Context, opts StreamOptions) *EventStream[AssistantMessageEvent, *AssistantMessage] {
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
				<-blockCh // Wait until unblocked
				msg := &AssistantMessage{
					Content:    []AssistantContent{&TextContent{Text: "done"}},
					API:        model.API,
					Provider:   model.Provider,
					Model:      model.ID,
					Usage:      ZeroUsage(),
					StopReason: StopReasonStop,
					Timestamp:  time.Now().UnixMilli(),
				}
				stream.Push(&StreamDoneEvent{Reason: StopReasonStop, FinalMessage: msg})
				stream.End()
			}()

			return stream
		},
	})

	// Start first prompt in background
	errCh := make(chan error, 1)
	go func() {
		errCh <- agent.Prompt("First")
	}()

	// Wait for streaming to start
	time.Sleep(50 * time.Millisecond)

	// Second prompt should fail
	err := agent.Prompt("Second")
	if err == nil {
		t.Fatal("expected error when prompting while streaming")
	}

	// Unblock and cleanup
	close(blockCh)
	<-errCh
}

func TestAgent_ContinueWhileStreaming(t *testing.T) {
	blockCh := make(chan struct{})
	agent := NewAgent(AgentOptions{
		StreamFn: func(model Model, ctx Context, opts StreamOptions) *EventStream[AssistantMessageEvent, *AssistantMessage] {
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
				<-blockCh
				msg := &AssistantMessage{
					Content:    []AssistantContent{&TextContent{Text: "done"}},
					API:        model.API,
					Provider:   model.Provider,
					Model:      model.ID,
					Usage:      ZeroUsage(),
					StopReason: StopReasonStop,
					Timestamp:  time.Now().UnixMilli(),
				}
				stream.Push(&StreamDoneEvent{Reason: StopReasonStop, FinalMessage: msg})
				stream.End()
			}()

			return stream
		},
	})

	errCh := make(chan error, 1)
	go func() {
		errCh <- agent.Prompt("First")
	}()

	time.Sleep(50 * time.Millisecond)

	err := agent.Continue()
	if err == nil {
		t.Fatal("expected error when continuing while streaming")
	}

	close(blockCh)
	<-errCh
}

func TestAgent_ContinueWithFollowUp(t *testing.T) {
	agent := NewAgent(AgentOptions{
		StreamFn: mockStreamFnForAgent("Processed"),
	})

	// Set up context: user + assistant
	agent.ReplaceMessages([]Message{
		testUserMessage("Initial"),
		testAssistantMessage([]AssistantContent{&TextContent{Text: "Initial response"}}, StopReasonStop),
	})

	// Queue follow-up
	agent.FollowUp(testUserMessage("Queued follow-up"))

	err := agent.Continue()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Follow-up should now be in messages
	foundFollowUp := false
	for _, m := range agent.State().Messages {
		if um, ok := m.(*UserMessage); ok {
			for _, c := range um.Content {
				if tc, ok := c.(*TextContent); ok && tc.Text == "Queued follow-up" {
					foundFollowUp = true
				}
			}
		}
	}
	if !foundFollowUp {
		t.Error("expected follow-up message in state")
	}

	// Last message should be assistant (the response to follow-up)
	lastMsg := agent.State().Messages[len(agent.State().Messages)-1]
	if lastMsg.MessageRole() != "assistant" {
		t.Errorf("expected last message to be assistant, got %q", lastMsg.MessageRole())
	}
}

func TestAgent_ContinueWithSteering(t *testing.T) {
	responseCount := 0
	agent := NewAgent(AgentOptions{
		StreamFn: func(model Model, ctx Context, opts StreamOptions) *EventStream[AssistantMessageEvent, *AssistantMessage] {
			responseCount++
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
				msg := &AssistantMessage{
					Content:    []AssistantContent{&TextContent{Text: "Processed"}},
					API:        model.API,
					Provider:   model.Provider,
					Model:      model.ID,
					Usage:      ZeroUsage(),
					StopReason: StopReasonStop,
					Timestamp:  time.Now().UnixMilli(),
				}
				stream.Push(&StreamDoneEvent{Reason: StopReasonStop, FinalMessage: msg})
				stream.End()
			}()

			return stream
		},
	})

	agent.ReplaceMessages([]Message{
		testUserMessage("Initial"),
		testAssistantMessage([]AssistantContent{&TextContent{Text: "Initial response"}}, StopReasonStop),
	})

	// Queue two steering messages (one-at-a-time mode by default)
	agent.Steer(testUserMessage("Steering 1"))
	agent.Steer(testUserMessage("Steering 2"))

	err := agent.Continue()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Both steering messages should have been processed (one per turn)
	if responseCount != 2 {
		t.Errorf("expected 2 LLM calls (one per steering), got %d", responseCount)
	}
}

func TestAgent_SessionID(t *testing.T) {
	var receivedSessionID *string
	agent := NewAgent(AgentOptions{
		SessionID: stringPtr("session-abc"),
		StreamFn: func(model Model, ctx Context, opts StreamOptions) *EventStream[AssistantMessageEvent, *AssistantMessage] {
			receivedSessionID = opts.SessionID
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
				msg := &AssistantMessage{
					Content:    []AssistantContent{&TextContent{Text: "ok"}},
					API:        model.API,
					Provider:   model.Provider,
					Model:      model.ID,
					Usage:      ZeroUsage(),
					StopReason: StopReasonStop,
					Timestamp:  time.Now().UnixMilli(),
				}
				stream.Push(&StreamDoneEvent{Reason: StopReasonStop, FinalMessage: msg})
				stream.End()
			}()

			return stream
		},
	})

	err := agent.Prompt("hello")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if receivedSessionID == nil || *receivedSessionID != "session-abc" {
		t.Error("expected session ID to be forwarded")
	}

	// Test setter
	agent.SetSessionID("session-def")
	if agent.SessionID() != "session-def" {
		t.Errorf("expected session ID 'session-def', got %q", agent.SessionID())
	}

	err = agent.Prompt("hello again")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if receivedSessionID == nil || *receivedSessionID != "session-def" {
		t.Error("expected updated session ID")
	}
}

func TestAgent_WaitForIdle(t *testing.T) {
	agent := NewAgent(AgentOptions{
		StreamFn: mockStreamFnForAgent("done"),
	})

	// WaitForIdle when not running should return immediately
	agent.WaitForIdle()

	// Start prompt in background
	go func() {
		agent.Prompt("hello")
	}()

	time.Sleep(10 * time.Millisecond)
	agent.WaitForIdle()

	// After idle, should have messages
	if len(agent.State().Messages) < 2 {
		t.Error("expected messages after waiting for idle")
	}
}

func TestAgent_Reset(t *testing.T) {
	agent := NewAgent(AgentOptions{
		StreamFn: mockStreamFnForAgent("done"),
	})

	agent.Prompt("hello")
	agent.Steer(testUserMessage("steering"))
	agent.FollowUp(testUserMessage("follow-up"))

	agent.Reset()

	if len(agent.State().Messages) != 0 {
		t.Error("expected empty messages after reset")
	}
	if agent.State().IsStreaming {
		t.Error("expected not streaming after reset")
	}
	if agent.State().StreamMessage != nil {
		t.Error("expected nil stream message after reset")
	}
	if agent.State().Error != nil {
		t.Error("expected nil error after reset")
	}
	if agent.HasQueuedMessages() {
		t.Error("expected no queued messages after reset")
	}
}

func TestAgent_SteeringMode(t *testing.T) {
	agent := NewAgent(AgentOptions{})

	// Default is one-at-a-time
	if agent.GetSteeringMode() != "one-at-a-time" {
		t.Errorf("expected default steering mode 'one-at-a-time', got %q", agent.GetSteeringMode())
	}

	agent.SetSteeringMode("all")
	if agent.GetSteeringMode() != "all" {
		t.Errorf("expected steering mode 'all', got %q", agent.GetSteeringMode())
	}
}

func TestAgent_FollowUpMode(t *testing.T) {
	agent := NewAgent(AgentOptions{})

	if agent.GetFollowUpMode() != "one-at-a-time" {
		t.Errorf("expected default follow-up mode 'one-at-a-time', got %q", agent.GetFollowUpMode())
	}

	agent.SetFollowUpMode("all")
	if agent.GetFollowUpMode() != "all" {
		t.Errorf("expected follow-up mode 'all', got %q", agent.GetFollowUpMode())
	}
}

func TestAgent_ContinueNoMessages(t *testing.T) {
	agent := NewAgent(AgentOptions{})

	err := agent.Continue()
	if err == nil {
		t.Fatal("expected error when continuing with no messages")
	}
}

func TestAgent_ContinueFromAssistant(t *testing.T) {
	agent := NewAgent(AgentOptions{})
	agent.ReplaceMessages([]Message{
		testUserMessage("hi"),
		testAssistantMessage([]AssistantContent{&TextContent{Text: "hello"}}, StopReasonStop),
	})

	// No queued messages, last is assistant
	err := agent.Continue()
	if err == nil {
		t.Fatal("expected error when continuing from assistant with no queued messages")
	}
}

func TestAgent_EventsDuringPrompt(t *testing.T) {
	agent := NewAgent(AgentOptions{
		StreamFn: mockStreamFnForAgent("response"),
	})

	var events []string
	agent.Subscribe(func(e AgentEvent) {
		events = append(events, e.EventType())
	})

	err := agent.Prompt("hello")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	assertContains(t, events, "agent_start")
	assertContains(t, events, "turn_start")
	assertContains(t, events, "message_start")
	assertContains(t, events, "message_end")
	assertContains(t, events, "turn_end")
	assertContains(t, events, "agent_end")
}

func TestAgent_ThinkingBudgets(t *testing.T) {
	agent := NewAgent(AgentOptions{
		ThinkingBudgets: &ThinkingBudgets{
			Medium: intPtr(2000),
			High:   intPtr(8000),
		},
	})

	budgets := agent.ThinkingBudgets()
	if budgets == nil {
		t.Fatal("expected thinking budgets to be set")
	}
	if *budgets.Medium != 2000 {
		t.Errorf("expected medium budget 2000, got %d", *budgets.Medium)
	}

	agent.SetThinkingBudgets(&ThinkingBudgets{Low: intPtr(500)})
	if *agent.ThinkingBudgets().Low != 500 {
		t.Error("expected updated thinking budgets")
	}
}

func TestAgent_MaxRetryDelay(t *testing.T) {
	agent := NewAgent(AgentOptions{
		MaxRetryDelayMs: intPtr(30000),
	})

	if *agent.MaxRetryDelayMs() != 30000 {
		t.Errorf("expected 30000, got %d", *agent.MaxRetryDelayMs())
	}

	agent.SetMaxRetryDelayMs(intPtr(60000))
	if *agent.MaxRetryDelayMs() != 60000 {
		t.Error("expected updated max retry delay")
	}
}
