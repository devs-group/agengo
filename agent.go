package agengo

import (
	"errors"
	"sync"
	"time"
)

// AgentOptions configures a new Agent.
type AgentOptions struct {
	InitialState    *AgentState
	ConvertToLLM    ConvertToLLMFn
	TransformContext TransformContextFn
	SteeringMode    string // "all" or "one-at-a-time" (default)
	FollowUpMode    string // "all" or "one-at-a-time" (default)
	StreamFn        StreamFn
	SessionID       *string
	GetAPIKey       GetAPIKeyFn
	ThinkingBudgets *ThinkingBudgets
	MaxRetryDelayMs *int
}

// Agent is the main agent runtime with tool calling and state management.
// It wraps the agent loop with state management, event subscription,
// and message queuing (steering and follow-up).
type Agent struct {
	mu sync.Mutex

	state AgentState

	listeners  map[int]func(AgentEvent)
	listenerID int

	abortCh      chan struct{} // closed to signal abort
	convertToLLM ConvertToLLMFn
	transformCtx TransformContextFn

	steeringQueue []Message
	followUpQueue []Message
	steeringMode  string
	followUpMode  string

	streamFn        StreamFn
	sessionID       string
	getAPIKey       GetAPIKeyFn
	thinkingBudgets *ThinkingBudgets
	maxRetryDelayMs *int

	runningDone chan struct{} // closed when current run finishes
}

// DefaultConvertToLLM keeps only LLM-compatible messages.
func DefaultConvertToLLM(messages []Message) ([]Message, error) {
	var result []Message
	for _, m := range messages {
		switch m.MessageRole() {
		case "user", "assistant", "toolResult":
			result = append(result, m)
		}
	}
	return result, nil
}

// NewAgent creates a new Agent with the given options.
func NewAgent(opts AgentOptions) *Agent {
	a := &Agent{
		state: AgentState{
			SystemPrompt:     "",
			Model:            Model{ID: "gpt-4o-mini", Provider: "litellm", API: "openai-completions"},
			ThinkingLevel:    ThinkingOff,
			Tools:            []AgentTool{},
			Messages:         []Message{},
			IsStreaming:      false,
			StreamMessage:    nil,
			PendingToolCalls: make(map[string]struct{}),
		},
		listeners:    make(map[int]func(AgentEvent)),
		steeringMode: "one-at-a-time",
		followUpMode: "one-at-a-time",
	}

	if opts.InitialState != nil {
		s := opts.InitialState
		if s.SystemPrompt != "" {
			a.state.SystemPrompt = s.SystemPrompt
		}
		if s.Model.ID != "" {
			a.state.Model = s.Model
		}
		if s.ThinkingLevel != "" {
			a.state.ThinkingLevel = s.ThinkingLevel
		}
		if s.Tools != nil {
			a.state.Tools = s.Tools
		}
		if s.Messages != nil {
			a.state.Messages = s.Messages
		}
	}

	a.convertToLLM = opts.ConvertToLLM
	if a.convertToLLM == nil {
		a.convertToLLM = DefaultConvertToLLM
	}

	a.transformCtx = opts.TransformContext

	if opts.SteeringMode == "all" {
		a.steeringMode = "all"
	}
	if opts.FollowUpMode == "all" {
		a.followUpMode = "all"
	}

	a.streamFn = opts.StreamFn
	if opts.SessionID != nil {
		a.sessionID = *opts.SessionID
	}
	a.getAPIKey = opts.GetAPIKey
	a.thinkingBudgets = opts.ThinkingBudgets
	a.maxRetryDelayMs = opts.MaxRetryDelayMs

	return a
}

// State returns the current agent state.
func (a *Agent) State() *AgentState {
	return &a.state
}

// Subscribe registers an event listener and returns an unsubscribe function.
func (a *Agent) Subscribe(fn func(AgentEvent)) func() {
	a.mu.Lock()
	id := a.listenerID
	a.listenerID++
	a.listeners[id] = fn
	a.mu.Unlock()

	return func() {
		a.mu.Lock()
		delete(a.listeners, id)
		a.mu.Unlock()
	}
}

// --- State mutators ---

func (a *Agent) SetSystemPrompt(v string)       { a.state.SystemPrompt = v }
func (a *Agent) SetModel(m Model)               { a.state.Model = m }
func (a *Agent) SetThinkingLevel(l ThinkingLevel) { a.state.ThinkingLevel = l }
func (a *Agent) SetTools(t []AgentTool)          { a.state.Tools = t }

func (a *Agent) ReplaceMessages(msgs []Message) {
	cp := make([]Message, len(msgs))
	copy(cp, msgs)
	a.state.Messages = cp
}

func (a *Agent) AppendMessage(m Message) {
	a.state.Messages = append(a.state.Messages, m)
}

func (a *Agent) ClearMessages() {
	a.state.Messages = []Message{}
}

// --- Steering & Follow-up ---

// Steer queues a message to interrupt the agent mid-run.
func (a *Agent) Steer(m Message) {
	a.mu.Lock()
	a.steeringQueue = append(a.steeringQueue, m)
	a.mu.Unlock()
}

// FollowUp queues a message to process after the agent finishes.
func (a *Agent) FollowUp(m Message) {
	a.mu.Lock()
	a.followUpQueue = append(a.followUpQueue, m)
	a.mu.Unlock()
}

func (a *Agent) ClearSteeringQueue() {
	a.mu.Lock()
	a.steeringQueue = nil
	a.mu.Unlock()
}

func (a *Agent) ClearFollowUpQueue() {
	a.mu.Lock()
	a.followUpQueue = nil
	a.mu.Unlock()
}

func (a *Agent) ClearAllQueues() {
	a.mu.Lock()
	a.steeringQueue = nil
	a.followUpQueue = nil
	a.mu.Unlock()
}

func (a *Agent) HasQueuedMessages() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.steeringQueue) > 0 || len(a.followUpQueue) > 0
}

func (a *Agent) SetSteeringMode(mode string)  { a.steeringMode = mode }
func (a *Agent) GetSteeringMode() string       { return a.steeringMode }
func (a *Agent) SetFollowUpMode(mode string)   { a.followUpMode = mode }
func (a *Agent) GetFollowUpMode() string        { return a.followUpMode }

// --- Session & Config ---

func (a *Agent) SessionID() string          { return a.sessionID }
func (a *Agent) SetSessionID(v string)      { a.sessionID = v }

func (a *Agent) ThinkingBudgets() *ThinkingBudgets     { return a.thinkingBudgets }
func (a *Agent) SetThinkingBudgets(v *ThinkingBudgets)  { a.thinkingBudgets = v }

func (a *Agent) MaxRetryDelayMs() *int      { return a.maxRetryDelayMs }
func (a *Agent) SetMaxRetryDelayMs(v *int)  { a.maxRetryDelayMs = v }

// --- Control ---

// Abort cancels the current operation.
func (a *Agent) Abort() {
	a.mu.Lock()
	ch := a.abortCh
	a.mu.Unlock()

	if ch != nil {
		select {
		case <-ch:
			// already closed
		default:
			close(ch)
		}
	}
}

// WaitForIdle blocks until the agent is no longer streaming.
func (a *Agent) WaitForIdle() {
	a.mu.Lock()
	done := a.runningDone
	a.mu.Unlock()

	if done != nil {
		<-done
	}
}

// Reset clears all state and queues.
func (a *Agent) Reset() {
	a.state.Messages = []Message{}
	a.state.IsStreaming = false
	a.state.StreamMessage = nil
	a.state.PendingToolCalls = make(map[string]struct{})
	a.state.Error = nil
	a.mu.Lock()
	a.steeringQueue = nil
	a.followUpQueue = nil
	a.mu.Unlock()
}

// --- Prompt methods ---

// Prompt sends a text prompt to the agent.
func (a *Agent) Prompt(text string) error {
	content := []Content{&TextContent{Text: text}}
	msg := &UserMessage{
		Content:   content,
		Timestamp: time.Now().UnixMilli(),
	}
	return a.runLoop([]Message{msg}, false)
}

// PromptWithImages sends a text prompt with images.
func (a *Agent) PromptWithImages(text string, images []ImageContent) error {
	content := []Content{&TextContent{Text: text}}
	for i := range images {
		content = append(content, &images[i])
	}
	msg := &UserMessage{
		Content:   content,
		Timestamp: time.Now().UnixMilli(),
	}
	return a.runLoop([]Message{msg}, false)
}

// PromptMessage sends one or more pre-built messages.
func (a *Agent) PromptMessage(msgs ...Message) error {
	return a.runLoop(msgs, false)
}

// Continue from current context (for retries and queued messages).
func (a *Agent) Continue() error {
	a.mu.Lock()
	streaming := a.state.IsStreaming
	a.mu.Unlock()
	if streaming {
		return errors.New("agent is already processing. Wait for completion before continuing")
	}

	if len(a.state.Messages) == 0 {
		return errors.New("no messages to continue from")
	}

	lastMsg := a.state.Messages[len(a.state.Messages)-1]
	if lastMsg.MessageRole() == "assistant" {
		// Try steering first
		steering := a.dequeueSteeringMessages()
		if len(steering) > 0 {
			return a.runLoop(steering, true)
		}

		// Then follow-up
		followUp := a.dequeueFollowUpMessages()
		if len(followUp) > 0 {
			return a.runLoop(followUp, false)
		}

		return errors.New("cannot continue from message role: assistant")
	}

	return a.runLoop(nil, false)
}

func (a *Agent) dequeueSteeringMessages() []Message {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.steeringMode == "one-at-a-time" {
		if len(a.steeringQueue) > 0 {
			first := a.steeringQueue[0]
			a.steeringQueue = a.steeringQueue[1:]
			return []Message{first}
		}
		return nil
	}

	all := a.steeringQueue
	a.steeringQueue = nil
	return all
}

func (a *Agent) dequeueFollowUpMessages() []Message {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.followUpMode == "one-at-a-time" {
		if len(a.followUpQueue) > 0 {
			first := a.followUpQueue[0]
			a.followUpQueue = a.followUpQueue[1:]
			return []Message{first}
		}
		return nil
	}

	all := a.followUpQueue
	a.followUpQueue = nil
	return all
}

func (a *Agent) runLoop(messages []Message, skipInitialSteeringPoll bool) error {
	a.mu.Lock()
	if a.state.IsStreaming {
		a.mu.Unlock()
		return errors.New("agent is already processing a prompt. Use Steer() or FollowUp() to queue messages, or wait for completion")
	}

	if a.streamFn == nil {
		a.mu.Unlock()
		return errors.New("no stream function configured")
	}

	a.state.IsStreaming = true
	a.state.StreamMessage = nil
	a.state.Error = nil
	a.abortCh = make(chan struct{})
	a.runningDone = make(chan struct{})
	a.mu.Unlock()

	var reasoning *ThinkingLevel
	if a.state.ThinkingLevel != ThinkingOff {
		reasoning = &a.state.ThinkingLevel
	}

	context := &AgentContext{
		SystemPrompt: a.state.SystemPrompt,
		Messages:     make([]Message, len(a.state.Messages)),
		Tools:        a.state.Tools,
	}
	copy(context.Messages, a.state.Messages)

	skipSteering := skipInitialSteeringPoll

	config := AgentLoopConfig{
		Model: a.state.Model,
		StreamOptions: StreamOptions{
			Reasoning:       reasoning,
			SessionID:       &a.sessionID,
			ThinkingBudgets: a.thinkingBudgets,
			MaxRetryDelay:   a.maxRetryDelayMs,
		},
		ConvertToLLM:   a.convertToLLM,
		TransformContext: a.transformCtx,
		GetAPIKey:       a.getAPIKey,
		GetSteeringMessages: func() ([]Message, error) {
			if skipSteering {
				skipSteering = false
				return nil, nil
			}
			return a.dequeueSteeringMessages(), nil
		},
		GetFollowUpMessages: func() ([]Message, error) {
			return a.dequeueFollowUpMessages(), nil
		},
	}

	var stream *EventStream[AgentEvent, []Message]
	if messages != nil {
		stream = AgentLoop(messages, context, config, a.abortCh, a.streamFn)
	} else {
		stream = AgentLoopContinue(context, config, a.abortCh, a.streamFn)
	}

	// Process events
	for event := range stream.Events() {
		switch ev := event.(type) {
		case *MessageStartEvent:
			a.state.StreamMessage = ev.Message
		case *MessageUpdateEvent:
			if ev.Message != nil {
				a.state.StreamMessage = ev.Message
			}
		case *MessageEndEvent:
			a.state.StreamMessage = nil
			a.AppendMessage(ev.Message)
		case *ToolExecutionStartEvent:
			a.state.PendingToolCalls[ev.ToolCallID] = struct{}{}
		case *ToolExecutionEndEvent:
			delete(a.state.PendingToolCalls, ev.ToolCallID)
		case *TurnEndEvent:
			if am, ok := ev.Message.(*AssistantMessage); ok {
				if am.ErrorMessage != nil {
					a.state.Error = am.ErrorMessage
				}
			}
		case *AgentEndEvent:
			a.state.IsStreaming = false
			a.state.StreamMessage = nil
		}

		// Emit to listeners
		a.emit(event)
	}

	// Finalize
	a.mu.Lock()
	a.state.IsStreaming = false
	a.state.StreamMessage = nil
	a.state.PendingToolCalls = make(map[string]struct{})
	a.abortCh = nil
	done := a.runningDone
	a.runningDone = nil
	a.mu.Unlock()

	if done != nil {
		close(done)
	}

	return nil
}

func (a *Agent) emit(e AgentEvent) {
	a.mu.Lock()
	listeners := make([]func(AgentEvent), 0, len(a.listeners))
	for _, fn := range a.listeners {
		listeners = append(listeners, fn)
	}
	a.mu.Unlock()

	for _, fn := range listeners {
		fn(e)
	}
}
