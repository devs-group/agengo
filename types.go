// Package piagent provides a Go implementation of the pi-agent-core library.
// It implements an agent runtime with tool calling, state management, and streaming support.
// Designed to work with LiteLLM (OpenAI-compatible) but supports any provider.
package agengo

import "encoding/json"

// --- Content Types ---

// Content is the interface implemented by all content blocks (text, image).
// Used in user messages and tool results.
type Content interface {
	ContentType() string
}

// AssistantContent is the interface for content blocks in assistant messages.
// Includes text, thinking, and tool calls.
type AssistantContent interface {
	ContentType() string
}

// TextContent represents a text content block.
type TextContent struct {
	Text          string  `json:"text"`
	TextSignature *string `json:"textSignature,omitempty"`
}

func (t *TextContent) ContentType() string { return "text" }

// ImageContent represents a base64-encoded image content block.
type ImageContent struct {
	Data     string `json:"data"`     // base64-encoded
	MimeType string `json:"mimeType"` // e.g., "image/jpeg", "image/png"
}

func (i *ImageContent) ContentType() string { return "image" }

// ThinkingContent represents AI reasoning/thinking content.
type ThinkingContent struct {
	Thinking          string  `json:"thinking"`
	ThinkingSignature *string `json:"thinkingSignature,omitempty"`
}

func (t *ThinkingContent) ContentType() string { return "thinking" }

// ToolCall represents a tool invocation request from the assistant.
type ToolCall struct {
	ID               string         `json:"id"`
	Name             string         `json:"name"`
	Arguments        map[string]any `json:"arguments"`
	ThoughtSignature *string        `json:"thoughtSignature,omitempty"` // Google-specific
}

func (t *ToolCall) ContentType() string { return "toolCall" }

// --- Stop Reason ---

// StopReason indicates why the assistant stopped generating.
type StopReason string

const (
	StopReasonStop    StopReason = "stop"
	StopReasonLength  StopReason = "length"
	StopReasonToolUse StopReason = "toolUse"
	StopReasonError   StopReason = "error"
	StopReasonAborted StopReason = "aborted"
)

// --- Usage ---

// UsageCost represents token costs in dollars.
type UsageCost struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cacheRead"`
	CacheWrite float64 `json:"cacheWrite"`
	Total      float64 `json:"total"`
}

// Usage represents token usage and cost for a response.
type Usage struct {
	Input       int       `json:"input"`
	Output      int       `json:"output"`
	CacheRead   int       `json:"cacheRead"`
	CacheWrite  int       `json:"cacheWrite"`
	TotalTokens int       `json:"totalTokens"`
	Cost        UsageCost `json:"cost"`
}

// ZeroUsage returns a Usage with all values set to zero.
func ZeroUsage() Usage {
	return Usage{}
}

// --- Message Types ---

// Message is the interface implemented by all message types.
type Message interface {
	MessageRole() string
}

// UserMessage represents a message from the user.
type UserMessage struct {
	Content   []Content `json:"-"` // TextContent or ImageContent
	Timestamp int64     `json:"timestamp"`
}

func (m *UserMessage) MessageRole() string { return "user" }

// AssistantMessage represents a response from the LLM.
type AssistantMessage struct {
	Content      []AssistantContent `json:"-"` // TextContent, ThinkingContent, ToolCall
	API          string             `json:"api"`
	Provider     string             `json:"provider"`
	Model        string             `json:"model"`
	Usage        Usage              `json:"usage"`
	StopReason   StopReason         `json:"stopReason"`
	ErrorMessage *string            `json:"errorMessage,omitempty"`
	Timestamp    int64              `json:"timestamp"`
}

func (m *AssistantMessage) MessageRole() string { return "assistant" }

// ToolResultMessage represents the result of a tool execution.
type ToolResultMessage struct {
	ToolCallID string         `json:"toolCallId"`
	ToolName   string         `json:"toolName"`
	Content    []Content      `json:"-"` // TextContent or ImageContent
	Details    map[string]any `json:"details,omitempty"`
	IsError    bool           `json:"isError"`
	Timestamp  int64          `json:"timestamp"`
}

func (m *ToolResultMessage) MessageRole() string { return "toolResult" }

// --- ThinkingLevel ---

// ThinkingLevel controls the reasoning/thinking level for models that support it.
type ThinkingLevel string

const (
	ThinkingOff     ThinkingLevel = "off"
	ThinkingMinimal ThinkingLevel = "minimal"
	ThinkingLow     ThinkingLevel = "low"
	ThinkingMedium  ThinkingLevel = "medium"
	ThinkingHigh    ThinkingLevel = "high"
	ThinkingXHigh   ThinkingLevel = "xhigh"
)

// ThinkingBudgets defines token budgets for each thinking level (token-based providers).
type ThinkingBudgets struct {
	Minimal *int `json:"minimal,omitempty"`
	Low     *int `json:"low,omitempty"`
	Medium  *int `json:"medium,omitempty"`
	High    *int `json:"high,omitempty"`
}

// --- Model ---

// ModelCost represents token pricing per million tokens.
type ModelCost struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cacheRead"`
	CacheWrite float64 `json:"cacheWrite"`
}

// Model describes an LLM model and its capabilities.
type Model struct {
	ID            string            `json:"id"`
	Name          string            `json:"name"`
	API           string            `json:"api"`       // e.g., "openai-completions"
	Provider      string            `json:"provider"`  // e.g., "openai", "litellm"
	BaseURL       string            `json:"baseUrl"`
	Reasoning     bool              `json:"reasoning"`
	InputTypes    []string          `json:"input"`          // e.g., ["text", "image"]
	Cost          ModelCost         `json:"cost"`
	ContextWindow int               `json:"contextWindow"`
	MaxTokens     int               `json:"maxTokens"`
	Headers       map[string]string `json:"headers,omitempty"`
}

// --- Tool ---

// AgentToolResult is the return value from tool execution.
type AgentToolResult struct {
	Content []Content      `json:"-"`
	Details map[string]any `json:"details,omitempty"`
}

// AgentToolUpdateCallback is called during streaming tool execution to report progress.
type AgentToolUpdateCallback func(partialResult *AgentToolResult)

// AgentTool defines a tool that the agent can use.
type AgentTool struct {
	Name        string          `json:"name"`
	Label       string          `json:"label"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"` // JSON Schema

	// Execute runs the tool. signal channel is closed when the operation should be cancelled.
	Execute func(
		toolCallID string,
		params map[string]any,
		signal <-chan struct{},
		onUpdate AgentToolUpdateCallback,
	) (*AgentToolResult, error)
}

// --- Context ---

// Context is the LLM-level context (system prompt + messages + tools).
type Context struct {
	SystemPrompt string    `json:"systemPrompt,omitempty"`
	Messages     []Message `json:"-"`
	Tools        []AgentTool `json:"-"`
}

// AgentContext is like Context but uses AgentMessage (can include custom types).
type AgentContext struct {
	SystemPrompt string      `json:"systemPrompt,omitempty"`
	Messages     []Message   `json:"-"`
	Tools        []AgentTool `json:"-"`
}

// --- AgentState ---

// AgentState contains all configuration and conversation state for an agent.
type AgentState struct {
	SystemPrompt     string              `json:"systemPrompt"`
	Model            Model               `json:"model"`
	ThinkingLevel    ThinkingLevel       `json:"thinkingLevel"`
	Tools            []AgentTool         `json:"-"`
	Messages         []Message           `json:"-"`
	IsStreaming      bool                `json:"isStreaming"`
	StreamMessage    Message             `json:"-"` // Partial message during streaming
	PendingToolCalls map[string]struct{} `json:"-"` // Set of active tool call IDs
	Error            *string             `json:"error,omitempty"`
}

// --- StreamOptions ---

// StreamOptions configures an LLM streaming call.
type StreamOptions struct {
	Temperature    *float64       `json:"temperature,omitempty"`
	MaxTokens      *int           `json:"maxTokens,omitempty"`
	APIKey         *string        `json:"apiKey,omitempty"`
	SessionID      *string        `json:"sessionId,omitempty"`
	Reasoning      *ThinkingLevel `json:"reasoning,omitempty"`
	ThinkingBudgets *ThinkingBudgets `json:"thinkingBudgets,omitempty"`
	MaxRetryDelay  *int           `json:"maxRetryDelayMs,omitempty"`
	Signal         <-chan struct{} `json:"-"` // Cancellation signal
	Headers        map[string]string `json:"headers,omitempty"`
}

// --- StreamFn ---

// StreamFn is the function type for streaming LLM responses.
// It takes a model, context, and options and returns an event stream.
type StreamFn func(model Model, ctx Context, opts StreamOptions) *EventStream[AssistantMessageEvent, *AssistantMessage]

// --- AgentEvent ---

// AgentEvent is the interface for all agent lifecycle events.
type AgentEvent interface {
	EventType() string
}

// AgentStartEvent signals the beginning of an agent run.
type AgentStartEvent struct{}

func (e *AgentStartEvent) EventType() string { return "agent_start" }

// AgentEndEvent signals the end of an agent run with all new messages.
type AgentEndEvent struct {
	Messages []Message
}

func (e *AgentEndEvent) EventType() string { return "agent_end" }

// TurnStartEvent signals the beginning of a turn (one LLM call + tool executions).
type TurnStartEvent struct{}

func (e *TurnStartEvent) EventType() string { return "turn_start" }

// TurnEndEvent signals the end of a turn with the assistant message and tool results.
type TurnEndEvent struct {
	Message     Message
	ToolResults []*ToolResultMessage
}

func (e *TurnEndEvent) EventType() string { return "turn_end" }

// MessageStartEvent signals the beginning of a message (user, assistant, or toolResult).
type MessageStartEvent struct {
	Message Message
}

func (e *MessageStartEvent) EventType() string { return "message_start" }

// MessageUpdateEvent is emitted during assistant message streaming.
type MessageUpdateEvent struct {
	Message               Message
	AssistantMessageEvent AssistantMessageEvent
}

func (e *MessageUpdateEvent) EventType() string { return "message_update" }

// MessageEndEvent signals a message is complete.
type MessageEndEvent struct {
	Message Message
}

func (e *MessageEndEvent) EventType() string { return "message_end" }

// ToolExecutionStartEvent signals the beginning of a tool execution.
type ToolExecutionStartEvent struct {
	ToolCallID string
	ToolName   string
	Args       map[string]any
}

func (e *ToolExecutionStartEvent) EventType() string { return "tool_execution_start" }

// ToolExecutionUpdateEvent is emitted during streaming tool execution.
type ToolExecutionUpdateEvent struct {
	ToolCallID    string
	ToolName      string
	Args          map[string]any
	PartialResult *AgentToolResult
}

func (e *ToolExecutionUpdateEvent) EventType() string { return "tool_execution_update" }

// ToolExecutionEndEvent signals the completion of a tool execution.
type ToolExecutionEndEvent struct {
	ToolCallID string
	ToolName   string
	Result     *AgentToolResult
	IsError    bool
}

func (e *ToolExecutionEndEvent) EventType() string { return "tool_execution_end" }

// --- AssistantMessageEvent (streaming events) ---

// AssistantMessageEvent is the interface for LLM streaming events.
type AssistantMessageEvent interface {
	StreamEventType() string
}

// StreamStartEvent signals the start of streaming.
type StreamStartEvent struct {
	Partial *AssistantMessage
}

func (e *StreamStartEvent) StreamEventType() string { return "start" }

// StreamTextStartEvent signals the start of a text content block.
type StreamTextStartEvent struct {
	ContentIndex int
	Partial      *AssistantMessage
}

func (e *StreamTextStartEvent) StreamEventType() string { return "text_start" }

// StreamTextDeltaEvent carries a text content delta.
type StreamTextDeltaEvent struct {
	ContentIndex int
	Delta        string
	Partial      *AssistantMessage
}

func (e *StreamTextDeltaEvent) StreamEventType() string { return "text_delta" }

// StreamTextEndEvent signals the end of a text content block.
type StreamTextEndEvent struct {
	ContentIndex int
	Content      string
	Partial      *AssistantMessage
}

func (e *StreamTextEndEvent) StreamEventType() string { return "text_end" }

// StreamThinkingStartEvent signals the start of a thinking content block.
type StreamThinkingStartEvent struct {
	ContentIndex int
	Partial      *AssistantMessage
}

func (e *StreamThinkingStartEvent) StreamEventType() string { return "thinking_start" }

// StreamThinkingDeltaEvent carries a thinking content delta.
type StreamThinkingDeltaEvent struct {
	ContentIndex int
	Delta        string
	Partial      *AssistantMessage
}

func (e *StreamThinkingDeltaEvent) StreamEventType() string { return "thinking_delta" }

// StreamThinkingEndEvent signals the end of a thinking content block.
type StreamThinkingEndEvent struct {
	ContentIndex int
	Content      string
	Partial      *AssistantMessage
}

func (e *StreamThinkingEndEvent) StreamEventType() string { return "thinking_end" }

// StreamToolCallStartEvent signals the start of a tool call.
type StreamToolCallStartEvent struct {
	ContentIndex int
	Partial      *AssistantMessage
}

func (e *StreamToolCallStartEvent) StreamEventType() string { return "toolcall_start" }

// StreamToolCallDeltaEvent carries a tool call argument delta.
type StreamToolCallDeltaEvent struct {
	ContentIndex int
	Delta        string
	Partial      *AssistantMessage
}

func (e *StreamToolCallDeltaEvent) StreamEventType() string { return "toolcall_delta" }

// StreamToolCallEndEvent signals the end of a tool call.
type StreamToolCallEndEvent struct {
	ContentIndex  int
	ToolCallValue ToolCall
	Partial       *AssistantMessage
}

func (e *StreamToolCallEndEvent) StreamEventType() string { return "toolcall_end" }

// StreamDoneEvent signals successful completion.
type StreamDoneEvent struct {
	Reason       StopReason
	FinalMessage *AssistantMessage
}

func (e *StreamDoneEvent) StreamEventType() string { return "done" }

// StreamErrorEvent signals an error during streaming.
type StreamErrorEvent struct {
	Reason      StopReason
	ErrorResult *AssistantMessage
}

func (e *StreamErrorEvent) StreamEventType() string { return "error" }

// --- AgentLoopConfig ---

// ConvertToLLMFn transforms AgentMessages to LLM-compatible Messages before each call.
type ConvertToLLMFn func(messages []Message) ([]Message, error)

// TransformContextFn optionally transforms context before convertToLLM.
type TransformContextFn func(messages []Message, signal <-chan struct{}) ([]Message, error)

// GetAPIKeyFn resolves an API key dynamically (for expiring tokens).
type GetAPIKeyFn func(provider string) (string, error)

// GetSteeringMessagesFn returns steering messages to inject mid-run.
type GetSteeringMessagesFn func() ([]Message, error)

// GetFollowUpMessagesFn returns follow-up messages after agent would stop.
type GetFollowUpMessagesFn func() ([]Message, error)

// AgentLoopConfig configures the agent loop.
type AgentLoopConfig struct {
	Model              Model
	StreamOptions      StreamOptions
	ConvertToLLM       ConvertToLLMFn
	TransformContext   TransformContextFn
	GetAPIKey          GetAPIKeyFn
	GetSteeringMessages GetSteeringMessagesFn
	GetFollowUpMessages GetFollowUpMessagesFn
}

// --- Proxy Types ---

// ProxyStreamOptions extends StreamOptions for proxy-based streaming.
type ProxyStreamOptions struct {
	StreamOptions
	AuthToken string `json:"authToken"`
	ProxyURL  string `json:"proxyUrl"`
}

// ProxyAssistantMessageEvent represents events from the proxy server.
type ProxyAssistantMessageEvent struct {
	Type             string     `json:"type"`
	ContentIndex     int        `json:"contentIndex,omitempty"`
	Delta            string     `json:"delta,omitempty"`
	ContentSignature string     `json:"contentSignature,omitempty"`
	ID               string     `json:"id,omitempty"`       // for toolcall_start
	ToolName         string     `json:"toolName,omitempty"` // for toolcall_start
	Reason           StopReason `json:"reason,omitempty"`   // for done/error
	ErrorMessage     string     `json:"errorMessage,omitempty"`
	UsageData        *Usage     `json:"usage,omitempty"`
}
