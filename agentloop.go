package agengo

import (
	"fmt"
	"time"
)

// AgentLoop starts an agent loop with new prompt messages.
// The prompts are added to the context and events are emitted for them.
func AgentLoop(
	prompts []Message,
	context *AgentContext,
	config AgentLoopConfig,
	signal <-chan struct{},
	streamFn StreamFn,
) *EventStream[AgentEvent, []Message] {
	stream := newAgentEventStream()

	go func() {
		newMessages := make([]Message, 0, len(prompts))
		newMessages = append(newMessages, prompts...)

		currentContext := &AgentContext{
			SystemPrompt: context.SystemPrompt,
			Messages:     make([]Message, 0, len(context.Messages)+len(prompts)),
			Tools:        context.Tools,
		}
		currentContext.Messages = append(currentContext.Messages, context.Messages...)
		currentContext.Messages = append(currentContext.Messages, prompts...)

		stream.Push(&AgentStartEvent{})
		stream.Push(&TurnStartEvent{})

		for _, prompt := range prompts {
			stream.Push(&MessageStartEvent{Message: prompt})
			stream.Push(&MessageEndEvent{Message: prompt})
		}

		runLoop(currentContext, newMessages, config, signal, stream, streamFn)
	}()

	return stream
}

// AgentLoopContinue continues an agent loop from existing context without adding new messages.
// The last message must not be an assistant message.
func AgentLoopContinue(
	context *AgentContext,
	config AgentLoopConfig,
	signal <-chan struct{},
	streamFn StreamFn,
) *EventStream[AgentEvent, []Message] {
	if len(context.Messages) == 0 {
		panic("cannot continue: no messages in context")
	}
	if context.Messages[len(context.Messages)-1].MessageRole() == "assistant" {
		panic("cannot continue from message role: assistant")
	}

	stream := newAgentEventStream()

	go func() {
		newMessages := make([]Message, 0)
		currentContext := &AgentContext{
			SystemPrompt: context.SystemPrompt,
			Messages:     make([]Message, len(context.Messages)),
			Tools:        context.Tools,
		}
		copy(currentContext.Messages, context.Messages)

		stream.Push(&AgentStartEvent{})
		stream.Push(&TurnStartEvent{})

		runLoop(currentContext, newMessages, config, signal, stream, streamFn)
	}()

	return stream
}

func newAgentEventStream() *EventStream[AgentEvent, []Message] {
	return NewEventStream[AgentEvent, []Message](
		func(event AgentEvent) bool { return event.EventType() == "agent_end" },
		func(event AgentEvent) []Message {
			if ae, ok := event.(*AgentEndEvent); ok {
				return ae.Messages
			}
			return nil
		},
	)
}

// runLoop is the main loop logic shared by AgentLoop and AgentLoopContinue.
func runLoop(
	currentContext *AgentContext,
	newMessages []Message,
	config AgentLoopConfig,
	signal <-chan struct{},
	stream *EventStream[AgentEvent, []Message],
	streamFn StreamFn,
) {
	firstTurn := true

	// Check for initial steering messages
	var pendingMessages []Message
	if config.GetSteeringMessages != nil {
		msgs, err := config.GetSteeringMessages()
		if err == nil && len(msgs) > 0 {
			pendingMessages = msgs
		}
	}

	// Outer loop: continues when follow-up messages arrive
	for {
		hasMoreToolCalls := true
		var steeringAfterTools []Message

		// Inner loop: process tool calls and steering messages
		for hasMoreToolCalls || len(pendingMessages) > 0 {
			if !firstTurn {
				stream.Push(&TurnStartEvent{})
			} else {
				firstTurn = false
			}

			// Process pending messages
			if len(pendingMessages) > 0 {
				for _, msg := range pendingMessages {
					stream.Push(&MessageStartEvent{Message: msg})
					stream.Push(&MessageEndEvent{Message: msg})
					currentContext.Messages = append(currentContext.Messages, msg)
					newMessages = append(newMessages, msg)
				}
				pendingMessages = nil
			}

			// Stream assistant response
			message := streamAssistantResponse(currentContext, config, signal, stream, streamFn)
			newMessages = append(newMessages, message)

			if message.StopReason == StopReasonError || message.StopReason == StopReasonAborted {
				stream.Push(&TurnEndEvent{Message: message, ToolResults: nil})
				stream.Push(&AgentEndEvent{Messages: newMessages})
				stream.End(newMessages)
				return
			}

			// Check for tool calls
			var toolCalls []*ToolCall
			for _, c := range message.Content {
				if tc, ok := c.(*ToolCall); ok {
					toolCalls = append(toolCalls, tc)
				}
			}
			hasMoreToolCalls = len(toolCalls) > 0

			var toolResults []*ToolResultMessage
			if hasMoreToolCalls {
				results, steering := executeToolCalls(
					currentContext.Tools,
					message,
					signal,
					stream,
					config.GetSteeringMessages,
				)
				toolResults = results
				steeringAfterTools = steering

				for _, result := range toolResults {
					currentContext.Messages = append(currentContext.Messages, result)
					newMessages = append(newMessages, result)
				}
			}

			stream.Push(&TurnEndEvent{Message: message, ToolResults: toolResults})

			// Get steering messages after turn completes
			if len(steeringAfterTools) > 0 {
				pendingMessages = steeringAfterTools
				steeringAfterTools = nil
			} else if config.GetSteeringMessages != nil {
				msgs, err := config.GetSteeringMessages()
				if err == nil && len(msgs) > 0 {
					pendingMessages = msgs
				}
			}
		}

		// Agent would stop. Check for follow-up messages.
		if config.GetFollowUpMessages != nil {
			followUp, err := config.GetFollowUpMessages()
			if err == nil && len(followUp) > 0 {
				pendingMessages = followUp
				continue
			}
		}

		break
	}

	stream.Push(&AgentEndEvent{Messages: newMessages})
	stream.End(newMessages)
}

// streamAssistantResponse streams an LLM response and returns the final assistant message.
func streamAssistantResponse(
	context *AgentContext,
	config AgentLoopConfig,
	signal <-chan struct{},
	stream *EventStream[AgentEvent, []Message],
	streamFn StreamFn,
) *AssistantMessage {
	// Apply context transform
	messages := context.Messages
	if config.TransformContext != nil {
		transformed, err := config.TransformContext(messages, signal)
		if err == nil {
			messages = transformed
		}
	}

	// Convert to LLM-compatible messages
	var llmMessages []Message
	if config.ConvertToLLM != nil {
		converted, err := config.ConvertToLLM(messages)
		if err == nil {
			llmMessages = converted
		}
	} else {
		llmMessages = messages
	}

	// Build LLM context
	llmContext := Context{
		SystemPrompt: context.SystemPrompt,
		Messages:     llmMessages,
		Tools:        context.Tools,
	}

	// Resolve API key
	opts := config.StreamOptions
	if config.GetAPIKey != nil {
		key, err := config.GetAPIKey(config.Model.Provider)
		if err == nil && key != "" {
			opts.APIKey = &key
		}
	}

	// Call stream function
	response := streamFn(config.Model, llmContext, opts)

	var finalMessage *AssistantMessage
	addedPartial := false

	for event := range response.Events() {
		switch ev := event.(type) {
		case *StreamStartEvent:
			if ev.Partial != nil {
				context.Messages = append(context.Messages, ev.Partial)
				addedPartial = true
				stream.Push(&MessageStartEvent{Message: ev.Partial})
			}

		case *StreamTextStartEvent, *StreamTextDeltaEvent, *StreamTextEndEvent,
			*StreamThinkingStartEvent, *StreamThinkingDeltaEvent, *StreamThinkingEndEvent,
			*StreamToolCallStartEvent, *StreamToolCallDeltaEvent, *StreamToolCallEndEvent:
			stream.Push(&MessageUpdateEvent{
				Message:               nil, // Partial updates
				AssistantMessageEvent: event,
			})

		case *StreamDoneEvent:
			finalMessage = ev.FinalMessage
		case *StreamErrorEvent:
			finalMessage = ev.ErrorResult
		}
	}

	if finalMessage == nil {
		finalMessage = response.Result()
	}

	if finalMessage == nil {
		// Fallback error message
		errMsg := "stream ended without result"
		finalMessage = &AssistantMessage{
			Content:      []AssistantContent{&TextContent{Text: ""}},
			API:          config.Model.API,
			Provider:     config.Model.Provider,
			Model:        config.Model.ID,
			Usage:        ZeroUsage(),
			StopReason:   StopReasonError,
			ErrorMessage: &errMsg,
			Timestamp:    time.Now().UnixMilli(),
		}
	}

	if addedPartial {
		context.Messages[len(context.Messages)-1] = finalMessage
	} else {
		context.Messages = append(context.Messages, finalMessage)
	}

	if !addedPartial {
		stream.Push(&MessageStartEvent{Message: finalMessage})
	}
	stream.Push(&MessageEndEvent{Message: finalMessage})

	return finalMessage
}

// executeToolCalls executes tool calls from an assistant message.
func executeToolCalls(
	tools []AgentTool,
	assistantMessage *AssistantMessage,
	signal <-chan struct{},
	stream *EventStream[AgentEvent, []Message],
	getSteeringMessages GetSteeringMessagesFn,
) ([]*ToolResultMessage, []Message) {
	var toolCalls []*ToolCall
	for _, c := range assistantMessage.Content {
		if tc, ok := c.(*ToolCall); ok {
			toolCalls = append(toolCalls, tc)
		}
	}

	results := make([]*ToolResultMessage, 0, len(toolCalls))
	var steeringMessages []Message

	for i, toolCall := range toolCalls {
		tool := findTool(tools, toolCall.Name)

		stream.Push(&ToolExecutionStartEvent{
			ToolCallID: toolCall.ID,
			ToolName:   toolCall.Name,
			Args:       toolCall.Arguments,
		})

		var result *AgentToolResult
		isError := false

		if tool == nil {
			result = &AgentToolResult{
				Content: []Content{&TextContent{Text: fmt.Sprintf("Tool %s not found", toolCall.Name)}},
				Details: map[string]any{},
			}
			isError = true
		} else {
			// Validate arguments
			validatedArgs, err := ValidateToolArguments(tool, toolCall)
			if err != nil {
				result = &AgentToolResult{
					Content: []Content{&TextContent{Text: err.Error()}},
					Details: map[string]any{},
				}
				isError = true
			} else {
				// Execute the tool
				execResult, execErr := tool.Execute(toolCall.ID, validatedArgs, signal, func(partial *AgentToolResult) {
					stream.Push(&ToolExecutionUpdateEvent{
						ToolCallID:    toolCall.ID,
						ToolName:      toolCall.Name,
						Args:          toolCall.Arguments,
						PartialResult: partial,
					})
				})
				if execErr != nil {
					result = &AgentToolResult{
						Content: []Content{&TextContent{Text: execErr.Error()}},
						Details: map[string]any{},
					}
					isError = true
				} else {
					result = execResult
				}
			}
		}

		stream.Push(&ToolExecutionEndEvent{
			ToolCallID: toolCall.ID,
			ToolName:   toolCall.Name,
			Result:     result,
			IsError:    isError,
		})

		toolResultMsg := &ToolResultMessage{
			ToolCallID: toolCall.ID,
			ToolName:   toolCall.Name,
			Content:    result.Content,
			Details:    result.Details,
			IsError:    isError,
			Timestamp:  time.Now().UnixMilli(),
		}

		results = append(results, toolResultMsg)
		stream.Push(&MessageStartEvent{Message: toolResultMsg})
		stream.Push(&MessageEndEvent{Message: toolResultMsg})

		// Check for steering messages - skip remaining tools if user interrupted
		if getSteeringMessages != nil {
			steering, err := getSteeringMessages()
			if err == nil && len(steering) > 0 {
				steeringMessages = steering
				// Skip remaining tool calls
				for _, skipped := range toolCalls[i+1:] {
					results = append(results, skipToolCall(skipped, stream))
				}
				break
			}
		}
	}

	return results, steeringMessages
}

// skipToolCall creates a skipped tool result for an interrupted tool call.
func skipToolCall(
	toolCall *ToolCall,
	stream *EventStream[AgentEvent, []Message],
) *ToolResultMessage {
	result := &AgentToolResult{
		Content: []Content{&TextContent{Text: "Skipped due to queued user message."}},
		Details: map[string]any{},
	}

	stream.Push(&ToolExecutionStartEvent{
		ToolCallID: toolCall.ID,
		ToolName:   toolCall.Name,
		Args:       toolCall.Arguments,
	})
	stream.Push(&ToolExecutionEndEvent{
		ToolCallID: toolCall.ID,
		ToolName:   toolCall.Name,
		Result:     result,
		IsError:    true,
	})

	toolResultMsg := &ToolResultMessage{
		ToolCallID: toolCall.ID,
		ToolName:   toolCall.Name,
		Content:    result.Content,
		Details:    map[string]any{},
		IsError:    true,
		Timestamp:  time.Now().UnixMilli(),
	}

	stream.Push(&MessageStartEvent{Message: toolResultMsg})
	stream.Push(&MessageEndEvent{Message: toolResultMsg})

	return toolResultMsg
}

func findTool(tools []AgentTool, name string) *AgentTool {
	for i := range tools {
		if tools[i].Name == name {
			return &tools[i]
		}
	}
	return nil
}
