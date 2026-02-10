package agengo

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// StreamProxy creates a streaming function that proxies LLM calls through a server.
// The server manages auth and proxies to LLM providers via SSE.
func StreamProxy(
	model Model,
	llmCtx Context,
	opts ProxyStreamOptions,
) *EventStream[AssistantMessageEvent, *AssistantMessage] {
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
		partial := &AssistantMessage{
			Content:    make([]AssistantContent, 0),
			API:        model.API,
			Provider:   model.Provider,
			Model:      model.ID,
			Usage:      ZeroUsage(),
			StopReason: StopReasonStop,
			Timestamp:  time.Now().UnixMilli(),
		}

		// Build request body
		type requestOptions struct {
			Temperature *float64       `json:"temperature,omitempty"`
			MaxTokens   *int           `json:"maxTokens,omitempty"`
			Reasoning   *ThinkingLevel `json:"reasoning,omitempty"`
		}
		body := map[string]any{
			"model":   model,
			"context": llmCtx,
			"options": requestOptions{
				Temperature: opts.Temperature,
				MaxTokens:   opts.MaxTokens,
				Reasoning:   opts.Reasoning,
			},
		}

		bodyBytes, err := json.Marshal(body)
		if err != nil {
			emitProxyError(stream, partial, opts.Signal, fmt.Sprintf("failed to marshal request: %v", err))
			return
		}

		// Build HTTP request with context for cancellation
		ctx := context.Background()
		if opts.Signal != nil {
			var cancel context.CancelFunc
			ctx, cancel = context.WithCancel(ctx)
			go func() {
				select {
				case <-opts.Signal:
					cancel()
				case <-ctx.Done():
				}
			}()
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, opts.ProxyURL+"/api/stream", bytes.NewReader(bodyBytes))
		if err != nil {
			emitProxyError(stream, partial, opts.Signal, fmt.Sprintf("failed to create request: %v", err))
			return
		}

		req.Header.Set("Authorization", "Bearer "+opts.AuthToken)
		req.Header.Set("Content-Type", "application/json")

		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			reason := "error"
			if opts.Signal != nil {
				select {
				case <-opts.Signal:
					reason = "aborted"
				default:
				}
			}
			if reason == "aborted" {
				partial.StopReason = StopReasonAborted
				errMsg := "Request aborted by user"
				partial.ErrorMessage = &errMsg
				stream.Push(&StreamErrorEvent{Reason: StopReasonAborted, ErrorResult: partial})
			} else {
				emitProxyError(stream, partial, opts.Signal, err.Error())
			}
			stream.End()
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			var errData struct {
				Error string `json:"error"`
			}
			errMsg := fmt.Sprintf("Proxy error: %d %s", resp.StatusCode, resp.Status)
			if json.NewDecoder(resp.Body).Decode(&errData) == nil && errData.Error != "" {
				errMsg = fmt.Sprintf("Proxy error: %s", errData.Error)
			}
			emitProxyError(stream, partial, opts.Signal, errMsg)
			stream.End()
			return
		}

		// Read SSE events
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			line := scanner.Text()

			// Check abort
			if opts.Signal != nil {
				select {
				case <-opts.Signal:
					partial.StopReason = StopReasonAborted
					errMsg := "Request aborted by user"
					partial.ErrorMessage = &errMsg
					stream.Push(&StreamErrorEvent{Reason: StopReasonAborted, ErrorResult: partial})
					stream.End()
					return
				default:
				}
			}

			if !strings.HasPrefix(line, "data: ") {
				continue
			}

			data := strings.TrimSpace(line[6:])
			if data == "" {
				continue
			}

			var proxyEvent ProxyAssistantMessageEvent
			if err := json.Unmarshal([]byte(data), &proxyEvent); err != nil {
				continue
			}

			event := processProxyEvent(proxyEvent, partial)
			if event != nil {
				stream.Push(event)
			}
		}

		// Check if scanner exited due to abort
		if opts.Signal != nil {
			select {
			case <-opts.Signal:
				partial.StopReason = StopReasonAborted
				errMsg := "Request aborted by user"
				partial.ErrorMessage = &errMsg
				stream.Push(&StreamErrorEvent{Reason: StopReasonAborted, ErrorResult: partial})
				stream.End()
				return
			default:
			}
		}

		stream.End()
	}()

	return stream
}

// processProxyEvent processes a proxy event and updates the partial message.
func processProxyEvent(
	proxyEvent ProxyAssistantMessageEvent,
	partial *AssistantMessage,
) AssistantMessageEvent {
	switch proxyEvent.Type {
	case "start":
		return &StreamStartEvent{Partial: partial}

	case "text_start":
		ensureContentSlot(partial, proxyEvent.ContentIndex)
		partial.Content[proxyEvent.ContentIndex] = &TextContent{Text: ""}
		return &StreamTextStartEvent{ContentIndex: proxyEvent.ContentIndex, Partial: partial}

	case "text_delta":
		if tc, ok := getTextContent(partial, proxyEvent.ContentIndex); ok {
			tc.Text += proxyEvent.Delta
			return &StreamTextDeltaEvent{ContentIndex: proxyEvent.ContentIndex, Delta: proxyEvent.Delta, Partial: partial}
		}
		return nil

	case "text_end":
		if tc, ok := getTextContent(partial, proxyEvent.ContentIndex); ok {
			if proxyEvent.ContentSignature != "" {
				tc.TextSignature = &proxyEvent.ContentSignature
			}
			return &StreamTextEndEvent{ContentIndex: proxyEvent.ContentIndex, Content: tc.Text, Partial: partial}
		}
		return nil

	case "thinking_start":
		ensureContentSlot(partial, proxyEvent.ContentIndex)
		partial.Content[proxyEvent.ContentIndex] = &ThinkingContent{Thinking: ""}
		return &StreamThinkingStartEvent{ContentIndex: proxyEvent.ContentIndex, Partial: partial}

	case "thinking_delta":
		if tc, ok := getThinkingContent(partial, proxyEvent.ContentIndex); ok {
			tc.Thinking += proxyEvent.Delta
			return &StreamThinkingDeltaEvent{ContentIndex: proxyEvent.ContentIndex, Delta: proxyEvent.Delta, Partial: partial}
		}
		return nil

	case "thinking_end":
		if tc, ok := getThinkingContent(partial, proxyEvent.ContentIndex); ok {
			if proxyEvent.ContentSignature != "" {
				tc.ThinkingSignature = &proxyEvent.ContentSignature
			}
			return &StreamThinkingEndEvent{ContentIndex: proxyEvent.ContentIndex, Content: tc.Thinking, Partial: partial}
		}
		return nil

	case "toolcall_start":
		ensureContentSlot(partial, proxyEvent.ContentIndex)
		partial.Content[proxyEvent.ContentIndex] = &ToolCall{
			ID:        proxyEvent.ID,
			Name:      proxyEvent.ToolName,
			Arguments: map[string]any{},
		}
		return &StreamToolCallStartEvent{ContentIndex: proxyEvent.ContentIndex, Partial: partial}

	case "toolcall_delta":
		if proxyEvent.ContentIndex < len(partial.Content) {
			if tc, ok := partial.Content[proxyEvent.ContentIndex].(*ToolCall); ok {
				// Accumulate JSON deltas and parse
				if tc.Arguments == nil {
					tc.Arguments = map[string]any{}
				}
				// Store partial JSON in a special key, then parse
				raw, _ := tc.Arguments["__partialJson"].(string)
				raw += proxyEvent.Delta
				tc.Arguments["__partialJson"] = raw
				parsed := ParseStreamingJSON(raw)
				for k, v := range parsed {
					if k != "__partialJson" {
						tc.Arguments[k] = v
					}
				}
				return &StreamToolCallDeltaEvent{ContentIndex: proxyEvent.ContentIndex, Delta: proxyEvent.Delta, Partial: partial}
			}
		}
		return nil

	case "toolcall_end":
		if proxyEvent.ContentIndex < len(partial.Content) {
			if tc, ok := partial.Content[proxyEvent.ContentIndex].(*ToolCall); ok {
				// Clean up partial JSON tracking
				delete(tc.Arguments, "__partialJson")
				return &StreamToolCallEndEvent{
					ContentIndex:  proxyEvent.ContentIndex,
					ToolCallValue: *tc,
					Partial:       partial,
				}
			}
		}
		return nil

	case "done":
		partial.StopReason = proxyEvent.Reason
		if proxyEvent.UsageData != nil {
			partial.Usage = *proxyEvent.UsageData
		}
		return &StreamDoneEvent{Reason: proxyEvent.Reason, FinalMessage: partial}

	case "error":
		partial.StopReason = proxyEvent.Reason
		if proxyEvent.ErrorMessage != "" {
			partial.ErrorMessage = &proxyEvent.ErrorMessage
		}
		if proxyEvent.UsageData != nil {
			partial.Usage = *proxyEvent.UsageData
		}
		return &StreamErrorEvent{Reason: proxyEvent.Reason, ErrorResult: partial}
	}

	return nil
}

func emitProxyError(stream *EventStream[AssistantMessageEvent, *AssistantMessage], partial *AssistantMessage, signal <-chan struct{}, errMsg string) {
	partial.StopReason = StopReasonError
	partial.ErrorMessage = &errMsg
	stream.Push(&StreamErrorEvent{Reason: StopReasonError, ErrorResult: partial})
}

func ensureContentSlot(partial *AssistantMessage, index int) {
	for len(partial.Content) <= index {
		partial.Content = append(partial.Content, &TextContent{Text: ""})
	}
}

func getTextContent(partial *AssistantMessage, index int) (*TextContent, bool) {
	if index < len(partial.Content) {
		tc, ok := partial.Content[index].(*TextContent)
		return tc, ok
	}
	return nil, false
}

func getThinkingContent(partial *AssistantMessage, index int) (*ThinkingContent, bool) {
	if index < len(partial.Content) {
		tc, ok := partial.Content[index].(*ThinkingContent)
		return tc, ok
	}
	return nil, false
}
