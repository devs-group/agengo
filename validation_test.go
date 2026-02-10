package agengo

import (
	"encoding/json"
	"testing"
)

func TestValidateToolArguments_ValidArgs(t *testing.T) {
	schema := json.RawMessage(`{
		"type": "object",
		"properties": {
			"query": {"type": "string"},
			"limit": {"type": "number"}
		},
		"required": ["query"]
	}`)

	tool := AgentTool{
		Name:       "search",
		Parameters: schema,
	}

	tc := ToolCall{
		ID:        "tc1",
		Name:      "search",
		Arguments: map[string]any{"query": "test", "limit": 10.0},
	}

	args, err := ValidateToolArguments(&tool, &tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if args["query"] != "test" {
		t.Errorf("expected query 'test', got %v", args["query"])
	}
}

func TestValidateToolArguments_MissingRequired(t *testing.T) {
	schema := json.RawMessage(`{
		"type": "object",
		"properties": {
			"query": {"type": "string"}
		},
		"required": ["query"]
	}`)

	tool := AgentTool{
		Name:       "search",
		Parameters: schema,
	}

	tc := ToolCall{
		ID:        "tc1",
		Name:      "search",
		Arguments: map[string]any{},
	}

	_, err := ValidateToolArguments(&tool, &tc)
	if err == nil {
		t.Fatal("expected validation error for missing required field")
	}
}

func TestValidateToolArguments_WrongType(t *testing.T) {
	schema := json.RawMessage(`{
		"type": "object",
		"properties": {
			"count": {"type": "number"}
		}
	}`)

	tool := AgentTool{
		Name:       "counter",
		Parameters: schema,
	}

	tc := ToolCall{
		ID:        "tc1",
		Name:      "counter",
		Arguments: map[string]any{"count": "not-a-number"},
	}

	_, err := ValidateToolArguments(&tool, &tc)
	if err == nil {
		t.Fatal("expected validation error for wrong type")
	}
}

func TestValidateToolArguments_EmptySchema(t *testing.T) {
	schema := json.RawMessage(`{}`)

	tool := AgentTool{
		Name:       "noop",
		Parameters: schema,
	}

	tc := ToolCall{
		ID:        "tc1",
		Name:      "noop",
		Arguments: map[string]any{"anything": "goes"},
	}

	args, err := ValidateToolArguments(&tool, &tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if args["anything"] != "goes" {
		t.Error("expected args to pass through")
	}
}

func TestValidateToolArguments_NilArgs(t *testing.T) {
	schema := json.RawMessage(`{"type": "object"}`)

	tool := AgentTool{
		Name:       "noop",
		Parameters: schema,
	}

	tc := ToolCall{
		ID:        "tc1",
		Name:      "noop",
		Arguments: nil,
	}

	args, err := ValidateToolArguments(&tool, &tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if args == nil {
		// nil is ok, it means no arguments were passed
	}
}

func TestValidateToolArguments_NilSchema(t *testing.T) {
	// When no schema is set, arguments pass through without validation
	tool := AgentTool{
		Name:       "noop",
		Parameters: nil,
	}

	tc := ToolCall{
		ID:        "tc1",
		Name:      "noop",
		Arguments: map[string]any{"x": 1},
	}

	args, err := ValidateToolArguments(&tool, &tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if args["x"] != 1 {
		t.Error("expected args to pass through")
	}
}

func TestValidateToolArguments_NestedObject(t *testing.T) {
	schema := json.RawMessage(`{
		"type": "object",
		"properties": {
			"filter": {
				"type": "object",
				"properties": {
					"name": {"type": "string"}
				},
				"required": ["name"]
			}
		},
		"required": ["filter"]
	}`)

	tool := AgentTool{
		Name:       "lookup",
		Parameters: schema,
	}

	tc := ToolCall{
		ID:        "tc1",
		Name:      "lookup",
		Arguments: map[string]any{"filter": map[string]any{"name": "test"}},
	}

	args, err := ValidateToolArguments(&tool, &tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	filter := args["filter"].(map[string]any)
	if filter["name"] != "test" {
		t.Error("expected nested field")
	}
}

func TestParseStreamingJSON_Complete(t *testing.T) {
	result := ParseStreamingJSON(`{"key": "value", "num": 42}`)
	if result["key"] != "value" {
		t.Errorf("expected key 'value', got %v", result["key"])
	}
	if result["num"] != 42.0 { // JSON numbers are float64
		t.Errorf("expected num 42, got %v", result["num"])
	}
}

func TestParseStreamingJSON_Empty(t *testing.T) {
	result := ParseStreamingJSON("")
	if len(result) != 0 {
		t.Errorf("expected empty map, got %v", result)
	}
}

func TestParseStreamingJSON_Invalid(t *testing.T) {
	result := ParseStreamingJSON("not json at all")
	if len(result) != 0 {
		t.Errorf("expected empty map for invalid JSON, got %v", result)
	}
}

func TestParseStreamingJSON_Partial(t *testing.T) {
	// Partial JSON that's incomplete but parseable
	result := ParseStreamingJSON(`{"key": "val`)
	// Should at least not panic; result may be empty or partial
	_ = result
}

func TestParseStreamingJSON_PartialWithCompleteKey(t *testing.T) {
	result := ParseStreamingJSON(`{"key": "value"`)
	// Some partial parsers can extract complete key-value pairs
	// At minimum, should not panic
	_ = result
}
