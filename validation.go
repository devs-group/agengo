package agengo

import (
	"encoding/json"
	"fmt"
	"strings"
)

// ValidateToolArguments validates tool call arguments against the tool's JSON schema.
// If the schema is nil/empty, arguments pass through without validation.
// Returns the (potentially copied) arguments on success, or an error with details on failure.
func ValidateToolArguments(tool *AgentTool, toolCall *ToolCall) (map[string]any, error) {
	// If no schema, pass through
	if len(tool.Parameters) == 0 {
		return toolCall.Arguments, nil
	}

	// If nil arguments, treat as empty object
	args := toolCall.Arguments
	if args == nil {
		args = map[string]any{}
	}

	// Parse the JSON schema
	var schema map[string]any
	if err := json.Unmarshal(tool.Parameters, &schema); err != nil {
		return args, nil // If schema is unparseable, pass through
	}

	// Validate against schema
	if err := validateObject(args, schema, ""); err != nil {
		return nil, fmt.Errorf("validation failed for tool %q:\n%s\n\nReceived arguments:\n%s",
			toolCall.Name, err.Error(), prettyJSON(toolCall.Arguments))
	}

	return args, nil
}

// validateObject validates an object against a JSON schema.
func validateObject(value any, schema map[string]any, path string) error {
	schemaType, _ := schema["type"].(string)

	// If no type specified, accept anything
	if schemaType == "" {
		return nil
	}

	switch schemaType {
	case "object":
		return validateObjectType(value, schema, path)
	case "string":
		if _, ok := value.(string); !ok {
			return fieldError(path, "expected string")
		}
	case "number", "integer":
		switch value.(type) {
		case float64, int, int64, float32:
			// ok
		default:
			return fieldError(path, fmt.Sprintf("expected %s", schemaType))
		}
	case "boolean":
		if _, ok := value.(bool); !ok {
			return fieldError(path, "expected boolean")
		}
	case "array":
		if _, ok := value.([]any); !ok {
			return fieldError(path, "expected array")
		}
	}

	return nil
}

func validateObjectType(value any, schema map[string]any, path string) error {
	obj, ok := value.(map[string]any)
	if !ok {
		return fieldError(path, "expected object")
	}

	// Check required fields
	if required, ok := schema["required"].([]any); ok {
		for _, r := range required {
			name, _ := r.(string)
			if name == "" {
				continue
			}
			fieldPath := joinPath(path, name)
			if _, exists := obj[name]; !exists {
				return fieldError(fieldPath, "required field missing")
			}
		}
	}

	// Validate property types
	if properties, ok := schema["properties"].(map[string]any); ok {
		for propName, propSchema := range properties {
			propValue, exists := obj[propName]
			if !exists {
				continue // Optional field
			}
			ps, ok := propSchema.(map[string]any)
			if !ok {
				continue
			}
			fieldPath := joinPath(path, propName)
			if err := validateObject(propValue, ps, fieldPath); err != nil {
				return err
			}
		}
	}

	return nil
}

func fieldError(path, message string) error {
	if path == "" {
		path = "root"
	}
	return fmt.Errorf("  - %s: %s", path, message)
}

func joinPath(base, field string) string {
	if base == "" {
		return field
	}
	return base + "." + field
}

func prettyJSON(v any) string {
	if v == nil {
		return "null"
	}
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Sprintf("%v", v)
	}
	return string(b)
}

// ParseStreamingJSON attempts to parse potentially incomplete JSON from streaming.
// Returns a map, or empty map if parsing fails.
func ParseStreamingJSON(partial string) map[string]any {
	partial = strings.TrimSpace(partial)
	if partial == "" {
		return map[string]any{}
	}

	// Try standard parsing first
	var result map[string]any
	if err := json.Unmarshal([]byte(partial), &result); err == nil {
		return result
	}

	// Try to fix common incomplete JSON patterns
	fixed := tryFixIncompleteJSON(partial)
	if fixed != "" {
		var result map[string]any
		if err := json.Unmarshal([]byte(fixed), &result); err == nil {
			return result
		}
	}

	return map[string]any{}
}

// tryFixIncompleteJSON attempts to close unclosed brackets/braces in partial JSON.
func tryFixIncompleteJSON(s string) string {
	// Simple heuristic: count open/close braces and brackets
	var stack []byte
	inString := false
	escaped := false

	for i := 0; i < len(s); i++ {
		c := s[i]
		if escaped {
			escaped = false
			continue
		}
		if c == '\\' && inString {
			escaped = true
			continue
		}
		if c == '"' {
			inString = !inString
			continue
		}
		if inString {
			continue
		}
		switch c {
		case '{':
			stack = append(stack, '}')
		case '[':
			stack = append(stack, ']')
		case '}', ']':
			if len(stack) > 0 {
				stack = stack[:len(stack)-1]
			}
		}
	}

	// If we were in a string, close it
	if inString {
		s += `"`
	}

	// Close remaining brackets/braces
	for i := len(stack) - 1; i >= 0; i-- {
		s += string(stack[i])
	}

	return s
}
