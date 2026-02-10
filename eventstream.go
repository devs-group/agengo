package agengo

import "sync"

// EventStream is a generic event stream that supports pushing events,
// async iteration via channels, and a final result.
// It mirrors the TypeScript EventStream class.
type EventStream[T any, R any] struct {
	ch     chan T
	done   chan struct{}
	result R
	err    error

	mu         sync.Mutex
	closed     bool
	resultSet  bool
	resultCh   chan struct{}

	isComplete    func(T) bool
	extractResult func(T) R
}

// NewEventStream creates a new EventStream.
// isComplete checks if an event signals completion.
// extractResult extracts the final result from a completion event.
func NewEventStream[T any, R any](
	isComplete func(T) bool,
	extractResult func(T) R,
) *EventStream[T, R] {
	return &EventStream[T, R]{
		ch:            make(chan T, 64),
		done:          make(chan struct{}),
		resultCh:      make(chan struct{}),
		isComplete:    isComplete,
		extractResult: extractResult,
	}
}

// Push sends an event into the stream.
// If the event signals completion, the result is extracted.
func (s *EventStream[T, R]) Push(event T) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}

	if s.isComplete(event) && !s.resultSet {
		s.result = s.extractResult(event)
		s.resultSet = true
		close(s.resultCh)
	}
	s.mu.Unlock()

	s.ch <- event
}

// End closes the stream. If result is provided, it sets the final result.
func (s *EventStream[T, R]) End(result ...R) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true

	if len(result) > 0 && !s.resultSet {
		s.result = result[0]
		s.resultSet = true
		close(s.resultCh)
	} else if !s.resultSet {
		close(s.resultCh)
	}
	s.mu.Unlock()

	close(s.ch)
}

// Events returns a read-only channel for consuming events.
func (s *EventStream[T, R]) Events() <-chan T {
	return s.ch
}

// Result blocks until the stream completes and returns the final result.
func (s *EventStream[T, R]) Result() R {
	<-s.resultCh
	return s.result
}

// ResultChan returns a channel that is closed when the result is available.
func (s *EventStream[T, R]) ResultChan() <-chan struct{} {
	return s.resultCh
}
