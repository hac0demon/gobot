package events

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"time"
)

type EventType string

const (
	EventSessionStart EventType = "session.start"
	EventTurnStart    EventType = "turn.start"
	EventToolCall     EventType = "tool.call"
	EventToolResult   EventType = "tool.result"
	EventLLMChunk     EventType = "llm.chunk"
	EventTurnComplete EventType = "turn.complete"
	EventError        EventType = "error"
)

type Event struct {
	Timestamp string    `json:"timestamp"`
	Type      EventType `json:"type"`
	SessionID string    `json:"session_id,omitempty"`
	Data      any       `json:"data"`
}

type Emitter struct {
	Format    string // "text", "json", "stream-json"
	SessionID string
	Writer    io.Writer
}

func (e *Emitter) Emit(evtType EventType, data any) {
	if e.Format != "stream-json" {
		return
	}
	evt := Event{
		Timestamp: time.Now().UTC().Format(time.RFC3339),
		Type:      evtType,
		SessionID: e.SessionID,
		Data:      data,
	}
	bytes, _ := json.Marshal(evt)
	writer := e.Writer
	if writer == nil {
		writer = os.Stdout
	}
	fmt.Fprintln(writer, string(bytes))
}
