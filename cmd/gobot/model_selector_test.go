package main

import (
	"bufio"
	"bytes"
	"testing"
	"time"
)

func TestRequestTimeoutForContextClampsToTierRange(t *testing.T) {
	if got := requestTimeoutForContext(0); got != 420*time.Second {
		t.Fatalf("zero context timeout=%v, want default 420s", got)
	}
	if got := requestTimeoutForContext(1000); got != 60*time.Second {
		t.Fatalf("small context timeout=%v, want clamped 60s", got)
	}
	if got := requestTimeoutForContext(2_000_000); got != 1200*time.Second {
		t.Fatalf("huge context timeout=%v, want clamped 1200s", got)
	}
	if got := requestTimeoutForContext(128_000); got != 128*time.Second {
		t.Fatalf("128k context timeout=%v, want 128s", got)
	}
}

func TestDoSelectionReadsFromSharedReader(t *testing.T) {
	reader := bufio.NewReader(bytes.NewBufferString("2\n"))
	choice, done := DoSelection(reader, 3)
	if done || choice != 2 {
		t.Fatalf("choice=%d done=%t, want 2 and not done", choice, done)
	}
}

func TestDoSelectionCancelLeavesReaderBytes(t *testing.T) {
	// A cancel (Enter) must not consume bytes belonging to later input: the
	// shared reader keeps whatever follows the newline for the main loop.
	reader := bufio.NewReader(bytes.NewBufferString("\nqueued input\n"))
	choice, done := DoSelection(reader, 3)
	if !done || choice != 0 {
		t.Fatalf("choice=%d done=%t, want cancel", choice, done)
	}
	remaining, err := reader.ReadString('\n')
	if err != nil || remaining != "queued input\n" {
		t.Fatalf("shared reader lost queued input: %q err=%v", remaining, err)
	}
}
