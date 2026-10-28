package main

import (
	"fmt"
	"io"
	"strings"
)

// fusionCommand routes the explicit interactive Fusion mode controls. The
// callbacks own provider setup and session state so parsing stays testable.
type fusionCommand struct {
	enabled func() bool
	on      func() error
	off     func() error
	status  func(io.Writer) error
}

func (c *fusionCommand) handle(args []string, out io.Writer) error {
	if len(args) != 2 {
		return fmt.Errorf("usage: /fusion on|off|status")
	}
	if out == nil {
		out = io.Discard
	}
	switch strings.ToLower(args[1]) {
	case "status":
		if c == nil || c.status == nil {
			return fmt.Errorf("Fusion status is unavailable")
		}
		return c.status(out)
	case "on":
		if c == nil || c.on == nil || c.enabled == nil {
			return fmt.Errorf("Fusion mode is unavailable")
		}
		if c.enabled() {
			_, err := fmt.Fprintln(out, "Fusion mode is already on.")
			return err
		}
		if err := c.on(); err != nil {
			return err
		}
		_, err := fmt.Fprintln(out, "Fusion mode enabled for the next turn.")
		return err
	case "off":
		if c == nil || c.off == nil || c.enabled == nil {
			return fmt.Errorf("Fusion mode is unavailable")
		}
		if !c.enabled() {
			_, err := fmt.Fprintln(out, "Fusion mode is already off.")
			return err
		}
		if err := c.off(); err != nil {
			return err
		}
		_, err := fmt.Fprintln(out, "Fusion mode disabled for the next turn.")
		return err
	default:
		return fmt.Errorf("usage: /fusion on|off|status")
	}
}
