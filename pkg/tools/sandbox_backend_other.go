//go:build !darwin && !linux

package tools

import (
	"fmt"
	"runtime"
)

func newPlatformShellSandboxBackend(_ ShellSandboxConfig, _ string) (shellSandboxBackend, error) {
	return nil, fmt.Errorf("shell sandbox is unsupported on %s", runtime.GOOS)
}
