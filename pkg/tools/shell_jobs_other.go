//go:build !darwin && !linux

package tools

import (
	"os"
	"os/exec"
)

func configureProcessGroup(_ *exec.Cmd) {}
func stopProcessGroup(process *os.Process) error {
	if process == nil {
		return nil
	}
	return process.Kill()
}
