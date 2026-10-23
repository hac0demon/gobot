//go:build darwin || linux

package tools

import (
	"errors"
	"os"
	"os/exec"
	"syscall"
)

func configureProcessGroup(cmd *exec.Cmd) { cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} }

func stopProcessGroup(process *os.Process) error {
	if process == nil {
		return nil
	}
	pgid := process.Pid
	// A single SIGKILL avoids a delayed signal racing process-group ID reuse.
	err := syscall.Kill(-pgid, syscall.SIGKILL)
	if err != nil && !errors.Is(err, syscall.ESRCH) {
		return err
	}
	return nil
}
