//go:build !darwin && !dragonfly && !freebsd && !linux && !netbsd && !openbsd

package agent

import "os/exec"

func configureHookProcessGroup(*exec.Cmd) {}

func terminateHookProcessGroup(cmd *exec.Cmd) error {
	if cmd.Process == nil {
		return nil
	}
	return cmd.Process.Kill()
}
