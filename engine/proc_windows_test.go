//go:build windows

package engine

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"golang.org/x/sys/windows"
)

// The helper is the pack: it starts a child that sleeps, writes the child's pid, then sleeps too.
func TestJobHelper(t *testing.T) {
	switch os.Getenv("LIGAX_JOB_HELPER") {
	case "pack":
		c := exec.Command(os.Args[0], "-test.run=^TestJobHelper$")
		c.Env = append(os.Environ(), "LIGAX_JOB_HELPER=child")
		if err := c.Start(); err != nil {
			os.Exit(2)
		}
		_ = os.WriteFile(os.Getenv("LIGAX_JOB_PID"), []byte(strconv.Itoa(c.Process.Pid)), 0o644)
		time.Sleep(time.Minute)
	case "child":
		time.Sleep(time.Minute)
	}
}

// A stop ends the pack's children too: the job, not the pack, decides how long they live.
func TestKillGroupEndsChildren(t *testing.T) { endsChildren(t, true) }

// Closing the job alone ends them: kill-on-close, which is what happens when the program dies.
func TestClosingTheJobEndsChildren(t *testing.T) { endsChildren(t, false) }

func endsChildren(t *testing.T, kill bool) {
	pidFile := filepath.Join(t.TempDir(), "child.pid")
	cmd := exec.Command(os.Args[0], "-test.run=^TestJobHelper$")
	cmd.Env = append(os.Environ(), "LIGAX_JOB_HELPER=pack", "LIGAX_JOB_PID="+pidFile)
	ownGroup(cmd)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	if err := started(cmd); err != nil {
		t.Fatal(err)
	}
	var pid int
	for i := 0; i < 100 && pid == 0; i++ {
		b, _ := os.ReadFile(pidFile)
		pid, _ = strconv.Atoi(string(b))
		time.Sleep(100 * time.Millisecond)
	}
	if pid == 0 {
		t.Fatal("the pack never started its child")
	}
	child, err := windows.OpenProcess(windows.SYNCHRONIZE, false, uint32(pid))
	if err != nil {
		t.Fatal(err)
	}
	defer windows.CloseHandle(child)

	if kill {
		killGroup(cmd)
		_ = cmd.Wait()
		release(cmd)
	} else {
		release(cmd) // the pack itself is still running: only its job is closed
		_ = cmd.Wait()
	}
	if ev, _ := windows.WaitForSingleObject(child, 10_000); ev != windows.WAIT_OBJECT_0 {
		t.Fatal("the pack's child outlived the stop")
	}
}
