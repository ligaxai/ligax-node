//go:build windows

package engine

import (
	"errors"
	"os/exec"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

// On Windows a pack and everything it starts run in their own Job Object with kill-on-close, so a
// stop, a crash of the pack, or the program itself ending (its handles close) ends them all and no
// child escapes. The pack starts suspended and is put in the job before its first instruction:
// otherwise a child started in that moment would be outside it.
var jobs sync.Map // *exec.Cmd -> *job

// job guards its handle: a stop's kill and the wait's release can race, and a closed handle's value
// can be reused at once by another pack's new job, which a late TerminateJobObject would then end.
type job struct {
	mu     sync.Mutex
	h      windows.Handle
	closed bool
}

func ownGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: windows.CREATE_SUSPENDED}
}

// started puts the suspended pack in a new job and lets it run. On any error the pack is killed. memLimit,
// when not 0, caps the memory the whole job may commit.
func started(cmd *exec.Cmd, memLimit uint64) error {
	h, err := newJob(memLimit)
	if err == nil {
		err = assign(h, uint32(cmd.Process.Pid))
		if err != nil {
			windows.CloseHandle(h)
		}
	}
	if err == nil {
		jobs.Store(cmd, &job{h: h})
		err = resume(uint32(cmd.Process.Pid))
	}
	if err != nil {
		killGroup(cmd)
		return errors.New("could not start the pack in its own job: " + err.Error())
	}
	return nil
}

func newJob(memLimit uint64) (windows.Handle, error) {
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return 0, err
	}
	info := windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION{}
	info.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if memLimit > 0 {
		// The whole job's committed memory, not one process's: a trainer's data loaders count too.
		info.BasicLimitInformation.LimitFlags |= windows.JOB_OBJECT_LIMIT_JOB_MEMORY
		info.JobMemoryLimit = uintptr(memLimit)
	}
	if _, err := windows.SetInformationJobObject(job, windows.JobObjectExtendedLimitInformation,
		uintptr(unsafe.Pointer(&info)), uint32(unsafe.Sizeof(info))); err != nil {
		windows.CloseHandle(job)
		return 0, err
	}
	return job, nil
}

func assign(job windows.Handle, pid uint32) error {
	p, err := windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE, false, pid)
	if err != nil {
		return err
	}
	defer windows.CloseHandle(p)
	return windows.AssignProcessToJobObject(job, p)
}

// resume wakes the pack's threads (a suspended start has one). os/exec keeps no thread handle, so
// they are found through a snapshot.
func resume(pid uint32) error {
	snap, err := windows.CreateToolhelp32Snapshot(windows.TH32CS_SNAPTHREAD, 0)
	if err != nil {
		return err
	}
	defer windows.CloseHandle(snap)
	var te windows.ThreadEntry32
	te.Size = uint32(unsafe.Sizeof(te))
	woke := 0
	for err = windows.Thread32First(snap, &te); err == nil; err = windows.Thread32Next(snap, &te) {
		if te.OwnerProcessID != pid {
			continue
		}
		t, err := windows.OpenThread(windows.THREAD_SUSPEND_RESUME, false, te.ThreadID)
		if err != nil {
			return err
		}
		_, err = windows.ResumeThread(t)
		windows.CloseHandle(t)
		if err != nil {
			return err
		}
		woke++
	}
	if woke == 0 {
		return errors.New("no thread to resume")
	}
	return nil
}

// killGroup ends the pack and everything in its job.
func killGroup(cmd *exec.Cmd) {
	if v, ok := jobs.Load(cmd); ok {
		j := v.(*job)
		j.mu.Lock()
		if !j.closed {
			_ = windows.TerminateJobObject(j.h, 1)
		}
		j.mu.Unlock()
	}
	if cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
}

// release closes the job once the pack has been waited for; kill-on-close ends anything it left.
func release(cmd *exec.Cmd) {
	if v, ok := jobs.LoadAndDelete(cmd); ok {
		j := v.(*job)
		j.mu.Lock()
		if !j.closed {
			windows.CloseHandle(j.h)
			j.closed = true
		}
		j.mu.Unlock()
	}
}
