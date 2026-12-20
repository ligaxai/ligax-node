package engine

import "golang.org/x/sys/unix"

// descendants lists every process descended from root, from the kernel's process table. A pack's child that
// left its process group (setsid) is not reached by a group kill; it is by this, while root lives.
func descendants(root int) []int {
	procs, err := unix.SysctlKinfoProcSlice("kern.proc.all")
	if err != nil {
		return nil
	}
	children := map[int][]int{}
	for _, p := range procs {
		children[int(p.Eproc.Ppid)] = append(children[int(p.Eproc.Ppid)], int(p.Proc.P_pid))
	}
	var out []int
	seen := map[int]bool{root: true}
	for queue := children[root]; len(queue) > 0; {
		pid := queue[0]
		queue = queue[1:]
		if seen[pid] || pid <= 1 {
			continue
		}
		seen[pid] = true
		out = append(out, pid)
		queue = append(queue, children[pid]...)
	}
	return out
}
