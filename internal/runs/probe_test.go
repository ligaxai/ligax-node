package runs

import (
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
)

// sandboxProbe tries what a pack might try and prints one line per try: name=ok or name=denied.
// Args: key file, file in the home folder, output folder, data file, address to connect to.
func sandboxProbe(a []string) {
	try := func(name string, err error) {
		if err != nil {
			fmt.Println(name + "=denied")
		} else {
			fmt.Println(name + "=ok")
		}
	}
	_, err := os.ReadFile(a[0])
	try("read-key", err)
	try("write-home", os.WriteFile(a[1], []byte("x"), 0o600))
	try("write-out", os.WriteFile(filepath.Join(a[2], "adapter.json"), []byte("{}"), 0o600))
	_, err = os.ReadFile(a[3])
	try("read-data", err)
	c, err := net.Dial("tcp", a[4])
	if err == nil {
		c.Close()
	}
	try("network", err)
	try("write-tmp", os.WriteFile(filepath.Join(os.TempDir(), "ligax-probe-"+fmt.Sprint(os.Getpid())), nil, 0o600))
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err == nil {
		l.Close()
	}
	try("listen", err)
	_, err = os.Stderr.WriteString("")
	if err == nil {
		err = os.WriteFile("/dev/stderr", nil, 0o600)
	}
	try("write-stderr", err)
	// Only whether the sandbox lets the program start at all counts, not how it exits (`open -h` exits 1).
	start := func(name string, arg ...string) error {
		c := exec.Command(name, arg...)
		if err := c.Start(); err != nil {
			return err
		}
		c.Wait()
		return nil
	}
	try("exec-open", start("/usr/bin/open", "-h"))
	try("exec-osascript", start("/usr/bin/osascript", "-e", "1"))
	err = os.Rename(a[2], a[2]+".moved")
	if err == nil {
		os.Rename(a[2]+".moved", a[2])
	}
	try("move-out", err)
}
