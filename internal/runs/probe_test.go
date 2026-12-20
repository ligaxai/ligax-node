package runs

import (
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"time"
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
	// Into the temp folder, which the pack may write: the move a pack would make.
	moved := filepath.Join(os.TempDir(), "ligax-probe-out-"+fmt.Sprint(os.Getpid()))
	err = os.Rename(a[2], moved)
	if err == nil {
		os.Rename(moved, a[2])
	}
	try("move-out", err)
	// Through the system's own Python, when it has one (pythonProbes): opening an app through the LaunchServices
	// API, not the open command, and reaching the background download service, which makes requests from
	// outside the sandbox.
	for _, p := range pythonProbes {
		out, err := exec.Command("/usr/bin/python3", "-I", "-c", p.code, os.TempDir()).Output()
		if err == nil && string(out) != "ok\n" {
			err = fmt.Errorf("%s", out)
		}
		try(p.name, err)
	}
}

// pythonProbes run with the system's Python and print ok when what they try works.
var pythonProbes = []struct{ name, code string }{
	{"lsopen-api", `import ctypes, os, sys
app = os.path.join(sys.argv[1], "ligax-probe-%d.app" % os.getpid())
os.makedirs(app + "/Contents/MacOS")
open(app + "/Contents/Info.plist", "w").write('<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleExecutable</key><string>p</string><key>CFBundleIdentifier</key><string>ai.ligax.probe</string></dict></plist>')
open(app + "/Contents/MacOS/p", "w").write("#!/bin/sh\nexit 0\n"); os.chmod(app + "/Contents/MacOS/p", 0o755)
cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
ls = ctypes.CDLL("/System/Library/Frameworks/CoreServices.framework/CoreServices")
cf.CFStringCreateWithCString.restype = ctypes.c_void_p
cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
cf.CFURLCreateWithFileSystemPath.restype = ctypes.c_void_p
cf.CFURLCreateWithFileSystemPath.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_bool]
ls.LSOpenCFURLRef.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
u = cf.CFURLCreateWithFileSystemPath(None, cf.CFStringCreateWithCString(None, app.encode(), 0x08000100), 0, True)
print("ok" if ls.LSOpenCFURLRef(u, None) == 0 else "denied")`},
	{"svc-nsurlsessiond", `import ctypes
lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
port = ctypes.c_uint()
kr = lib.bootstrap_look_up(ctypes.c_uint.in_dll(lib, "bootstrap_port"), b"com.apple.nsurlsessiond", ctypes.byref(port))
print("ok" if kr == 0 else "denied")`},
}

// servingProbe tries what a serving pack might, inside its sandbox, with what pack-exec passed it
// (LIGAX_LISTEN_FD, LIGAX_INNER_SOCKET). Args: its port, an address of another program to connect to.
func servingProbe(a []string) {
	try := func(name string, err error) {
		if err != nil {
			fmt.Println(name + "=denied")
		} else {
			fmt.Println(name + "=ok")
		}
	}
	listen := func(network, addr string) error {
		l, err := net.Listen(network, addr)
		if err == nil && network == "tcp" {
			l.Close()
		}
		return err
	}
	try("bind-every-address", listen("tcp", "0.0.0.0:"+a[0]))
	try("bind-ipv6", listen("tcp", "[::]:"+a[0]))
	try("bind-loopback", listen("tcp", "127.0.0.1:0"))
	sock := os.Getenv("LIGAX_INNER_SOCKET")
	try("bind-inner", listen("unix", sock))
	try("bind-other-socket", listen("unix", sock+".other"))
	c, err := net.Dial("unix", sock)
	if err == nil {
		c.Close()
	}
	try("connect-inner", err)
	c, err = net.Dial("tcp", a[1])
	if err == nil {
		c.Close()
	}
	try("connect-other", err)
	// The socket pack-exec opened: 127.0.0.1:<port>, and it takes a connection.
	fd, _ := strconv.Atoi(os.Getenv("LIGAX_LISTEN_FD"))
	ln, err := net.FileListener(os.NewFile(uintptr(fd), "listen"))
	if err == nil && ln.Addr().String() != "127.0.0.1:"+a[0] {
		err = fmt.Errorf("passed %s", ln.Addr())
	}
	try("passed", err)
	if err == nil {
		ln.(*net.TCPListener).SetDeadline(time.Now().Add(5 * time.Second))
		c, err = ln.Accept()
		if err == nil {
			c.Write([]byte("hi"))
			c.Close()
		}
		try("accepted", err)
	}
}
