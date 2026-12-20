package runs

import (
	"errors"
	"net"
	"os"
	"path/filepath"
	"strconv"
)

// OpenServePort opens 127.0.0.1:port for a serving pack on Windows, to hand down as engine.Pack.Listener: the
// pack then binds no port of its own, so nothing it starts can hold a connection taken on another address
// (engine/SPEC.md). The listener itself is closed; the file is a copy that keeps the socket open.
func OpenServePort(port int) (*os.File, error) {
	if err := (Serving{Port: port}).check(); err != nil {
		return nil, err
	}
	ln, err := net.Listen("tcp", "127.0.0.1:"+strconv.Itoa(port))
	if err != nil {
		return nil, err
	}
	defer ln.Close()
	return ln.(*net.TCPListener).File()
}

// InnerSocket is where a Windows serving pack's inner server (serve-llamacpp's llama-server) listens: a Unix
// socket in the packs folder, which only the service's account and administrators may open, named for the
// run. The serve path sets it as LIGAX_INNER_SOCKET next to OpenServePort's Listener; without it the inner
// server binds a 127.0.0.1 port of its own. A socket left by an earlier start is removed.
func (n *Native) InnerSocket(name string) (string, error) {
	if !runName.MatchString(name) {
		return "", errors.New("not a run name: " + name)
	}
	p := filepath.Join(n.Dir, name+".sock")
	if len(p) > 100 { // a Unix socket's path holds about 108 bytes
		return "", errors.New("the packs folder's path is too long for a socket")
	}
	_ = os.Remove(p)
	return p, nil
}
