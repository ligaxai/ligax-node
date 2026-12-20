package runs

import (
	"net"
	"os"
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
