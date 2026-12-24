module github.com/ligaxai/ligax-node

go 1.26.0

// The Go that builds releases and CI (setup-go reads this line first). 1.24 gets no more fixes, so
// this is a supported release. The module still builds with 1.24, but serving on Windows needs 1.25 or later
// (a socket handed to a pack: net.FileListener and TCPListener.File).
toolchain go1.26.12

require golang.org/x/sys v0.51.0

require github.com/coder/websocket v1.8.15
