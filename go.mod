module github.com/ligaxai/ligax-node

go 1.24.0

// The Go that builds releases and CI (setup-go reads this line first). 1.24 gets no more fixes, so
// this is a supported release; the module still builds with 1.24.
toolchain go1.26.12

require golang.org/x/sys v0.41.0
