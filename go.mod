module github.com/ligaxai/ligax-node

go 1.24.0

// setup-go reads this line first: without it "go 1.24.0" would mean exactly 1.24.0, missing every
// 1.24 security fix. Raise it with each 1.24 patch release.
toolchain go1.24.13

require golang.org/x/sys v0.41.0
