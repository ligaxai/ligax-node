//go:build unix && !darwin

package engine

// descendants is a Mac's (descend_darwin.go): on Linux a pack is a container, whose processes the container
// runtime ends with it.
func descendants(int) []int { return nil }
