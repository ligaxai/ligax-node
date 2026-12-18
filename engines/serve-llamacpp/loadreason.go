package main

import (
	"path/filepath"
	"regexp"
	"strings"
)

var (
	// llama.cpp's log prefix: elapsed time and a level letter, as in "0.00.083.217 E ".
	logPrefix = regexp.MustCompile(`^[0-9.]+ [DIWE] +`)
	// What llama.cpp says when a model does not fit, on Metal, CUDA, Vulkan or the CPU.
	noMemory = regexp.MustCompile(`(?i)out of memory|failed to allocate|unable to allocate|ErrorOutOfDeviceMemory`)
	// llama.cpp's warning level: "failed to allocate ... pinned memory" there is a fallback, not a failure.
	warnLine = regexp.MustCompile(`^[0-9.]+ [DIW] `)
	// An absolute path at the start of a word, Windows or Unix: a backend's DLL or a cache folder sits
	// in the user's folders too. Folders may hold spaces (C:\Users\Jane Doe\...); the last part may not.
	absPath = regexp.MustCompile(`(^|[\s'"(=])((?:[A-Za-z]:\\|\\\\)(?:[^\\'"\n]*\\)*[^\\\s'"]*|/(?:[^/'"\n]*/)*[^/\s'"]*)`)
)

// loadReason turns what llama-server printed before it died into an SPEC error code and one line
// of why. Out of memory gets its own code, so Wedge offers a smaller base rather than retrying. The
// line is the **first** error (llama.cpp's last lines are a generic "exiting"), and every file path
// is cut to its name: the folders hold the person's user name, which has no reason to leave the box.
func loadReason(out string, paths []string) (code, message string) {
	code = "failed"
	var first, last string
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if noMemory.MatchString(line) && !warnLine.MatchString(line) {
			code = "out_of_memory"
		}
		bare := logPrefix.ReplaceAllString(line, "")
		last = bare
		if first == "" && (strings.Contains(line, " E ") || strings.Contains(strings.ToLower(bare), "error")) {
			first = bare
		}
	}
	message = first
	if message == "" {
		message = last
	}
	for _, p := range paths {
		if p != "" {
			message = strings.ReplaceAll(message, p, filepath.Base(p))
		}
	}
	message = absPath.ReplaceAllStringFunc(message, func(m string) string {
		sub := absPath.FindStringSubmatch(m)
		return sub[1] + filepath.Base(strings.ReplaceAll(sub[2], `\`, "/"))
	})
	if len(message) > 200 {
		message = message[:200]
	}
	if message == "" {
		message = "no output"
	}
	return code, "llama-server ended while loading: " + message
}
