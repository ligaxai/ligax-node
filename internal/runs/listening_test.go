package runs

import (
	"strings"
	"testing"
)

// The serving rule: on each named port a listener, only on 127.0.0.1, held by the pack or what it started.
func TestAServingPackListensOnTheLoopbackOnly(t *testing.T) {
	// 100 is the pack, 101 its llama-server, 102 a child of that, 200 another program, 1 the first process,
	// 40 this program (which opened the port on Windows).
	parents := map[int]int{100: 50, 101: 100, 102: 101, 200: 1, 50: 1}
	parent := func(p int) (int, bool) { q, ok := parents[p]; return q, ok }
	for name, c := range map[string]struct {
		ls   []listener
		fail string
	}{
		"the pack":             {[]listener{{"127.0.0.1", 9412, 100}}, ""},
		"a grandchild":         {[]listener{{"127.0.0.1", 9412, 102}}, ""},
		"another port ignored": {[]listener{{"127.0.0.1", 9412, 100}, {"*", 8080, 200}}, ""},
		"every address":        {[]listener{{"127.0.0.1", 9412, 100}, {"*", 9412, 101}}, "not only on 127.0.0.1"},
		"every IPv4 address":   {[]listener{{"0.0.0.0", 9412, 100}}, "not only on 127.0.0.1"},
		"IPv6 loopback too":    {[]listener{{"127.0.0.1", 9412, 100}, {"::1", 9412, 100}}, "not only"},
		"another program":      {[]listener{{"127.0.0.1", 9412, 200}}, "not the pack's"},
		"this program":         {[]listener{{"127.0.0.1", 9412, 40}}, ""},
		"this program, widely": {[]listener{{"*", 9412, 40}}, "not only on 127.0.0.1"},
		"an orphan":            {[]listener{{"127.0.0.1", 9412, 300}}, "not the pack's"},
		"nothing":              {[]listener{{"127.0.0.1", 9413, 100}}, "nothing listens on port 9412"},
	} {
		err := judge(100, 40, 9412, c.ls, parent)
		if c.fail == "" && err != nil || c.fail != "" && (err == nil || !strings.Contains(err.Error(), c.fail)) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// A loop in the parents ends.
	if descends(5, 100, func(p int) (int, bool) { return p, true }) {
		t.Error("a process that is its own parent is not the pack's")
	}
}

func TestServingIsChecked(t *testing.T) {
	if (Serving{Port: 80}).check() == nil || CheckListening(1, 70000) == nil {
		t.Error("a port that is not a user port passed")
	}
	if _, err := (&Native{}).ServeCommand("x", "ligax-run-1", nil, Serving{}); err == nil {
		t.Error("a serving command with no port and no inner server")
	}
}
