package runs

import (
	"strings"
	"testing"
)

// The serving rule: on each named port a listener, only on 127.0.0.1, held by the pack or what it started.
func TestAServingPackListensOnTheLoopbackOnly(t *testing.T) {
	// 100 is the pack, 101 its llama-server, 200 another program, 1 the first process.
	parents := map[int]int{100: 50, 101: 100, 102: 101, 200: 1, 50: 1}
	parent := func(p int) (int, bool) { q, ok := parents[p]; return q, ok }
	ports := Ports{Front: 9412, Inner: 9413}
	for name, c := range map[string]struct {
		ls   []listener
		fail string
	}{
		"both on loopback":       {[]listener{{"127.0.0.1", 9412, 100}, {"127.0.0.1", 9413, 101}}, ""},
		"a grandchild":           {[]listener{{"127.0.0.1", 9412, 100}, {"127.0.0.1", 9413, 102}}, ""},
		"another port ignored":   {[]listener{{"127.0.0.1", 9412, 100}, {"127.0.0.1", 9413, 101}, {"*", 8080, 200}}, ""},
		"every address":          {[]listener{{"127.0.0.1", 9412, 100}, {"*", 9413, 101}}, "not only on 127.0.0.1"},
		"every IPv4 address":     {[]listener{{"0.0.0.0", 9412, 100}, {"127.0.0.1", 9413, 101}}, "not only on 127.0.0.1"},
		"IPv6 loopback too":      {[]listener{{"127.0.0.1", 9412, 100}, {"::1", 9412, 100}, {"127.0.0.1", 9413, 101}}, "not only"},
		"another program":        {[]listener{{"127.0.0.1", 9412, 200}, {"127.0.0.1", 9413, 101}}, "not the pack's"},
		"an orphan":              {[]listener{{"127.0.0.1", 9412, 100}, {"127.0.0.1", 9413, 300}}, "not the pack's"},
		"nothing on the front":   {[]listener{{"127.0.0.1", 9413, 101}}, "nothing listens on port 9412"},
		"nothing on either port": {nil, "nothing listens"},
	} {
		err := judge(100, ports, c.ls, parent)
		if c.fail == "" && err != nil || c.fail != "" && (err == nil || !strings.Contains(err.Error(), c.fail)) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// A loop in the parents ends.
	if descends(5, 100, func(p int) (int, bool) { return p + 1 - 1, true }) {
		t.Error("a process that is its own parent is not the pack's")
	}
}

func TestServingPortsAreChecked(t *testing.T) {
	for _, p := range []Ports{{Front: 80}, {Inner: 70000}, {Front: 9412, Inner: 9412}} {
		if p.check() == nil {
			t.Errorf("%+v passed", p)
		}
	}
	if _, err := (&Native{}).ServeCommand("x", "ligax-run-1", nil, Ports{}); err == nil {
		t.Error("a serving command with no port")
	}
}
