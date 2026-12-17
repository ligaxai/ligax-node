package policy

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPolicyOnlyRestricts(t *testing.T) {
	lim, err := Parse([]byte("# set by IT\nno_training: true\nno_chat: false   # chat is fine\nmemory_cap_gb: \"8\"\n"))
	if err != nil {
		t.Fatal(err)
	}
	if !lim.NoTraining || lim.NoChat || lim.MemoryCap != 8<<30 {
		t.Fatalf("limits = %+v", lim)
	}
	for _, empty := range []string{"", "# nothing\n\n", "no_training: false\nno_chat: false\n"} {
		if lim, err := Parse([]byte(empty)); err != nil || lim != nil {
			t.Fatalf("%q = %+v, %v", empty, lim, err)
		}
	}
}

func TestBrokenPolicyIsAnErrorNeverNoLimits(t *testing.T) {
	for text, want := range map[string]string{
		"no_trainin: true":                      "not a setting",
		"no_training: yes":                      "true or false",
		"no_training: true\nno_training: false": "set twice",
		"memory_cap_gb: -1":                     "above 0",
		"memory_cap_gb: NaN":                    "above 0",
		"no_chat":                               "key: value",
		"no_chat:":                              "key: value",
	} {
		_, err := Parse([]byte(text))
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: err = %v, want %q", text, err, want)
		}
	}
}

func TestLoadFile(t *testing.T) {
	dir := t.TempDir()
	if lim, err := Load(filepath.Join(dir, "none.yaml")); err != nil || lim != nil {
		t.Fatalf("missing file = %+v, %v", lim, err)
	}
	p := filepath.Join(dir, "policy.yaml")
	os.WriteFile(p, []byte("no_chat: true\n"), 0o600)
	if lim, err := Load(p); err != nil || !lim.NoChat {
		t.Fatalf("file = %+v, %v", lim, err)
	}
	os.WriteFile(p, []byte(strings.Repeat("#", maxFile+1)), 0o600)
	if _, err := Load(p); err == nil {
		t.Fatal("a huge file was read")
	}
}
