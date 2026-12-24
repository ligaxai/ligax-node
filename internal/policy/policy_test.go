package policy

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ligaxai/ligax-node/protocol"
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

func TestOtherModelsAreListedNeverLimits(t *testing.T) {
	lim, others, err := ParseAll([]byte(
		"no_chat: true\nother_models: my-llm=http://127.0.0.1:8001/health, vision=http://[::1]:8002/v1/models\n"))
	if err != nil {
		t.Fatal(err)
	}
	if lim == nil || !lim.NoChat || len(others) != 2 {
		t.Fatalf("limits = %+v, others = %+v", lim, others)
	}
	if others[0] != (Other{"my-llm", "http://127.0.0.1:8001/health"}) || others[1].URL != "http://[::1]:8002/v1/models" {
		t.Fatalf("others = %+v", others)
	}
	// Only a list: no limits, and the limits Parse gives are unchanged by it.
	if lim, others, err := ParseAll([]byte("other_models: a=http://127.0.0.1:1/\n")); err != nil || lim != nil || len(others) != 1 {
		t.Fatalf("list only = %+v, %+v, %v", lim, others, err)
	}
}

func TestAWrongOtherModelsLineIsAnError(t *testing.T) {
	for text, want := range map[string]string{
		"other_models: a=https://127.0.0.1:1/":                                     "http://127.0.0.1",
		"other_models: a=http://10.0.0.5:8000/":                                    "on this machine",
		"other_models: a=http://localhost:8000/":                                   "on this machine", // a name is never looked up
		"other_models: a=http://user:pw@127.0.0.1:1/":                              "http://127.0.0.1",
		"other_models: Qwen/Qwen3=http://127.0.0.1:1/":                             "a name is",
		"other_models: a=http://127.0.0.1:1/, a=http://[::1]:2/":                   "listed twice",
		"other_models: just-a-name":                                                "name=http",
		"other_models: a=http://127.0.0.1:1/\nother_models: b=http://127.0.0.1:2/": "set twice",
		"other_models: " + many(9):                                                 "at most 8",
	} {
		_, _, err := ParseAll([]byte(text))
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: err = %v, want %q", text, err, want)
		}
	}
}

func many(n int) string {
	var parts []string
	for i := 0; i < n; i++ {
		parts = append(parts, "m"+string(rune('a'+i))+"=http://127.0.0.1:1/")
	}
	return strings.Join(parts, ", ")
}

func TestAWrongEntryIsNamedByPlaceNeverEchoed(t *testing.T) {
	// A URL written without "name=" splits at the query's "=": its host and path must not reach LigaX.
	_, _, err := ParseAll([]byte("other_models: http://10.1.2.3:8000/v1/models?api_key=sk-abc\n"))
	if err == nil || !strings.Contains(err.Error(), "entry 1") {
		t.Fatalf("err = %v", err)
	}
	for _, leaked := range []string{"10.1.2.3", "api_key", "sk-abc", "v1/models"} {
		if strings.Contains(err.Error(), leaked) {
			t.Fatalf("the error echoes %q: %v", leaked, err)
		}
	}
}

func TestBoxTrainLock(t *testing.T) {
	abs := filepath.Join(t.TempDir(), "train.lock") // absolute on every OS
	f, err := ParseFile([]byte("box_train_lock: " + abs + "\n"))
	if err != nil {
		t.Fatal(err)
	}
	if f.BoxTrainLock != abs || f.Limits != nil {
		t.Fatalf("file = %+v", f)
	}
	// It limits nothing by itself: the limits stay "none".
	if lim, err := Parse([]byte("box_train_lock: " + abs + "\n")); err != nil || lim != nil {
		t.Fatalf("limits = %+v, %v", lim, err)
	}
	for text, want := range map[string]string{
		"box_train_lock: train.lock":                                               "absolute",
		"box_train_lock: " + abs + string(filepath.Separator):                      "plain form",
		"box_train_lock: " + filepath.Dir(abs) + "/../x/train.lock":                "plain form",
		"box_train_lock: " + abs + "\nbox_train_lock: " + abs:                      "set twice",
		"box_train_lock: " + filepath.VolumeName(abs) + string(filepath.Separator): "not the root",
	} {
		if _, err := ParseFile([]byte(text)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: err = %v, want %q", text, err, want)
		}
	}
	// No file: an empty File, so a caller reads "" (off).
	if f, err := LoadFile(filepath.Join(t.TempDir(), "none.yaml")); err != nil || f == nil || f.BoxTrainLock != "" {
		t.Fatalf("no file = %+v, %v", f, err)
	}
}

func TestALockThatCannotBeUsedMeansNoTraining(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("LIGAX_NODE_STATE", filepath.Join(dir, "state"))
	t.Setenv("HOME", filepath.Join(dir, "home"))
	t.Setenv("XDG_STATE_HOME", filepath.Join(dir, "xdg"))
	ok := &File{BoxTrainLock: filepath.Join(dir, "train.lock")}
	if lim, problem := ok.Effective(); lim != nil || problem != "" {
		t.Fatalf("usable lock: %+v, %q", lim, problem)
	}
	bad := &File{BoxTrainLock: filepath.Join(dir, "missing", "train.lock"), Limits: &protocol.Limits{MemoryCap: 1 << 30}}
	lim, problem := bad.Effective()
	if lim == nil || !lim.NoTraining || lim.NoChat || lim.MemoryCap != 1<<30 || problem == "" {
		t.Fatalf("unusable lock: %+v, %q (training refused, chat and the cap as written)", lim, problem)
	}
	if strings.Contains(problem, dir) {
		t.Fatalf("the problem names the path: %q", problem)
	}
	if bad.Limits.NoTraining {
		t.Fatal("the file's own limits were changed")
	}
}

// The administrator may keep more memory free than LigaX's own reserve, never less: the file only restricts.
func TestMemoryReservePct(t *testing.T) {
	cases := []struct {
		text string
		want int    // the reserve read, when it parses
		err  string // a part of the error, when it does not
	}{
		{"memory_reserve_pct: 30", 30, ""},
		{"memory_reserve_pct: 20", 20, ""},
		{"memory_reserve_pct: 90", 90, ""},
		{"no_chat: true", 0, ""}, // not set: LigaX's own
		{"memory_reserve_pct: 10", 0, "from 20 to 90"},
		{"memory_reserve_pct: 95", 0, "from 20 to 90"},
		{"memory_reserve_pct: 25.5", 0, "whole number"},
		{"memory_reserve_pct: many", 0, "whole number"},
		{"memory_reserve_pct: 30\nmemory_reserve_pct: 40", 0, "set twice"},
	}
	for _, c := range cases {
		f, err := ParseFile([]byte(c.text))
		if c.err != "" {
			if err == nil || !strings.Contains(err.Error(), c.err) {
				t.Errorf("%q: err = %v, want %q", c.text, err, c.err)
			}
			continue
		}
		if err != nil || f.ReservePct != c.want {
			t.Errorf("%q: reserve = %+v, %v; want %d", c.text, f, err, c.want)
		}
	}
	// It limits nothing else: a file with only a reserve has no limits.
	if lim, err := Parse([]byte("memory_reserve_pct: 30")); err != nil || lim != nil {
		t.Fatalf("limits = %+v, %v", lim, err)
	}
}
