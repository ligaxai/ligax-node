package others

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/policy"
)

func TestHealthIsOneGetAndOnlyA2xxIsRunning(t *testing.T) {
	ok := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			t.Errorf("method %s", r.Method)
		}
		w.Write([]byte("whatever it says is never read"))
	}))
	defer ok.Close()
	broken := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer broken.Close()
	away := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "http://203.0.113.9/", http.StatusFound) // never followed
	}))
	defer away.Close()
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(10 * time.Second):
		}
	}))
	defer slow.Close()
	l, _ := net.Listen("tcp", "127.0.0.1:0")
	closed := "http://" + l.Addr().String() + "/"
	l.Close()

	list := []policy.Other{{Name: "ok", URL: ok.URL}, {Name: "broken", URL: broken.URL}, {Name: "away", URL: away.URL}, {Name: "closed", URL: closed}, {Name: "slow", URL: slow.URL}}
	start := time.Now()
	got := Check(context.Background(), list)
	if took := time.Since(start); took > Timeout+time.Second {
		t.Fatalf("checks took %s: not at once", took)
	}
	want := []string{"running", "unreachable", "unreachable", "unreachable", "unreachable"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("states = %v, want %v", got, want)
	}
}

func TestAppendedModelsSayNameAndStateNeverTheAddress(t *testing.T) {
	ours := json.RawMessage(`[{"name":"Qwen/Qwen3-1.7B","kind":"lora_server","started_by_ligax":true}]`)
	list := []policy.Other{{Name: "muse-glimmer", URL: "http://127.0.0.1:8001/health"}}
	out := Append(ours, list, []string{"running"})
	if strings.Contains(string(out), "127.0.0.1") || strings.Contains(string(out), "8001") {
		t.Fatalf("the address was sent: %s", out)
	}
	var all []map[string]any
	if err := json.Unmarshal(out, &all); err != nil || len(all) != 2 {
		t.Fatalf("models = %s, %v", out, err)
	}
	if all[0]["name"] != "Qwen/Qwen3-1.7B" || all[1]["name"] != "muse-glimmer" ||
		all[1]["started_by_ligax"] != false || all[1]["state"] != "running" || all[1]["kind"] != "other" {
		t.Fatalf("models = %s", out)
	}
	if got := Append(ours, nil, nil); string(got) != string(ours) {
		t.Fatalf("no list changed the models: %s", got)
	}
}
