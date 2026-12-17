package wedge

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestOnlyHTTPSOrThisMachine(t *testing.T) {
	for _, ok := range []string{"https://wedge.example/api/platform", "http://127.0.0.1:3292", "http://localhost"} {
		if _, err := New(ok, "1"); err != nil {
			t.Errorf("%s refused: %v", ok, err)
		}
	}
	for _, bad := range []string{"http://wedge.example", "ftp://x", "https://", "wedge.example"} {
		if _, err := New(bad, "1"); err == nil {
			t.Errorf("%s accepted", bad)
		}
	}
}

func TestOrdersAreJudgedOnlyByANearbyClock(t *testing.T) {
	c := &Client{}
	if _, ok := c.OrderNow(); !ok {
		t.Fatal("no offset refused")
	}
	c.offset = 4 * time.Minute
	if now, ok := c.OrderNow(); !ok || time.Until(now) < 3*time.Minute {
		t.Fatal("a small offset is used")
	}
	c.offset = -24 * time.Hour // an answer that moved Wedge's time back a day
	if _, ok := c.OrderNow(); ok {
		t.Fatal("a day's offset was trusted for orders")
	}
}

func TestARefusalIsKeptShortAndAPageIsUnreachable(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/page" {
			w.WriteHeader(502)
			return
		}
		w.WriteHeader(403)
		json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{
			"code": "removed", "message": strings.Repeat("x", 100_000)}})
	}))
	defer srv.Close()
	c, _ := New(srv.URL, "1")
	err := c.post(context.Background(), "/r", "", map[string]int{}, nil)
	if Code(err) != "removed" || Unreachable(err) || len([]rune(err.Error())) > maxMessage+1 {
		t.Fatalf("refusal: %v / %d", Code(err), len(err.Error()))
	}
	err = c.post(context.Background(), "/page", "", map[string]int{}, nil)
	if !Unreachable(err) {
		t.Fatalf("a 502 page is not unreachable: %v", err)
	}
	if !Unreachable(context.DeadlineExceeded) {
		t.Fatal("no answer must be unreachable")
	}
}
