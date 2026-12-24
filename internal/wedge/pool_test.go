package wedge

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// The registry token is asked for as the machine, and an answer missing a field is refused without naming the token.
func TestPoolRegistryToken(t *testing.T) {
	answer := map[string]string{"registry": "registry.example/ligax-pool", "username": "oauth2accesstoken",
		"token": "secret-token-value", "expires_at": "2027-01-11T09:15:00Z"}
	var auth, path string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth, path = r.Header.Get("Authorization"), r.URL.Path
		if answer == nil {
			http.NotFound(w, r)
			return
		}
		json.NewEncoder(w).Encode(answer)
	}))
	defer srv.Close()
	c, _ := New(srv.URL, "1")
	a, err := c.PoolRegistryToken(context.Background(), "access")
	if err != nil || a.Token != "secret-token-value" || a.Registry != "registry.example/ligax-pool" {
		t.Fatalf("%+v, %v", a, err)
	}
	if auth != "Bearer access" || path != "/machines/agent/v1/pool/registry-token" {
		t.Fatalf("auth %q path %q", auth, path)
	}
	answer["expires_at"] = "soon"
	if _, err := c.PoolRegistryToken(context.Background(), "access"); err == nil ||
		strings.Contains(err.Error(), "secret-token-value") {
		t.Fatalf("got %v", err)
	}
	answer = nil
	if _, err := c.PoolRegistryToken(context.Background(), "access"); err == nil || Code(err) != "http_404" {
		t.Fatalf("404: %v", err)
	}
}
